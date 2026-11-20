"""
eval_ablation.py -- evaluates ONE trained variant on the test (or val) split.

    python eval_ablation.py --variant qrs --modes full --seed 42 --smoke
    python eval_ablation.py --variant qrs --modes full --seed 42
    python eval_ablation.py --variant all4_avg_linhead --modes full --seed 42 --task form
    python eval_ablation.py --variant all4_avg_linhead --modes full --seed 42 --task form --records71
        -> only predictions on the 71-task val/test records ({val,test}_probs_rec71.npz, for combine_tasks.py)

* the architecture is rebuilt from the config stored INSIDE best.pt (never from the command line),
  and the state dict is loaded with strict=True -> a wrong variant/checkpoint pairing cannot go unnoticed
* only the embeddings of the families that exist in the variant are loaded
* F1 thresholds are chosen on VAL and applied to TEST
Output (next to the checkpoint):  test_metrics.json  test_per_class.csv  test_probs.npz
"""
import os, sys, ast, json, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from ablation_common import *   # noqa: F401,F403

PTBXL_44 = {c: [c] for c in [
    "NORM","1AVB","2AVB","3AVB","CLBBB","CRBBB","ILBBB","IRBBB","IVCD","LAFB","LPFB","WPW","AMI","ALMI","ASMI",
    "INJAS","INJAL","INJLA","IMI","IPMI","IPLMI","INJIN","INJIL","LMI","PMI","LVH","RVH","SEHYP","LAO/LAE","RAO/RAE",
    "ISC_","ISCIL","ISCIN","ISCAN","ISCAS","ISCAL","ISCLA","NST_","DIG","NDT","LNGQT","LOWT","EL","ANEUR"]}
PTBXL_24 = {
    "NORM": ["NORM"], "AVB": ["1AVB", "2AVB", "3AVB"], "LAFB/LPFB": ["LAFB", "LPFB"],
    "CLBBB": ["CLBBB"], "CRBBB": ["CRBBB"], "ILBBB": ["ILBBB"], "IRBBB": ["IRBBB"], "IVCD": ["IVCD"], "WPW": ["WPW"],
    "AMI": ["AMI", "ALMI", "ASMI", "INJAL", "INJAS", "INJLA"],
    "IMI": ["IMI", "ILMI", "IPLMI", "IPMI", "INJIN", "INJIL"],
    "LMI": ["LMI"], "PMI": ["PMI"], "LVH": ["LVH"], "RVH": ["RVH"], "SEHYP": ["SEHYP"],
    "LAO/LAE": ["LAO/LAE"], "RAO/RAE": ["RAO/RAE"], "ISC": ["ISC_"],
    "ISCA": ["ISCAN", "ISCAS", "ISCAL", "ISCLA"], "ISCI": ["ISCIL", "ISCIN"], "NST": ["NST_"],
    "STTC": ["DIG", "NDT", "LNGQT", "LOWT", "EL", "ANEUR"]}
PTBXL_5 = {
    "NORM": ["NORM"],
    "MI": ["AMI","ALMI","ASMI","IMI","IPMI","IPLMI","ILMI","LMI","PMI","INJAS","INJAL","INJLA","INJIN","INJIL"],
    "STTC": ["ISC_","ISCIL","ISCIN","ISCAN","ISCAS","ISCAL","ISCLA","NST_","DIG","LNGQT","NDT","LOWT","EL","ANEUR"],
    "CD": ["1AVB","2AVB","3AVB","LAFB","LPFB","CLBBB","CRBBB","ILBBB","IRBBB","IVCD","WPW"],
    "HYP": ["LVH","RVH","SEHYP","LAO/LAE","RAO/RAE"]}


def aggregate(labels, probs, mapping):
    names = list(mapping)
    L = np.zeros((len(labels), len(names))); P = np.zeros_like(L)
    for k, n in enumerate(names):
        cols = [SUBCLASSES.index(c) for c in mapping[n] if c in SUBCLASSES]
        L[:, k] = (labels[:, cols].sum(1) > 0).astype(int)
        P[:, k] = probs[:, cols].max(1)
    return L, P


def agg_auc(labels, probs, mapping):
    L, P = aggregate(labels, probs, mapping)
    return macro_auc(L, P), float(roc_auc_score(L.ravel(), P.ravel()))


def fmax(y_true, y_prob):
    best = 0.0
    for t in np.linspace(0.01, 0.99, 99):
        p = y_prob >= t
        has = p.sum(1) > 0
        if not has.any():
            continue
        tp = (p & (y_true == 1)).sum(1)
        pr = np.mean(tp[has] / p[has].sum(1))
        rc = np.mean(tp / np.maximum(y_true.sum(1), 1))
        if pr + rc > 0:
            best = max(best, 2 * pr * rc / (pr + rc))
    return float(best)


def load_ckpt(path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)

@torch.no_grad()
def snap_prototypes(proto_module, E, ecg_ids, group_indices, how, k=10, chunk=256):
    """Post-hoc projection of the trained prototypes onto the training embeddings of their (statement, group) pool.
    how = "nearest": the prototype becomes its nearest training embedding (one real case)
    how = "mean10" : the prototype becomes the mean of its k nearest training embeddings, at most one per ECG
                     (the construction of the prototype builders)
    Returns the number of projected prototypes and the cosine of every prototype to its trained value."""
    P = proto_module.proto.prototypes
    before = F.normalize(P.detach().clone(), dim=1)
    n_done = 0
    for key, proto_ids in proto_module.group_map.items():
        proto_ids = proto_ids.to(P.device)
        proto_ids = proto_ids[(proto_ids >= 0) & (proto_ids < P.shape[0])]
        sub, _sup, grp = key
        rows = group_indices.get((sub, grp))
        if len(proto_ids) == 0 or not rows:
            continue
        rows = np.asarray(rows)
        Z = E[torch.as_tensor(rows, device=E.device)]
        ids = ecg_ids[rows]
        for c in range(0, len(proto_ids), chunk):
            pid = proto_ids[c:c + chunk]
            S = Z @ F.normalize(P[pid], dim=1).T                       # (pool, chunk)
            if how == "nearest":
                P[pid] = Z[S.argmax(0)]
                continue
            top = torch.topk(S, k=min(20 * k, len(rows)), dim=0).indices.T.cpu().numpy()
            for j, p in enumerate(pid.tolist()):
                seen, pick = set(), []
                for r in top[j]:
                    if ids[r] not in seen:
                        seen.add(ids[r]); pick.append(int(r))
                        if len(pick) == k:
                            break
                P[p] = F.normalize(Z[torch.as_tensor(pick, device=E.device)].mean(0), dim=0)
        n_done += len(proto_ids)
    return n_done, (before * F.normalize(P, dim=1)).sum(1).cpu().numpy()

def evaluate(variant, mode, seed, args):
    odir = out_dir(variant, mode, seed, args.smoke)
    ck_path = odir / "best.pt"
    assert ck_path.exists(), f"no checkpoint at {ck_path} -- train this variant first"
    ck = load_ckpt(ck_path)
    assert ck["variant"] == variant and ck["mode"] == mode and ck["seed"] == seed, \
        f"checkpoint metadata {ck['variant']}/{ck['mode']}/{ck['seed']} != requested {variant}/{mode}/{seed}"
    cfg = ck["cfg"]
    assert cfg == VARIANTS[variant], "the stored architecture differs from VARIANTS[variant] in ablation_common.py"
    assert ck.get("task", "all") == TASK, f"checkpoint was trained for --task {ck.get('task', 'all')}, not {TASK}"
    fams = [f for f in FAMS if f in cfg["fams"]]
    print(f"\n=== EVAL {variant} | {mode} | seed {seed} | families={fams} proto={cfg['proto']} "
          f"fusion={cfg['fusion']} router={cfg['router']} | ckpt epoch {ck['epoch']} (val {ck['best_val_auc']:.4f}) | {task_banner()}")

    proto_npz = {f: load_prototypes(f, mode) for f in fams} if cfg["proto"] else {}   # same bank as in training
    model = AblationModel(cfg, proto_npz, ck["emb_dims"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"], strict=True)
    bad = [k for k in ck["state_dict"]
           if k.split(".")[0] in ("protos", "heads", "pools") and k.split(".")[1] not in fams]
    assert not bad, f"parameters of removed families found in the checkpoint: {bad[:3]}"
    print("blocks in checkpoint:", sorted({k.split(".")[0] for k in ck["state_dict"]}))
    model.eval()
    ptag = "" if args.project == "none" else f"_proj_{args.project}"   # projected results never overwrite the others
    if args.project != "none":
        assert cfg["proto"], "--project needs a prototype variant"
        data_tr = load_split(mode, "train", fams, args.skip_fresh_check)
        label_map_tr = load_labels()
        for f in fams:
            gi = build_group_indices(data_tr[f]["meta"], label_map_tr, f, all_group=(mode == "noweak"))
            E = F.normalize(torch.as_tensor(data_tr[f]["emb"]).float().to(DEVICE), dim=1)
            n, cos = snap_prototypes(model.protos[f], E, data_tr[f]["meta"]["ecg_id"].to_numpy(), gi, args.project)
            model.protos[f].proto.normalize_prototypes()
            print(f"projected {f}: {n}/{len(cos)} prototypes ({args.project}) | cos to trained: "
                  f"mean {cos.mean():.4f}  min {cos.min():.4f}")
            del E

    if args.records71:                  # predictions on the records of the 71-statement task (combine_tasks.py)
        label_map = load_labels()
        db = pd.read_csv(ROOT / "ptbxl/ptbxl_database.csv", usecols=["ecg_id", "scp_codes"])
        any71 = {int(e) for e, c in zip(db.ecg_id, db.scp_codes)
                 if any(k in SUBCLASSES_71 for k in ast.literal_eval(c))}
        for split in ("val", "test"):
            data = load_split(mode, split, fams, args.skip_fresh_check)
            recs = sorted(fold_records(split) & any71)          # = the records of the 71-task evaluation
            if args.smoke:
                recs = recs[:256]
            P = predict(model, make_loader(recs, data, fams, label_map, batch_size=64), DEVICE)
            f = odir / f"{split}_probs_rec71{ptag}.npz"
            np.savez_compressed(f, records=np.array(recs), y=P["y"], final=P["final"], classes=np.array(SUBCLASSES))
            print(f"{split}: {len(recs)} records ({records_hash(recs)[:8]}) -> {f}")
        return

    label_map = load_labels()
    out = {}
    splits = ["val"] if args.split == "val" else ["val", args.split]
    for split in splits:
        data = load_split(mode, split, fams, args.skip_fresh_check)
        recs = select_records(data, label_map, split, fams, args.records)
        if args.smoke:
            recs = recs[:256]
        for f in fams:
            assert data[f]["emb"].shape[1] == ck["emb_dims"][f], f"{f}: embedding dim differs from training"
        loader = make_loader(recs, data, fams, label_map, batch_size=64)
        n_nofam = sum(all(r not in data[f]["groups"] for f in fams) for r in recs)
        out[split] = dict(P=predict(model, loader, DEVICE), recs=recs, hash=records_hash(recs), n_nofam=n_nofam)
        assert np.isfinite(out[split]["P"]["final"]).all(), f"{split}: non-finite predictions"
        print(f"{split}: {len(recs)} records ({out[split]['hash'][:8]})")
        
    Pv, Pt = out["val"]["P"], out[args.split]["P"]
    thr = best_thresholds(Pv["y"], Pv["final"])
    if args.split == "val":
        print("WARNING: split == val, thresholds are tuned on the same data (F1 is optimistic)")
    y, p = Pt["y"], Pt["final"]
    recs = out[args.split]["recs"]

    rows = []
    for i, c in enumerate(SUBCLASSES):
        sup = int(y[:, i].sum())
        r = dict(subclass=c, support=sup)
        if len(np.unique(y[:, i])) > 1:
            r.update(auroc=float(roc_auc_score(y[:, i], p[:, i])), prauc=float(average_precision_score(y[:, i], p[:, i])),
                     f1=float(f1_score(y[:, i], (p[:, i] >= thr[i]).astype(int), zero_division=0)), threshold=float(thr[i]))
            for n, pe in Pt["experts"].items():
                r[f"auroc_{n}"] = float(roc_auc_score(y[:, i], pe[:, i]))
        rows.append(r)
    pc = pd.DataFrame(rows)
    ok = pc.dropna(subset=["auroc"])
    stable = ok[ok.support >= 10]

    kinds = {f"{k}_auroc": macro_auc(y, p, idx) for k, idx in statement_kinds().items()}   # 71 task only
    sfx = "_71" if TASK == "all" else ""                 # the 71-task keys keep their names

    M = dict(variant=variant, mode=mode, seed=seed, split=args.split, smoke=args.smoke, cfg=cfg, projection=args.project,
             ckpt_epoch=int(ck["epoch"]), best_val_auc=float(ck["best_val_auc"]),
             n_records=len(recs), records_hash=out[args.split]["hash"], records_policy=args.records, train_records_policy=ck.get("records_policy", "common"),
             n_records_without_family=int(out[args.split]["n_nofam"]),
             n_params=int(sum(p_.numel() for p_ in model.parameters())),
             task=TASK, n_classes=NUM_CLASSES, macro_auroc=float(ok.auroc.mean()),
             fmax=fmax(y, p), **kinds)
    M.update({f"macro_auroc{sfx}": float(ok.auroc.mean()), f"micro_auroc{sfx}": float(roc_auc_score(y.ravel(), p.ravel())),
              f"macro_prauc{sfx}": float(ok.prauc.mean()), f"macro_f1{sfx}": float(ok.f1.mean()),
              f"stable_macro_auroc{sfx}": float(stable.auroc.mean()), "n_stable_classes": int(len(stable))})
    if TASK == "all":                          # derived numbers of the 71-statement model (internal analysis only)
        M["st_relevant_auroc"] = macro_auc(y, p, ST_IDX)
        for tag, mp in (("44", PTBXL_44), ("24", PTBXL_24), ("5", PTBXL_5)):
            M[f"macro_auroc_{tag}"], M[f"micro_auroc_{tag}"] = agg_auc(y, p, mp)
        L5, P5 = aggregate(y, p, PTBXL_5)      # benchmark protocol: only records with >= 1 superclass label
        has5 = L5.sum(1) > 0
        M["macro_auroc_5_bench"], M["n_records_5_bench"] = macro_auc(L5[has5], P5[has5]), int(has5.sum())
    M["experts_macro_auroc"] = {n: macro_auc(y, pe) for n, pe in Pt["experts"].items()}
    if Pt["w"] is not None:
        M["router_mean_weights"] = {n: float(v) for n, v in zip(model.expert_names, Pt["w"].mean(axis=(0, 1)))}
    pc.to_csv(odir / f"{args.split}_per_class{ptag}.csv", index=False)
    (odir / f"{args.split}_metrics{ptag}.json").write_text(json.dumps(M, indent=2))
    np.savez_compressed(odir / f"{args.split}_probs{ptag}.npz", records=np.array(recs), y=y, final=p,
                        thresholds=thr, **{f"expert_{n}": pe for n, pe in Pt["experts"].items()})
    if TASK == "all":
        print(f"[{variant}|{mode}|{args.split}] macro AUROC 71={M['macro_auroc_71']:.4f} | 44={M['macro_auroc_44']:.4f} | "
              f"24={M['macro_auroc_24']:.4f} | 5={M['macro_auroc_5']:.4f} (bench {M['macro_auroc_5_bench']:.4f}, "
              f"n={M['n_records_5_bench']}) | PR-AUC={M['macro_prauc_71']:.4f} | "
              f"Fmax={M['fmax']:.4f} | diag={M['diagnostic_auroc']:.4f} form={M['form_auroc']:.4f} rhythm={M['rhythm_auroc']:.4f}")
    else:
        print(f"[{TASK}|{variant}|{mode}|{args.split}] macro AUROC {NUM_CLASSES}={M['macro_auroc']:.4f} "
              f"({len(ok)} classes with positives, {len(recs)} records) | micro={M['micro_auroc']:.4f} | "
              f"PR-AUC={M['macro_prauc']:.4f} | Fmax={M['fmax']:.4f}")
    print("experts:", {k: round(v, 4) for k, v in M["experts_macro_auroc"].items()},
          "| router:", M.get("router_mean_weights"))
    print(f"saved -> {odir}/{args.split}_metrics{ptag}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True); ap.add_argument("--modes", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_fresh_check", action="store_true")
    ap.add_argument("--records", default="all", choices=["all", "common"],
                        help="all = every record of fold 9/10 (benchmark protocol); common = old behaviour")
    ap.add_argument("--task", default="all", choices=TASKS + ["71"],
                    help="PTB-XL label set (read by ablation_common at import): all (71) | diag | form | rhythm | subdiag")
    ap.add_argument("--records71", action="store_true",
                    help="only write predictions on the 71-task val/test records ({split}_probs_rec71.npz), no metrics")
    ap.add_argument("--project", default="none", choices=["none", "nearest", "mean10"],
                    help="post-hoc projection of the prototypes before evaluation (outputs get the suffix _proj_<how>)")
    args = ap.parse_args()
    assert args.variant in VARIANTS, f"unknown variant {args.variant}"
    for m in args.modes.split(","):
        evaluate(args.variant, m.strip(), args.seed, args)