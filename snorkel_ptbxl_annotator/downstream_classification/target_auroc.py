"""
target_auroc.py -- macro AUROC over the target statements of each family (Table tab:target_statements),
on the fold-10 test set, for our model, the model without weak labels and the published per-statement AUROCs.

  --task all   our 71-statement models  vs  ProtoECGNet (its per-statement AUROCs, compare_protoecgnet.py)
  --task targets  our 33-statement models (ablation_common --task targets, every record of task all kept) next to
               our 71-statement models, ProtoECGNet (71) and --blackbox, on the same 33 statements and test records
  --task diag  our 44-statement (diag) models  vs  the black box of Strodthoff et al., Fig. 5
               (per-statement AUROCs of xresnet1d101 for the diagnostic statements; --blackbox CSV)
               --with71 adds our 71-statement model and ProtoECGNet (also a 71-statement model) on the
               same diagnostic statements, so that every published model sits next to our model trained
               on the same label set
  Each published model is compared with our model trained on the same label set.

  ours / no weak labels   per-statement test AUROC from test_per_class.csv, mean over the seeds
  masks only              (--task all) the same for the masks-only model (mode mask_only)
  --blackbox              CSV with two columns  statement,auroc  (SCP acronyms as in PTB-XL)

Rows: the targets of each family, all targets, the other statements, all statements of the task -- once over
every statement that has a value in EVERY column, and once only over those with >= --min_pos test positives.

Run from downstream_classification/:
    python target_auroc.py --task all
    python target_auroc.py --task diag --blackbox strodthoff_fig5_xresnet1d101.csv
    python target_auroc.py --task diag --blackbox strodthoff_fig5_xresnet1d101.csv --with71
    python target_auroc.py --task diag --blackbox strodthoff_fig5_xresnet1d101.csv --root shared_embedder_full_ecg_v3_nounif
        (an end-to-end tag instead of the decoupled models)
Besides the macro means, a WEIGHTED block: the per-statement AUROCs weighted by their test positives.

  --boot N     paired bootstrap over the test records (test_probs.npz of every run): the same N resamples for
               every model and seed; per resample, the per-statement AUROC is averaged over the seeds, then
               macro / weighted over each set. Prints the 95% CI of each model and of ours minus each condition.
               As in the PTB-XL benchmark (and bootstrap_auc.py), a resample without a positive of every statement
               is discarded and redrawn, so that each macro AUROC always covers all statements of its set.
    python target_auroc.py --task all --variant all4_avg_linhead_sched --boot 1000
  --experts    (with --boot) also the family experts of ours from test_probs.npz: each expert alone, and the four
               minus one = mean of the other expert logits (the model's final logit is the mean of the four);
               a dropped family gives a constant expert output, so this equals the model with that family dropped
    python target_auroc.py --task all --variant all4_avg_linhead_sched --boot 1000 --experts
  --blackbox_probs  (with --boot, task all) the published test predictions of a black box of Strodthoff et al.
               (<exp>/models/<model>/y_test_pred.npy, statements in <exp>/data/mlb.pkl) join the same resamples as one
               more model, so that ours minus the black box gets a paired CI. Their rows are the fold-10 records of
               PTB-XL v1.0.1 in ecg_id order (--blackbox_db; checked against their y_test.npy); the 5 records that
               v1.0.3 dropped are left out, and the black box is scored with OUR labels on OUR test records
    python target_auroc.py --task all --variant all4_avg_linhead_sched --boot 1000 --blackbox_name xresnet1d101 \
        --blackbox_probs ~/ecg_ptbxl_benchmarking/output/exp0/models/fastai_xresnet1d101
"""
import os
import argparse
import json
from pathlib import Path

import pandas as pd

OUT = Path(os.environ.get("PROTO_ROOT", "."), "snorkel_ptbxl_annotator/outputs")
TARGETS = {                                                       # Table tab:target_statements
    "QRS":   ["CRBBB", "IRBBB", "CLBBB", "ILBBB", "IVCD"],
    "ST":    ["ISC_", "ISCAL", "ISCAS", "ISCIN", "ISCIL", "ISCLA", "ISCAN", "INJAS", "INJAL", "INJIL",
              "INJIN", "INJLA", "STD_", "STE_", "NST_", "DIG"],
    "PR/AV": ["1AVB", "2AVB", "3AVB", "LPR", "WPW"],
    "AXV":   ["LAFB", "LPFB", "RVH", "LVH", "VCLVH", "HVOLT", "LVOLT"],
}

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="all", choices=["all", "diag", "form", "targets"])
ap.add_argument("--variant", default="all4_avg_linhead")
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--blackbox", default="", help="CSV: statement,auroc")
ap.add_argument("--blackbox_name", default="black box")
ap.add_argument("--min_pos", type=int, default=10)
ap.add_argument("--with71", action="store_true", help="--task diag: also our 71-statement model and ProtoECGNet")
ap.add_argument("--boot", type=int, default=0, help="paired bootstrap over the test records, e.g. 1000; 0 = off")
ap.add_argument("--boot_seed", type=int, default=0)
ap.add_argument("--extra_variant", default="", help="with --boot: another variant of ours (its full mode) next to "
                "our models, e.g. all4_avg_linhead_sched_named; reported with the paired difference ours - extra")
ap.add_argument("--extra_name", default="named groups only")
ap.add_argument("--experts", action="store_true", help="with --boot: the family experts of ours, each alone and the "
                "four minus one (mean of the other expert logits, as the model combines them)")
ap.add_argument("--root", default="", help="outputs sub-folder of our models, e.g. shared_embedder_full_ecg_v3_nounif "
                "(an end-to-end tag; the task folder _diag etc. is found from --task); default: the decoupled ablation")
ap.add_argument("--blackbox_probs", default="", help="with --boot: folder of a benchmark model with y_test_pred.npy, "
                "e.g. ecg_ptbxl_benchmarking/output/exp0/models/fastai_xresnet1d101; named by --blackbox_name")
ap.add_argument("--blackbox_db", default=os.path.join(os.environ.get("PROTO_ROOT", "."), "ecg_ptbxl_benchmarking/data/"
                "ptbxl_v101/ptbxl_database.csv"), help="PTB-XL database the benchmark ran on (v1.0.1): row order of "
                "y_test_pred.npy")
args = ap.parse_args()
seeds = [int(s) for s in args.seeds.split(",")]


def read_json(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def task_of(d, M):
    if "ablation_superclass" in str(d):
        return "super"
    t = M.get("task") or read_json(d / "config.json").get("task")
    return {"superclass": "super", "71": "all", None: "all"}.get(t, t)


def roots(task):
    """test_per_class.csv files of our models: the decoupled ablation folders, or the end-to-end folder of --root
    (shared_embedder_full_ecg[_<task>]_<tag>)."""
    if not args.root:
        return OUT.glob("ablation*/**/test_per_class.csv")
    base, _, tag = args.root.partition("shared_embedder_full_ecg")
    name = "shared_embedder_full_ecg" + ("_" + task if task != "all" else "") + tag
    return (OUT / name).glob("ablation/**/test_per_class.csv")


PER_SEED = {}                                                      # (mode, task) -> per-statement AUROC per seed


def ours(mode, task=None):
    task = task or args.task
    cols, support = {}, None
    for f in roots(task):
        d = f.parent
        if "_smoke" in str(d):
            continue
        M = read_json(d / "test_metrics.json")
        if M.get("variant", d.parent.parent.name) != args.variant or M.get("mode", d.parent.name) != mode:
            continue
        if task_of(d, M) != task:
            continue
        s = int(M.get("seed", d.name.replace("seed", "")))
        if s in seeds:
            pc = pd.read_csv(f).set_index("subclass")
            cols[s] = pc["auroc"]
            support = pc["support"]
    assert cols, f"no test_per_class.csv for {args.variant}/{mode}/task {task}"
    PER_SEED[(mode, task)] = pd.concat(cols, axis=1)
    return pd.concat(cols, axis=1).mean(axis=1), support, sorted(cols)


def protoecgnet():
    import sys
    argv, sys.argv = sys.argv, sys.argv[:1]               # ablation_common must not see --task diag
    try:
        from compare_protoecgnet import protoecgnet_table
    finally:
        sys.argv = argv
    return protoecgnet_table()["pe"]


sfx = {"diag": " (diag)", "form": " (form)", "targets": " (33)"}.get(args.task, "") if (args.with71 or args.task == "targets") else ""
auc, n_test, s_full = ours("full")
T = pd.DataFrame({"ours" + sfx: auc, "n_test": n_test})
T["no weak labels" + sfx], _, s_nw = ours("noweak")
s_mo = []
if args.task == "all":
    T["masks only"], _, s_mo = ours("mask_only")
if args.blackbox:
    B = pd.read_csv(args.blackbox)
    B.columns = [c.strip().lower() for c in B.columns]
    T[args.blackbox_name + ("" if args.task == "targets" else sfx)] = B.set_index("statement")["auroc"].reindex(T.index)
if args.task == "all":
    T["ProtoECGNet"] = protoecgnet().reindex(T.index)
elif args.with71 or args.task == "targets":                 # targets: always next to the 71-statement model
    T["ours (71)"] = ours("full", "all")[0].reindex(T.index)
    if args.task == "targets":
        T["no weak labels (71)"] = ours("noweak", "all")[0].reindex(T.index)
    T["ProtoECGNet (71)"] = protoecgnet().reindex(T.index)
models = [c for c in T.columns if c != "n_test"]
miss = {c: T.index[T[c].isna()].tolist() for c in models if T[c].isna().any()}
for c, lst in miss.items():
    print(f"[note] {c}: no AUROC for {len(lst)} statements {lst} -> left out of every mean")
complete = T[models].notna().all(axis=1)

fam = {c: f for f, cs in TARGETS.items() for c in cs}
T["family"] = [fam.get(c, "-") for c in T.index]
sets = {f"{f} targets": T.family == f for f in TARGETS}
sets["all targets"] = T.family != "-"
sets["other statements"] = T.family == "-"
sets["all statements"] = pd.Series(True, index=T.index)


def table(mask, weighted=False):
    """macro mean per set, or with weighted=True the mean weighted by the test positives of each statement
    (= sklearn average="weighted" on the fold-10 test set, which every compared model shares)."""
    rows = []
    for name, m in sets.items():
        m = m & mask & complete
        w = T.loc[m, "n_test"].astype(float)
        agg = (lambda c: (T.loc[m, c] * w).sum() / w.sum() if w.sum() else float("nan")) if weighted \
            else (lambda c: T.loc[m, c].mean())
        rows.append({"statements": name, "n": int(m.sum()), "positives": int(w.sum()), **{c: agg(c) for c in models}})
    return pd.DataFrame(rows).set_index("statements")


pd.set_option("display.width", 200)
print(f"\ntask {args.task} | {args.variant} | seeds full {s_full}, no weak labels {s_nw}, masks only {s_mo} | "
      f"{int(complete.sum())} of {len(T)} statements have a value in every column")
print("\nMACRO AUROC -- every statement of each set")
print(table(pd.Series(True, index=T.index)).round(3).to_string())
print(f"\nMACRO AUROC -- only statements with >= {args.min_pos} test positives")
print(table(T.n_test >= args.min_pos).round(3).to_string())
print("\nWEIGHTED AUROC (weights = test positives of each statement) -- every statement of each set")
print(table(pd.Series(True, index=T.index), weighted=True).round(3).to_string())


def sd_table(weighted=False):
    """standard deviation over the seeds of the macro (or weighted) AUROC of each set, every statement of each set"""
    rows = []
    for name, m in sets.items():
        m = m & complete
        w = T.loc[m, "n_test"].astype(float)
        row = {"statements": name}
        for k, mode in (("ours" + sfx, "full"), ("no weak labels" + sfx, "noweak"), ("masks only", "mask_only")):
            P = PER_SEED.get((mode, args.task))
            if P is None:
                continue
            P = P.reindex(T.index)[m]
            v = P.mul(w, axis=0).sum() / w.sum() if weighted else P.mean()
            row[k] = v.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("statements")


print("\nSD OVER THE SEEDS of the macro AUROC -- every statement of each set")
print(sd_table().round(3).to_string())
print("\nSD OVER THE SEEDS of the weighted AUROC")
print(sd_table(weighted=True).round(3).to_string())
print("\nPER TARGET STATEMENT")
print(T[T.family != "-"].sort_values(["family", "n_test"], ascending=[True, False])[["family", "n_test"] + models]
      .round(3).to_string())
out = OUT / (args.root or "ablation") / f"target_auroc_{args.variant}_{args.task}{'_with71' if args.with71 else ''}{'_blackbox' if args.blackbox else ''}.csv"
out.parent.mkdir(parents=True, exist_ok=True)
T.to_csv(out)
print(f"\nsaved -> {out}")

# ============================================================
# PAIRED BOOTSTRAP over the test records (--boot N): the same resamples for every model and seed; per resample,
# the per-statement AUROC is averaged over the seeds, then macro / weighted over each set (same statements as
# the tables above). CI = 2.5 / 97.5 percentiles; row 0 is the original test set, checked against the tables.
# ============================================================
if args.boot:
    import numpy as np
    from scipy.stats import rankdata

    def runs(mode, task=None, variant=None):
        """records, y and final of every seed (test_probs.npz), statements in the order of test_per_class.csv"""
        task = task or args.task
        variant = variant or args.variant
        R = {}
        for f in roots(task):
            d = f.parent
            if "_smoke" in str(d) or not (d / "test_probs.npz").exists():
                continue
            M = read_json(d / "test_metrics.json")
            if M.get("variant", d.parent.parent.name) != variant or M.get("mode", d.parent.name) != mode \
                    or task_of(d, M) != task:
                continue
            s = int(M.get("seed", d.name.replace("seed", "")))
            if s not in seeds:
                continue
            z, pc = np.load(d / "test_probs.npz"), pd.read_csv(f)
            o = np.argsort(z["records"])
            R[s] = dict(rec=z["records"][o], y=z["y"][o], p=z["final"][o], names=pc["subclass"].tolist(),
                        support=pc["support"].to_numpy(),
                        ex={k[7:]: z[k][o] for k in z.files if k.startswith("expert_")})
        assert R, f"no test_probs.npz for {variant}/{mode}/task {task}"
        return R

    def col_auc(y, p):
        """AUROC per statement (Mann-Whitney, ties count 1/2, = roc_auc_score); nan without both classes"""
        npos = y.sum(0)
        nneg = len(y) - npos
        with np.errstate(invalid="ignore", divide="ignore"):
            a = ((rankdata(p, axis=0) * y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
        a[(npos == 0) | (nneg == 0)] = np.nan
        return a

    bmodes = {"ours" + sfx: "full", "no weak labels" + sfx: "noweak"}
    if args.task == "all":
        bmodes["masks only"] = "mask_only"
    RUNS = {k: runs(m) for k, m in bmodes.items()}
    first = list(RUNS)[0]
    ref = next(iter(RUNS[first].values()))
    for k, R in RUNS.items():
        for s, r in R.items():
            assert np.array_equal(r["rec"], ref["rec"]) and r["names"] == ref["names"] \
                and np.array_equal(r["y"], ref["y"]), f"{k} seed {s}: other test records, statements or labels"
    Y, names = ref["y"].astype(float), ref["names"]
    print(f"\n[check] {len(Y)} test records, {len(names)} statements, seeds "
          f"{ {k: sorted(R) for k, R in RUNS.items()} }; positives match test_per_class.csv: "
          f"{bool(np.all(Y.sum(0) == ref['support']))}")

    BB = args.blackbox_name

    def blackbox_run():
        """the published predictions of one benchmark model on OUR test records, labels and statement order, as one
        'seed'. Rows of y_test_pred.npy = fold-10 records of --blackbox_db in ecg_id order (checked: their y_test.npy
        must equal the labels built from that database, as in their compute_label_aggregations for task all)."""
        import ast
        import pickle
        import re
        d = Path(args.blackbox_probs).expanduser()
        exp = d.parent.parent                                   # <exp>/models/<model>
        p = np.asarray(np.load(d / "y_test_pred.npy", allow_pickle=True), dtype=float)
        yb = np.asarray(np.load(exp / "data" / "y_test.npy", allow_pickle=True), dtype=int)
        with open(exp / "data" / "mlb.pkl", "rb") as fh:
            classes = [str(c) for c in pickle.load(fh).classes_]
        db = pd.read_csv(args.blackbox_db, index_col="ecg_id")
        t = db[db.strat_fold == 10].sort_index()
        yt = np.array([[c in ast.literal_eval(s) for c in classes] for s in t.scp_codes], dtype=int)
        assert len(t) == len(p) == len(yb) and np.array_equal(yt, yb), \
            f"rows of {d}/y_test_pred.npy do not match the fold-10 records of {args.blackbox_db}"
        row = {int(e): i for i, e in enumerate(t.index)}
        ids = [int(re.search(r"\d+", Path(str(r)).name).group()) for r in ref["rec"]]   # 2506, "02506_lr", ...
        miss = [e for e in ids if e not in row]
        assert not miss, f"{len(miss)} of our test records have no {BB} prediction, e.g. {miss[:10]}"
        no_col = [c for c in ref["names"] if c not in classes]
        assert not no_col, f"{BB} has no output for {no_col}"
        sel, col = [row[e] for e in ids], [classes.index(c) for c in ref["names"]]
        n_diff = int((yb[sel][:, col] != np.asarray(ref["y"], dtype=int)).any(1).sum())
        print(f"[check] {BB}: {len(p)} predictions, {len(p) - len(ids)} records not in our test set left out; "
              f"its labels (their PTB-XL version) differ from ours on {n_diff} of our {len(ids)} test records; "
              f"scored with ours")
        return {0: dict(ref, p=p[sel][:, col], ex={})}

    if args.blackbox_probs:
        assert args.task == "all", "--blackbox_probs: the benchmark predictions are for the 71 statements (task all)"
        assert BB not in RUNS, f"--blackbox_name {BB!r} clashes with one of our models"
        RUNS[BB] = blackbox_run()
    EX = args.extra_name if args.extra_variant else None
    if EX:                              # another variant of ours on the same test records (full mode)
        assert EX not in RUNS, f"--extra_name {EX!r} clashes with another model"
        RUNS[EX] = runs("full", variant=args.extra_variant)
        for s, r in RUNS[EX].items():
            assert np.array_equal(r["rec"], ref["rec"]) and r["names"] == ref["names"] \
                and np.array_equal(r["y"], ref["y"]), f"{EX} seed {s}: other test records, statements or labels"
        print(f"[check] {EX}: {args.extra_variant}, seeds {sorted(RUNS[EX])}, same test records and labels")
    col = {c: i for i, c in enumerate(names)}
    S_IDX = {nm: np.array([col[c] for c in T.index[m & complete]], dtype=int) for nm, m in sets.items()}
    sets = {nm: m for nm, m in sets.items() if len(S_IDX[nm])}       # e.g. no QRS target among the form statements
    S_IDX = {nm: S_IDX[nm] for nm in sets}
    
    if args.experts:                    # final logit of the model = mean of the expert logits (AblationModel.forward)
        FK = {"qrs": "QRS", "st": "ST", "prav": "PR/AV", "axv": "AXV"}
        full = RUNS[first]
        fams = [f for f in FK if all(f in r["ex"] for r in full.values())]
        assert fams, "no expert_* arrays in test_probs.npz"

        def logit(q):
            q = np.clip(q.astype(np.float64), 1e-7, 1 - 1e-7)
            return np.log(q) - np.log1p(-q)

        def combo(keep):
            return {s: dict(r, p=np.mean([logit(r["ex"][f]) for f in keep], axis=0)) for s, r in full.items()}

        RUNS["all four (experts)"] = combo(fams)
        RUNS.update({f"{FK[f]} only": combo([f]) for f in fams})
        RUNS.update({f"without {FK[f]}": combo([g for g in fams if g != f]) for f in fams})

    # PTB-XL benchmark protocol (Strodthoff et al., as in bootstrap_auc.py): a resample that misses the positives of
    # one of the statements is discarded and redrawn, so that every macro AUROC covers all statements of its set
    rng = np.random.default_rng(args.boot_seed)
    n = len(Y)
    need = np.unique(np.concatenate(list(S_IDX.values())))
    need = need[Y[:, need].sum(0) > 0]
    idx, n_draws = [np.arange(n)], 0
    while len(idx) <= args.boot:
        ii = rng.integers(0, n, n)
        n_draws += 1
        if Y[ii][:, need].sum(0).min() > 0:
            idx.append(ii)
        assert n_draws < 1000 * args.boot, "almost no resample contains the positives of every statement"
    print(f"[check] {args.boot} resamples kept of {n_draws} drawn; the others missed the positives of a statement")
    B = {(k, nm, w): np.empty(len(idx)) for k in RUNS for nm in sets for w in ("macro", "weighted")}
    for b, ii in enumerate(idx):
        y = Y[ii]
        npos = y.sum(0)
        for k, R in RUNS.items():
            a = np.mean([col_auc(y, r["p"][ii]) for r in R.values()], axis=0)
            for nm, j in S_IDX.items():
                ok = ~np.isnan(a[j])
                B[(k, nm, "macro")][b] = a[j][ok].mean()
                B[(k, nm, "weighted")][b] = (a[j][ok] * npos[j][ok]).sum() / npos[j][ok].sum()
        if b and b % 200 == 0:
            print(f"  bootstrap {b}/{args.boot}")

    every = pd.Series(True, index=T.index)
    TAB = {"macro": table(every), "weighted": table(every, weighted=True)}
    dev = max(abs(B[(k, nm, w)][0] - TAB[w].loc[nm, k]) for k in bmodes for nm in sets for w in TAB)
    print(f"[check] original test set vs the tables above: max |difference| = {dev:.4f}")
    if args.experts:
        dev = max(abs(B[("all four (experts)", nm, w)][0] - B[(first, nm, w)][0]) for nm in sets for w in TAB)
        print(f"[check] mean of the four expert logits vs final: max |difference| = {dev:.4f}")

    rows = []
    for w in TAB:
        for nm in sets:
            row = {"average": w, "statements": nm, "n": len(S_IDX[nm])}
            for k in RUNS:
                v = B[(k, nm, w)]
                row[k], (row[k + " lo"], row[k + " hi"]) = v[0], np.percentile(v[1:], [2.5, 97.5])
            for k in list(RUNS)[1:]:
                dk = f"ours - {k}"
                d = B[(first, nm, w)] - B[(k, nm, w)]
                row[dk], (row[dk + " lo"], row[dk + " hi"]) = d[0], np.percentile(d[1:], [2.5, 97.5])
                row[dk + " sig"] = bool(row[dk + " lo"] > 0 or row[dk + " hi"] < 0)
            rows.append(row)
    BT = pd.DataFrame(rows)

    def cell(r, c):
        star = "*" if r.get(c + " sig", False) else " "
        return f"{r[c]:+.3f} [{r[c + ' lo']:+.3f}, {r[c + ' hi']:+.3f}]{star}" if c.startswith("ours - ") \
            else f"{r[c]:.3f} [{r[c + ' lo']:.3f}, {r[c + ' hi']:.3f}]"

    bb = ([BB] if BB in RUNS and args.blackbox_probs else []) + ([EX] if EX else [])   # shown next to our models
    shown = list(bmodes) + bb + [f"ours - {k}" for k in list(bmodes)[1:] + bb]
    for w in TAB:
        P = BT[BT.average == w].set_index("statements")
        print(f"\nPAIRED BOOTSTRAP, {w.upper()} AUROC, mean over the seeds, 95% CI from {args.boot} resamples of the "
              f"{n} test records (* = CI of the difference excludes 0)")
        print(pd.DataFrame({c: [cell(r, c) for _, r in P.iterrows()] for c in shown}, index=P.index)
              .assign(n=P["n"]).to_string())
    xm = [k for k in RUNS if k not in bmodes and k not in bb]       # the family experts of ours (--experts)
    for w in TAB if xm else []:
        P = BT[BT.average == w].set_index("statements")
        print(f"\nFAMILY EXPERTS OF OURS, {w.upper()} AUROC (rows: variant; columns: statement sets)")
        print(pd.DataFrame({k: [cell(r, k) for _, r in P.iterrows()] for k in [first] + xm}, index=P.index).T
              .to_string())
        print(f"\n  ours minus each variant, {w.upper()} (* = CI excludes 0)")
        print(pd.DataFrame({k: [cell(r, f"ours - {k}") for _, r in P.iterrows()] for k in xm}, index=P.index).T
              .to_string())
    bout = out.with_name(out.stem + f"_boot{args.boot}{'_experts' if args.experts else ''}.csv")
    BT.to_csv(bout, index=False)
    print(f"\nsaved -> {bout}")