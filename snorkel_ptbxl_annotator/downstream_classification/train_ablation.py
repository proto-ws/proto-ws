"""
train_ablation.py -- trains ONE variant of the architectural ablation (see VARIANTS in ablation_common.py).

    python train_ablation.py --list
    python train_ablation.py --variant qrs      --modes full --seed 42 --smoke     # 2-epoch dry run first!
    python train_ablation.py --variant qrs      --modes full --seed 42
    python train_ablation.py --variant all_full --modes full,no_mask,mask_only
    python train_ablation.py --variant all4_avg_linhead --modes full --seed 42 --task form   # one PTB-XL task

Output (never touches your old checkpoints):
    <ABLATION_ROOT>/<variant>/<mode>/seed<seed>/        (ABLATION_ROOT = outputs/ablation[_<task>])
        config.json  train_log.csv  best.pt  train_summary.json  records_{train,val}.npy
"""
import os, sys, json, time, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablation_common import *   # noqa: F401,F403  (single source of truth for data/model/recipe)

# ---------------------------------------------------------
# TRAINING RECIPE: identical for every variant.  Defaults = your current train_hierarchical_3head.py.
# If you change anything here you must retrain ALL variants (otherwise the ablation is not controlled).
# ---------------------------------------------------------
RECIPE = dict(
    batch_size=256, epochs=150, patience=30,
    proto_lr=3e-4, other_lr=2e-3, other_wd=1e-2, grad_clip=5.0,
    aux_w=0.3,                     # weight of the per-expert BCE terms (only if >1 expert)
    class_weighted_loss=True,      # extra log-inverse-frequency BCE term (as in the current script)
    lambda_route_entropy=0.1,      # router: entropy penalty            (only if router)
    balance_w=0.05,                # router: usage balance (target 1/K) (only if router)
    entropy_bonus=0.02,            # router: early entropy bonus        (only if router)
    router_kl_w=0.2,               # router: KL to expert-loss softmax  (only if router)
    modality_dropout_p=0.3,        # only if >= 2 families
    use_ema=True, ema_momentum=0.9, ema_start_frac=0.3,
    use_projection=True, projection_start=50, projection_every_frac=0.2,
    # ProtoECGNet-style grounding (all off here; switched on by the variants *_pe / *_pe_proj):
    clst=0.0, sep=0.0,             # clustering / separation weights (proto_cluster_sep)
    push_every=0, push_start=10,   # hard push (project_prototypes hard=True) every k epochs from push_start on
    final_push_from="",            # variant whose best.pt gets a final hard push + last-layer step (prototypes frozen)
    final_epochs=10, final_lr=2e-4,
    patience_start=0,              # early-stopping patience only counts from this epoch on (0 = from the start)
)


def load_proto_npz(mode, fams):
    return {f: load_prototypes(f, mode) for f in fams}     # restricted / relabelled to the task (ablation_common)

def compute_loss(model, logits, experts, w, inputs, y, epoch, R, criterion, class_weights, masked_bce, cl_w=None):
    loss = criterion(logits, y)
    if R["class_weighted_loss"]:
        per = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        loss = loss + (per * class_weights.unsqueeze(0)).mean()

    K = experts.shape[-1]
    keep = {f: inputs[f][1].any(dim=1).float().unsqueeze(1) for f in model.fams}   # (B,1), 0 if family dropped

    if w is not None:
        entropy_mean = (-(w * torch.log(w + 1e-8)).sum(dim=-1)).mean()
        usage = w.mean(dim=(0, 1))
        balance = ((usage - 1.0 / K) ** 2).sum()
        entropy_frac = max(0.0, 1 - epoch / (R["epochs"] * 0.2))
        loss = loss + R["lambda_route_entropy"] * entropy_mean + R["balance_w"] * balance
        loss = loss - R["entropy_bonus"] * entropy_frac * entropy_mean

    if K > 1:
        aux = 0.0
        for k, name in enumerate(model.expert_names):
            lg = experts[..., k]
            aux = aux + (masked_bce(lg, y, keep[name]) if name in keep else criterion(lg, y))
        loss = loss + R["aux_w"] * aux

    if w is not None:
        losses = []
        for k, name in enumerate(model.expert_names):
            l = F.binary_cross_entropy_with_logits(experts[..., k], y, reduction="none")
            if name in keep:
                l = l + (1 - keep[name]) * 10.0
            losses.append(l)
        target_w = torch.softmax(-torch.stack(losses, dim=-1).detach() / 0.1, dim=-1)
        router_loss = F.kl_div(torch.log(w + 1e-8), target_w, reduction="none").sum(-1).mean()
        loss = loss + R["router_kl_w"] * router_loss
    for f in model.heads:
        if hasattr(model.heads[f], "l1"):
            loss = loss + R.get("head_l1", 1e-4) * model.heads[f].l1()
    for f, (M, lam) in (cl_w or {}).items():        # variants *_cl*: ProtoECGNet's prototype contrastive loss
        loss = loss + lam * prototype_contrastive_loss(model.protos[f].proto.prototypes, M)
    return loss


def run(variant, mode, seed, args):
    cfg = VARIANTS[variant]
    validate_cfg(cfg)
    R = dict(RECIPE)
    R.update(cfg.get("recipe", {}))          # variant-specific schedule (e.g. all4_avg_linhead_short)
    if args.smoke:
        R.update(epochs=2, projection_start=0, ema_start_frac=0.0)
        if R["push_every"] > 0:
            R.update(push_every=1, push_start=1)
    final = bool(R["final_push_from"])
    if final:                                  # last-layer step after the final push: only the classification stage
        n_ep = 2 if args.smoke else R["final_epochs"]
        R.update(epochs=n_ep, patience=n_ep, use_ema=False, use_projection=False, clst=0.0, sep=0.0, push_every=0)

    odir = out_dir(variant, mode, seed, args.smoke)
    if (odir / "best.pt").exists() and not args.overwrite:
        old = json.loads((odir / "config.json").read_text()) if (odir / "config.json").exists() else {}
        old_policy = old.get("records_policy", "common")
        if old_policy == args.records:
            print(f"[skip] {odir/'best.pt'} already exists (use --overwrite to retrain)")
            return
        print(f"[retrain] {odir/'best.pt'} was trained with --records {old_policy}, requested {args.records}")
    odir.mkdir(parents=True, exist_ok=True)
    for stale in ("test_metrics.json", "test_per_class.csv", "test_probs.npz", "train_summary.json"):
        if (odir / stale).exists():
            (odir / stale).unlink()

    set_seed(seed)
    fams = [f for f in FAMS if f in cfg["fams"]]
    print(f"\n=== {variant} | {mode} | seed {seed} | families={fams} proto={cfg['proto']} "
          f"fusion={cfg['fusion']} router={cfg['router']} | {task_banner()} | out={odir}")

    # ---------------- data (embeddings are loaded ONLY for the active families) ----------------
    label_map = load_labels()
    data_tr = load_split(mode, "train", fams, args.skip_fresh_check)
    data_va = load_split(mode, "val",   fams, args.skip_fresh_check)
    train_records = select_records(data_tr, label_map, "train", fams, args.records)
    val_records   = select_records(data_va, label_map, "val",   fams, args.records)
    if args.smoke:
        train_records, val_records = train_records[:768], val_records[:256]
    h_tr, h_va = records_hash(train_records), records_hash(val_records)
    print(f"train records={len(train_records)} ({h_tr[:8]})  val records={len(val_records)} ({h_va[:8]})")
    np.save(odir / "records_train.npy", np.array(train_records)); np.save(odir / "records_val.npy", np.array(val_records))
    emb_dims = {f: int(data_tr[f]["emb"].shape[1]) for f in fams}

    sampler = MultiLabelBalancedBatchSampler(train_records, label_map, R["batch_size"], NUM_CLASSES, samples_per_class=1)
    train_loader = make_loader(train_records, data_tr, fams, label_map, batch_sampler=sampler)
    val_loader   = make_loader(val_records,  data_va, fams, label_map, batch_size=R["batch_size"])

    # class statistics from the TRAIN records only (the old script used all 21,799 records, i.e. val/test too)
    Ytr = np.array([label_map[r] for r in train_records])
    pos = Ytr.sum(0); neg = len(Ytr) - pos
    pos_weight = torch.clamp(torch.tensor(neg / (pos + 1e-6), dtype=torch.float32), max=20).to(DEVICE)
    cw = torch.tensor(np.log1p(1.0 / (pos + 1e-6)), dtype=torch.float32).to(DEVICE)
    class_weights = cw / cw.mean()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def masked_bce(lg, y, keep):
        l = F.binary_cross_entropy_with_logits(lg, y, reduction="none", pos_weight=pos_weight)
        return (l * keep).sum() / (keep.sum() * y.shape[1] + 1e-8)

    # ---------------- model ----------------
    proto_npz = load_proto_npz(mode, fams) if cfg["proto"] else {}
    model = AblationModel(cfg, proto_npz, emb_dims).to(DEVICE)
    params = count_params(model)
    print("experts:", model.expert_names, "| params per block:", params)
    assert set(model.protos.keys()) <= set(fams) and set(model.pools.keys()) <= set(fams)

    if final:
        src = out_dir(R["final_push_from"], mode, seed, args.smoke) / "best.pt"
        assert src.exists(), f"no source checkpoint {src} (train --variant {R['final_push_from']} first)"
        ck_src = torch.load(src, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck_src["state_dict"])
        print(f"source {src} (epoch {ck_src.get('epoch')}, best val {ck_src.get('best_val_auc', float('nan')):.4f})")

    proto_params = [p for f in model.protos for p in model.protos[f].proto.parameters()]
    pid = {id(p) for p in proto_params}
    other = [p for p in model.parameters() if id(p) not in pid]
    print(f"prototype tensors that are nn.Parameters: {len(proto_params)}"
          + ("  (WARNING: prototypes are buffers -> only EMA/projection change them)" if cfg["proto"] and not proto_params else ""))
    
    cl_w = {}                                        # variants *_cl*: {fam: (M, lambda)} (train labels only)
    if cfg.get("proto_cl", 0) > 0:
        assert cfg["proto"] and proto_params, "the contrastive loss needs prototypes that are nn.Parameters"
        J = jaccard_cooccurrence(Ytr)
        for f in model.protos:
            W = prototype_pair_weights(model.protos[f], J, cfg.get("cl_pairs", "statement"))
            ok = ~torch.isnan(W)
            lam = cfg["proto_cl"] * ((W.shape[0] / 936) ** 1.5 if cfg.get("cl_scale") == "per_prototype" else 1.0)
            print(f"[contrastive {cfg['cl_pairs']}] {f}: {W.shape[0]} prototypes | mean C = {W[ok].mean().item():.3f} "
                  f"| pairs with C > 0: {(W[ok] > 0).float().mean().item():.1%} | lambda = {lam:.0f}")
            cl_w[f] = (contrastive_matrix(W).to(DEVICE), lam)
    groups, max_lr = [], []
    if proto_params and not final:                   # final stage: the pushed prototypes stay fixed
        groups.append({"params": proto_params, "lr": R["proto_lr"], "weight_decay": 0.0}); max_lr.append(R["proto_lr"])
    o_lr = R["final_lr"] if final else R["other_lr"]
    groups.append({"params": other, "lr": o_lr, "weight_decay": R["other_wd"]}); max_lr.append(o_lr)
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr,
                                                    steps_per_epoch=len(train_loader), epochs=R["epochs"])

    # projection needs normalised train embeddings + (subclass, group) -> rows
    gi, emb_norm = {}, {}
    if cfg["proto"] and (R["use_projection"] or R["push_every"] > 0 or final):
        for f in fams:
            gi[f] = build_group_indices(data_tr[f]["meta"], label_map, f, all_group=(mode == "noweak"))
            emb_norm[f] = F.normalize(data_tr[f]["emb"].to(DEVICE), dim=1)

    config = dict(variant=variant, mode=mode, seed=seed, smoke=args.smoke, cfg=cfg, recipe=R, emb_dims=emb_dims,
                  task=TASK, classes=SUBCLASSES,
                  params=params, n_train=len(train_records), n_val=len(val_records),
                  train_records_hash=h_tr, val_records_hash=h_va,
                  files={f: data_tr[f]["emb_path"] for f in fams},
                  torch=torch.__version__, started=time.strftime("%Y-%m-%d %H:%M:%S"), records_policy=args.records)
    (odir / "config.json").write_text(json.dumps(config, indent=2))

    if final:                                        # final hard push, val before / after -> final_push.json
        P0 = predict(model, val_loader, DEVICE)
        auc_src = macro_auc(P0["y"], P0["final"])
        rows = []
        for f in model.protos:
            res = project_prototypes(model.protos[f], emb_norm[f], gi[f], hard=True)
            ids = data_tr[f]["meta"]["ecg_id"].to_numpy()
            rows += [dict(family=f, proto=k, row=r, ecg_id=int(ids[r]), cos_before=c) for k, (r, c) in res.items()]
            model.protos[f].proto.requires_grad_(False)
            n_all = model.protos[f].proto.prototypes.shape[0]
            cs = [c for _, c in res.values()]
            print(f"  {f}: {len(res)}/{n_all} prototypes pushed | cosine before: mean {np.mean(cs):.3f}" if cs else f"  {f}: none")
        pd.DataFrame(rows).to_csv(odir / "projection.csv", index=False)
        P1 = predict(model, val_loader, DEVICE)
        auc_push = macro_auc(P1["y"], P1["final"])
        (odir / "final_push.json").write_text(json.dumps(dict(source=str(src), val_source=auc_src, val_pushed=auc_push), indent=2))
        print(f"final push: val source {auc_src:.4f} -> pushed {auc_push:.4f}; last-layer step ({R['epochs']} epochs, "
              f"prototypes frozen)")

    # ---------------- train ----------------
    ema_start = int(R["epochs"] * R["ema_start_frac"])
    proj_every = max(1, int(R["epochs"] * R["projection_every_frac"]))
    best_auc, patience, log, best_epoch = -1.0, 0, [], -1

    for epoch in range(R["epochs"]):
        t0 = time.time()
        model.train()
        losses, gl = [], []
        for batch in train_loader:
            inputs, gids, y = prepare_inputs(batch, model.fams, DEVICE)
            inputs = modality_dropout(inputs, R["modality_dropout_p"])
            optimizer.zero_grad()
            logits, experts, w, sims = model(inputs)
            loss = compute_loss(model, logits, experts, w, inputs, y, epoch, R, criterion, class_weights, masked_bce, cl_w)
            if R["clst"] > 0 or R["sep"] > 0:            # variants *_pe: ProtoECGNet-style grounding terms
                lc, lsep = proto_cluster_sep(model, sims, inputs, y, gids)
                loss = loss + R["clst"] * lc + R["sep"] * lsep
                gl.append((float(lc), float(lsep)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=R["grad_clip"])
            optimizer.step(); scheduler.step()
            losses.append(loss.item())
            for f in model.protos:
                model.protos[f].proto.normalize_prototypes()
            if R["use_ema"] and cfg["proto"] and epoch >= ema_start:
                for f in model.protos:
                    group_prototype_update(model.protos[f], inputs[f][0], sims[f], y, gids[f], f, inputs[f][1],
                                           R["ema_momentum"])

        if cfg["proto"] and R["push_every"] > 0 and epoch + 1 >= R["push_start"] and (epoch + 1) % R["push_every"] == 0:
            msg = []
            for f in model.protos:                       # hard push, training continues (variants *_pe)
                res = project_prototypes(model.protos[f], emb_norm[f], gi[f], hard=True)
                msg.append(f"{f} cos before {np.mean([c for _, c in res.values()]):.3f}" if res else f"{f} -")
            print(f"push after epoch {epoch}: " + " | ".join(msg))

        P = predict(model, val_loader, DEVICE)
        auc_final = macro_auc(P["y"], P["final"])
        auc_exp = {n: macro_auc(P["y"], p) for n, p in P["experts"].items()}
        row = dict(epoch=epoch, loss=float(np.mean(losses)), val_auc=auc_final, secs=round(time.time() - t0, 1),
                   **{f"val_auc_{n}": a for n, a in auc_exp.items()})
        if P["w"] is not None:
            for n, v in zip(model.expert_names, P["w"].mean(axis=(0, 1))):
                row[f"w_{n}"] = float(v)
        if gl:
            row["clst"], row["sep"] = (float(v) for v in np.mean(gl, axis=0))
        with torch.no_grad():                        # value of the contrastive term per family (before weighting)
            for f, (M, lam) in cl_w.items():
                row[f"cl_{f}"] = float(prototype_contrastive_loss(model.protos[f].proto.prototypes, M))
        log.append(row)
        pd.DataFrame(log).to_csv(odir / "train_log.csv", index=False)
        print(f"[{variant}|{mode}] ep {epoch:3d} loss={row['loss']:.4f} VAL={auc_final:.4f} "
              + " ".join(f"{n}={a:.4f}" for n, a in auc_exp.items())
              + (f" clst={row['clst']:.3f} sep={row['sep']:.3f}" if gl else "") + f" ({row['secs']}s)")

        if auc_final > best_auc:
            best_auc, patience, best_epoch = auc_final, 0, epoch
            tmp = odir / "best.pt.tmp"
            torch.save(dict(state_dict=model.state_dict(), cfg=cfg, variant=variant, mode=mode, seed=seed, task=TASK,
                            epoch=epoch, best_val_auc=best_auc, emb_dims=emb_dims, recipe=R,
                            train_records_hash=h_tr, val_records_hash=h_va, records_policy=args.records), tmp)
            os.replace(tmp, odir / "best.pt")
        elif epoch >= R["patience_start"]:
            patience += 1
            if patience >= R["patience"]:
                print("early stopping"); break

        if cfg["proto"] and R["use_projection"] and epoch > R["projection_start"] and epoch % proj_every == 0:
            print("projecting prototypes")
            for f in model.protos:
                project_prototypes(model.protos[f], emb_norm[f], gi[f])
                model.protos[f].proto.normalize_prototypes()

    (odir / "train_summary.json").write_text(json.dumps(
        dict(best_epoch=best_epoch, best_val_auc=best_auc, epochs_run=len(log), finished=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
    print(f"done: best val macro AUC = {best_auc:.4f} (epoch {best_epoch}) -> {odir/'best.pt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant"); ap.add_argument("--modes", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip_fresh_check", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 epochs on a few hundred records, writes to <ABLATION_ROOT>/_smoke")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--task", default="all", choices=TASKS + ["71"],
                    help="PTB-XL label set (read by ablation_common at import): all (71) | diag | form | rhythm | subdiag")
    ap.add_argument("--records", default="all", choices=["all", "common"],
                    help="all = every record with >= 1 family (missing families enter as dropped); common = old behaviour")
    args = ap.parse_args()
    if args.list or not args.variant:
        for k, v in VARIANTS.items():
            print(f"{k:14s} {v}")
        sys.exit(0)
    assert args.variant in VARIANTS, f"unknown variant {args.variant}; use --list"
    for m in args.modes.split(","):
        run(args.variant, m.strip(), args.seed, args)