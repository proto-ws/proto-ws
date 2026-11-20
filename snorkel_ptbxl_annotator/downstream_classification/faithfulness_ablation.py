"""
faithfulness_ablation.py -- deletion tests on trained models (no retraining).

Does the trained model actually use the evidence its explanation shows?  Each model is loaded exactly as in
eval_ablation.py and evaluated on the SAME test records as eval_ablation.py (benchmark protocol, --records all),
several times, each time with one piece of evidence removed at inference:

  drop_family:<fam>    the family is removed exactly as modality_dropout does during training
                       (embeddings 0, token mask False) -> in-distribution, the model has seen it
  drop_group:<fam>/<g> mean ablation of one predicate group (e.g. qrs/RBBB) at the level the statement read-outs see:
                       for every (statement, superclass, group) key of that group, the attention-pooled prototype
                       similarities and the pooled logsumexp baseline are replaced by their mean over the test records
                       that have the family. The group then carries no per-ECG information, but its features keep a
                       TYPICAL value (records without the family stay 'empty').
                       --group_ablation token: the older token-level variant (each token's similarity -> the mean over
                       all tokens). That value lies below almost every real pooled value, so it can push a read-out
                       outside its training range (seen as AUROCs far below 0.5) -- kept only for comparison.
  drop_random:<fam>/<g>#r  (--random_frac x) a random share x of one group's prototypes is removed, --random_reps
                       draws per group: their pooled similarities -> their mean (as drop_group, per prototype), and the
                       pooled logsumexp baseline of each affected key is recomputed over its remaining prototypes (a key
                       that loses all its prototypes -> its mean, exactly as drop_group). The control for an
                       expert-curated removal: does the model react at all when part of a group is taken away?
                       Written to faithfulness_<split>_random_*.csv, so the standard result files stay untouched.
  drop_residual        all groups that name no predicate at once (RESIDUAL_GROUPS: qrs/uncertain, st/uncertain,
                       prav/unknown, axv/uncertain), mean ablation as drop_group: do the predictions rest on the named
                       groups? Targets: the target statements of all four families (drop_rest = the other statements).
                       --no_residual: off.

Faithful explanations predict WHERE the AUROC drops. Every intervention has a set of TARGET statements, fixed
a priori from the predicates of the labeling functions (FAMILY_TARGETS / GROUP_TARGETS below, NOT chosen from the
results), e.g. drop_group:qrs/RBBB -> CRBBB, IRBBB. Per intervention (drop = AUROC lost, > 0 = worse):
  drop_macro    mean AUROC drop over all statements of the task
  drop_target   mean AUROC drop over its target statements
  drop_rest     mean AUROC drop over all other statements
  specificity   drop_target - drop_rest   (> 0: the evidence is used where the explanation says it is)
95% CIs: paired bootstrap of the test records (Strodthoff protocol: 1,000 resamples, a resample missing a
statement is redrawn; the same resamples for every intervention). * = CI excludes 0.
noweak models have no predicate groups (one group "ALL") -> only the family deletions run.

    python faithfulness_ablation.py --variant all4_avg_linhead --modes full --seeds 42 --smoke
    python faithfulness_ablation.py --variant all4_avg_linhead --modes full,noweak --seeds 42,43,44
    python faithfulness_ablation.py --task form --variant all4_avg_linhead --modes full,noweak --seeds 42,43,44
    python faithfulness_ablation.py --variant all4_avg_linhead --modes full --seeds 42,43,44 --random_frac 0.25 \
        --n_boot 0 --no_families      # random removal of 25% of each group (10 draws) next to the whole-group deletion

Output, per model (next to the checkpoint):
    faithfulness_<split>_summary.csv     one row per intervention (drops, CIs, targets)
    faithfulness_<split>_per_class.csv   one row per statement: baseline AUROC and drop per intervention
    faithfulness_<split>_probs.npz       records, y, p__<intervention>  (also input for bootstrap_auc.py faithfulness)
and over all models of the call: <ABLATION_ROOT>/faithfulness_<variant>_<split>_<modes>.csv (+ seed-mean table).
"""
import argparse
import multiprocessing as mp
import os
import warnings

import numpy as np
import pandas as pd
import torch

from ablation_common import *                                    # noqa: F401,F403
from eval_ablation import load_ckpt                              # noqa: E402
from bootstrap_auc import auc_columns, draw_resamples            # noqa: E402  (same AUROC + resampling protocol)

# =========================================================
# TARGET STATEMENTS (a priori, from the predicates of each family; PTB-XL statement names)
# A statement outside the task is ignored; with --task subdiag a statement counts as its subclass.
# =========================================================
FAMILY_TARGETS = {
    "qrs":  ["CRBBB", "IRBBB", "CLBBB", "ILBBB", "IVCD"],                      # wide QRS, RBBB, LBBB
    "st":   ["ISC_", "ISCAL", "ISCAS", "ISCIN", "ISCIL", "ISCLA", "ISCAN",     # ST deviation (ischaemic ST-T,
             "INJAS", "INJAL", "INJIL", "INJIN", "INJLA",                      #   injury, ST elevation /
             "STD_", "STE_", "NST_", "DIG"],                                   #   depression, digitalis)
    "prav": ["1AVB", "2AVB", "3AVB", "LPR", "WPW"],                            # PR interval / AV conduction
    "axv":  ["LAFB", "LPFB", "RVH", "LVH", "VCLVH", "HVOLT", "LVOLT"],         # axis and QRS voltage
}
GROUP_TARGETS = {                                     # groups without a matching PTB-XL statement have none
    "qrs/RBBB": ["CRBBB", "IRBBB"], "qrs/LBBB": ["CLBBB", "ILBBB"],
    "st/up": ["STE_"], "st/down": ["STD_", "DIG"],
    "prav/first_deg_avb": ["1AVB", "LPR"], "prav/wenckebach": ["2AVB"], "prav/mobitz_ii": ["2AVB"],
    "prav/high_grade_block": ["3AVB"], "prav/short_pr": ["WPW"],
    "axv/LAD": ["LAFB"], "axv/RAD": ["LPFB", "RVH"], "axv/LVH_V": ["LVH", "VCLVH", "HVOLT"], "axv/LOW_V": ["LVOLT"],
}


RESIDUAL_GROUPS = {"qrs": ["uncertain"], "st": ["uncertain"], "prav": ["unknown"], "axv": ["uncertain"]}


def targets_of(name):
    if name == "drop_residual":
        return sorted({t for v in FAMILY_TARGETS.values() for t in v})
    if name.startswith("drop_family:"):
        return FAMILY_TARGETS.get(name.split(":", 1)[1], [])
    if name.startswith("drop_group:"):
        return GROUP_TARGETS.get(name.split(":", 1)[1], [])
    if name.startswith("drop_random:"):
        return GROUP_TARGETS.get(name.split(":", 1)[1].split("#")[0], [])
    return []


# =========================================================
# INTERVENTIONS
# =========================================================
def drop_family(fam):
    """Same operation as modality_dropout, applied to every record."""
    def edit(inputs):
        z, m = inputs[fam]
        inputs[fam] = (torch.zeros_like(z), torch.zeros_like(m))
        return inputs
    return edit


def real_tokens(z):
    return z.abs().sum(-1) > 0                    # padding / invalid / dropped / absent tokens are exactly 0


class SimStats:
    """Forward hook on PrototypeLayer: mean similarity to every prototype over the real tokens."""
    def __init__(self):
        self.sum, self.n = None, 0

    def __call__(self, module, inp, out):
        s = out[real_tokens(inp[0])].double()     # (n_real_tokens, n_prototypes)
        self.sum = s.sum(0) if self.sum is None else self.sum + s.sum(0)
        self.n += s.shape[0]

    def mean(self):
        return (self.sum / max(self.n, 1)).float()


class SimReplace:
    """Forward hook on PrototypeLayer: similarities of the REAL tokens to the given prototypes -> constants.
    Padding / absent-family tokens keep their similarity, so a record without the family stays 'empty'."""
    def __init__(self, ids, values):
        self.ids, self.values = ids, values

    def __call__(self, module, inp, out):
        new = out.clone()
        new[..., self.ids] = self.values.to(out.dtype)
        return torch.where(real_tokens(inp[0]).unsqueeze(-1), new, out)


def key_order(pm):
    """(statement, superclass, group) keys in exactly the order HierarchicalPrototype.forward visits them."""
    return [(sub, sup, g) for sub in SUBCLASSES for g in pm.groups for sup in SUPERCLASS_KEYS if (sub, sup, g) in pm.group_map]


class PooledEvidence:
    """Hooks on ONE HierarchicalPrototype: the attention-pooled similarities (pm.attn) and the pooled logsumexp
    baseline (pm.attn_baseline) of every key -- the evidence the statement read-outs receive.
    mode "stats":   accumulate their mean over the records that have the family
    mode "replace": keys whose group is in self.groups -> that mean (records without the family untouched)
    mode "drop":    only single prototypes (drop_random): self.drop = {key: (column positions, kept prototype ids)};
                    those columns of the pooled similarities -> their mean, the key's logsumexp baseline recomputed over
                    the kept prototypes (kept ids None = the key lost all its prototypes -> means, as in "replace")"""
    def __init__(self, pm):
        self.pm, self.keys = pm, key_order(pm)
        self.sum, self.n = {"attn": {}, "base": {}}, {"attn": {}, "base": {}}
        self.mode, self.groups, self.i = "stats", set(), {"attn": 0, "base": 0}
        self.drop, self.sim = {}, None

    def _reset(self, module, args):
        self.i = {"attn": 0, "base": 0}

    def _sim(self, module, inp, out):
        """the similarities exactly as HierarchicalPrototype.forward uses them (temperature, gate), for the baseline"""
        if self.mode == "drop":
            pm = self.pm
            self.sim = (out * (1.0 + 19.0 * torch.sigmoid(pm.temperature_raw)) * torch.sigmoid(pm.proto_gate)).detach()

    def _base_pre(self, module, args):
        """drop mode: the logsumexp baseline of a key recomputed over its kept prototypes (records with the family)"""
        if self.mode != "drop":
            return None
        key = self.keys[self.i["base"]]
        if key not in self.drop or self.drop[key][1] is None:
            return None
        x, mask = args[0], args[1]
        new = torch.logsumexp(self.sim[:, :, self.drop[key][1]], dim=2).unsqueeze(-1).to(x.dtype)
        return (torch.where(mask.any(dim=1).view(-1, 1, 1), new, x), mask) + tuple(args[2:])

    def _check(self, module, args, out):
        assert self.i["attn"] == len(self.keys), \
            f"{self.i['attn']} pooling calls for {len(self.keys)} keys -- forward order changed?"

    def _hook(self, kind):
        def h(module, inp, out):
            key = self.keys[self.i[kind]]
            self.i[kind] += 1
            pooled, w = out
            present = inp[1].any(dim=1)                                   # (B,) family present in the record
            if self.mode == "stats":
                self.sum[kind][key] = self.sum[kind].get(key, 0) + pooled[present].double().sum(0)
                self.n[kind][key] = self.n[kind].get(key, 0) + int(present.sum())
                return None
            if self.mode == "drop":
                if key not in self.drop or key not in self.sum[kind]:
                    return None
                cols, keep = self.drop[key]
                if kind == "base" and keep is not None:                       # recomputed in _base_pre
                    return None
                m = (self.sum[kind][key] / max(self.n[kind][key], 1)).to(pooled.dtype)
                if keep is None:                                              # the key lost all its prototypes
                    new = m.expand_as(pooled)
                else:
                    new = pooled.clone()
                    new[:, cols] = m[cols]
                return torch.where(present.unsqueeze(-1), new, pooled), w
            if key[2] not in self.groups or key not in self.sum[kind]:
                return None
            m = (self.sum[kind][key] / max(self.n[kind][key], 1)).to(pooled.dtype)
            return torch.where(present.unsqueeze(-1), m.expand_as(pooled), pooled), w
        return h

    def handles(self):
        hs = [self.pm.register_forward_pre_hook(self._reset), self.pm.register_forward_hook(self._check),
              self.pm.proto.register_forward_hook(self._sim),
              self.pm.attn.register_forward_hook(self._hook("attn"))]
        if getattr(self.pm, "use_baseline", True):
            hs += [self.pm.attn_baseline.register_forward_pre_hook(self._base_pre),
                   self.pm.attn_baseline.register_forward_hook(self._hook("base"))]
        return hs


def group_ids(proto_module, group):
    ids = [v for (sub, sup, g), v in proto_module.group_map.items() if g == group]
    return torch.unique(torch.cat(ids)) if ids else None


def random_drops(pm, group, frac, rng):
    """drop_random: a random share `frac` of one group's prototypes -> ({key: (column positions, kept ids)}, n)"""
    ids = group_ids(pm, group)
    if ids is None:
        return {}, 0
    ids = ids.cpu().numpy()
    gone = set(rng.choice(ids, size=max(1, int(round(frac * len(ids)))), replace=False).tolist())
    drop = {}
    for key, idx in pm.group_map.items():
        if key[2] != group:
            continue
        idx = idx.cpu()
        hit = torch.tensor([int(i) in gone for i in idx], dtype=torch.bool)
        if bool(hit.any()):
            keep = idx[~hit]
            drop[key] = (torch.nonzero(hit).flatten().to(DEVICE), keep.to(DEVICE) if len(keep) else None)
    return drop, len(gone)


@torch.no_grad()
def predict_final(model, loader, edit=None, hooks=(), objs=()):
    """Final probabilities (B, C); `edit` changes the inputs, `hooks` = [(module, forward hook)],
    `objs` = objects whose .handles() register their own hooks (PooledEvidence)."""
    handles = [mod.register_forward_hook(h) for mod, h in hooks] + [h for o in objs for h in o.handles()]
    try:
        model.eval()
        fin, ys = [], []
        for batch in loader:
            inputs, _, y = prepare_inputs(batch, model.fams, DEVICE)
            if edit is not None:
                inputs = edit(inputs)
            logits, _, _, _ = model(inputs)
            fin.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(y.cpu().numpy())
    finally:
        for h in handles:
            h.remove()
    return np.vstack(fin), np.vstack(ys)


# =========================================================
# METRICS
# =========================================================
def positions(statements, cols):
    """positions within `cols` (the evaluated columns) of the given PTB-XL statements (task classes via CLASS_OF)"""
    want = {SUBCLASSES.index(CLASS_OF[s]) for s in statements if s in CLASS_OF}
    return [j for j, c in enumerate(cols) if c in want]


def mean_drop(A, k, pos):
    """AUROC drop of intervention k vs 'none' (index 0), averaged over the positions; works on (..., n_int, n_cols)"""
    if not pos:
        return np.nan if A.ndim == 2 else np.full(A.shape[0], np.nan)
    return np.nanmean(A[..., 0, pos] - A[..., k, pos], axis=-1)


def ci(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0 or np.isnan(v).all():
        return np.nan, np.nan
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


_BOOT = {}                                        # read by the forked bootstrap workers


def _boot_set(k):
    Y, P = _BOOT["Y"], _BOOT["P"][k]
    return np.stack([auc_columns(Y[i], P[i]) for i in _BOOT["resamples"]])


def evaluate_interventions(y, probs, cols, n_boot, seed_boot, jobs=1):
    """Point AUROCs (n_int, n_cols) and bootstrap AUROCs (n_boot, n_int, n_cols), paired over the interventions
    (one set of resamples for all); the prediction sets are spread over `jobs` forked CPU workers (numpy only)."""
    names = list(probs)
    Y = y[:, cols]
    A = np.stack([auc_columns(Y, probs[n][:, cols]) for n in names])
    if n_boot <= 0:
        return A, None, 0
    resamples, n_draws = draw_resamples(Y, n_boot, seed_boot)
    _BOOT.update(Y=Y, P=[probs[n][:, cols] for n in names], resamples=resamples)
    jobs = max(1, min(jobs, len(names), os.cpu_count() or 1))
    if jobs > 1:
        with mp.get_context("fork").Pool(jobs) as pool:
            per = pool.map(_boot_set, range(len(names)))
    else:
        per = [_boot_set(k) for k in range(len(names))]
    _BOOT.clear()
    return A, np.stack(per, axis=1), n_draws


# =========================================================
# ONE MODEL
# =========================================================
def run(args, mode, seed):
    odir = out_dir(args.variant, mode, seed)          # --smoke: this real checkpoint, 256 records, nothing saved
    ck_path = odir / "best.pt"
    assert ck_path.exists(), f"no checkpoint at {ck_path} -- train this variant first"
    ck = load_ckpt(ck_path)
    assert ck["variant"] == args.variant and ck["mode"] == mode and ck["seed"] == seed, \
        f"checkpoint metadata {ck['variant']}/{ck['mode']}/{ck['seed']} != requested {args.variant}/{mode}/{seed}"
    cfg = ck["cfg"]
    assert cfg == VARIANTS[args.variant], "the stored architecture differs from VARIANTS in ablation_common.py"
    assert ck.get("task", "all") == TASK, f"checkpoint was trained for --task {ck.get('task', 'all')}, not {TASK}"
    fams = [f for f in FAMS if f in cfg["fams"]]

    proto_npz = {f: load_prototypes(f, mode) for f in fams} if cfg["proto"] else {}   # same bank as in training
    model = AblationModel(cfg, proto_npz, ck["emb_dims"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    print(f"\n=== FAITHFULNESS {args.variant} | {mode} | seed {seed} | families={fams} proto={cfg['proto']} "
          f"fusion={cfg['fusion']} router={cfg['router']} | ckpt epoch {ck['epoch']} | {task_banner()}")

    label_map = load_labels()
    data = load_split(mode, args.split, fams, args.skip_fresh_check)
    recs = select_records(data, label_map, args.split, fams, args.records)          # = eval_ablation.py
    if args.smoke:
        recs = recs[:256]
    for f in fams:
        assert data[f]["emb"].shape[1] == ck["emb_dims"][f], f"{f}: embedding dim differs from training"
    loader = make_loader(recs, data, fams, label_map, batch_size=64)
    print(f"{args.split}: {len(recs)} records ({records_hash(recs)[:8]})")

    # ---------------- baseline (+ mean similarity per prototype, for the mean ablation) ----------------
    stats = {f: SimStats() for f in model.protos}                    # token level  (--group_ablation token)
    pooled = {f: PooledEvidence(model.protos[f]) for f in model.protos}  # pooled level (default)
    p0, y = predict_final(model, loader, hooks=[(model.protos[f].proto, stats[f]) for f in model.protos],
                          objs=list(pooled.values()))
    ev = odir / f"{args.split}_probs.npz"
    if ev.exists() and not args.smoke:
        z = np.load(ev, allow_pickle=True)
        same = np.array_equal(z["records"], np.array(recs)) and np.allclose(z["final"], p0, atol=1e-5)
        print("baseline identical to eval_ablation.py's predictions" if same else
              f"WARNING baseline differs from {ev.name} (other records or model) -- re-run eval_ablation.py?")
    support = y.sum(0).astype(int)
    cols = np.flatnonzero(support >= args.min_support)
    probs, n_protos = {"none": p0}, {"none": 0}

    # ---------------- interventions ----------------
    if args.families and len(fams) >= 2:
        for f in fams:
            name = f"drop_family:{f}"
            print("running", name)
            probs[name], _ = predict_final(model, loader, edit=drop_family(f))
            n_protos[name] = int(model.protos[f].proto.prototypes.shape[0]) if f in model.protos else 0
    if args.groups and cfg["proto"]:
        for f in model.protos:
            pm = model.protos[f]
            if pm.groups == ["ALL"]:
                print(f"{f}: prototypes without predicate groups (noweak) -> no group deletion")
                continue
            mean_sim = stats[f].mean().to(DEVICE)
            for g in GROUPS[f]:
                ids = group_ids(pm, g)
                if ids is None:
                    continue
                ids = ids.to(DEVICE)
                name = f"drop_group:{f}/{g}"
                print(f"running {name}  ({len(ids)} prototypes, {args.group_ablation} mean ablation)")
                if args.group_ablation == "pooled":
                    pooled[f].mode, pooled[f].groups = "replace", {g}
                    probs[name], _ = predict_final(model, loader, objs=[pooled[f]])
                else:
                    probs[name], _ = predict_final(model, loader, hooks=[(pm.proto, SimReplace(ids, mean_sim[ids]))])
                n_protos[name] = len(ids)
    if args.residual and cfg["proto"]:
        res = {f: [g for g in RESIDUAL_GROUPS.get(f, []) if g in model.protos[f].groups] for f in model.protos
               if model.protos[f].groups != ["ALL"]}
        res = {f: gs for f, gs in res.items() if gs}
        if res:
            n = 0
            for f, gs in res.items():
                pooled[f].mode, pooled[f].groups = "replace", set(gs)
                n += sum(len(i) for i in (group_ids(model.protos[f], g) for g in gs) if i is not None)
            print(f"running drop_residual  ({n} prototypes: " + ", ".join(f"{f}/{g}" for f, gs in res.items() for g in gs)
                  + f", {args.group_ablation} mean ablation)")
            assert args.group_ablation == "pooled", "drop_residual is implemented for the pooled mean ablation only"
            probs["drop_residual"], _ = predict_final(model, loader, objs=[pooled[f] for f in res])
            n_protos["drop_residual"] = n
    if args.random_frac > 0 and cfg["proto"]:
        # self-check: recomputing every key's baseline over ALL its prototypes must reproduce the predictions
        for f in model.protos:
            pooled[f].mode = "drop"
            pooled[f].drop = {k: (torch.empty(0, dtype=torch.long, device=DEVICE), v.to(DEVICE))
                              for k, v in model.protos[f].group_map.items()}
        p_chk, _ = predict_final(model, loader, objs=list(pooled.values()))
        dev = float(np.abs(p_chk - p0).max())
        assert dev < 1e-4, f"drop_random self-check failed: recomputing the evidence changes the predictions by {dev:.2e}"
        print(f"drop_random self-check ok (max |change| {dev:.1e})")
        rng = np.random.default_rng(args.random_seed)
        for f in model.protos:
            pm = model.protos[f]
            if pm.groups == ["ALL"]:
                continue
            for g in GROUPS[f]:
                if not GROUP_TARGETS.get(f"{f}/{g}"):
                    continue
                for r in range(args.random_reps):
                    drop, n = random_drops(pm, g, args.random_frac, rng)
                    if not drop:
                        break
                    name = f"drop_random:{f}/{g}#{r}"
                    if r == 0:
                        print(f"running drop_random:{f}/{g}  ({n} prototypes x {args.random_reps} draws)")
                    pooled[f].mode, pooled[f].drop = "drop", drop
                    probs[name], _ = predict_final(model, loader, objs=[pooled[f]])
                    n_protos[name] = n
            pooled[f].drop = {}

    # ---------------- metrics (point + paired bootstrap) ----------------
    n_boot = 0 if args.smoke else args.n_boot
    print(f"bootstrap: {n_boot} paired resamples x {len(probs)} prediction sets on {args.jobs} CPU workers ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A, B, n_draws = evaluate_interventions(y, probs, cols, n_boot, args.seed_boot, args.jobs)
    names = list(probs)
    allpos = list(range(len(cols)))
    kinds = {k: [j for j, c in enumerate(cols) if c in set(idx)] for k, idx in statement_kinds().items()}

    rows = []
    for k, name in enumerate(names):
        tgt = positions(targets_of(name), cols)
        rest = [j for j in allpos if j not in set(tgt)]
        low = [SUBCLASSES[cols[j]] for j in allpos if A[k, j] < 0.5 <= A[0, j] - 0.1 and support[cols[j]] >= args.min_support_list]
        r = dict(variant=args.variant, mode=mode, seed=seed, task=TASK, intervention=name, n_prototypes=n_protos[name],
                 group_ablation=args.group_ablation if name.startswith("drop_group") else "",
                 below_chance=",".join(low), n_below_chance=len(low),
                 macro_auroc=float(np.nanmean(A[k])), drop_macro=float(mean_drop(A, k, allpos)))
        for kn, kp in kinds.items():
            r[f"drop_{kn}"] = float(mean_drop(A, k, kp))
        in_task = {SUBCLASSES[cols[j]] for j in tgt}
        names_t = dict.fromkeys(CLASS_OF[t] for t in targets_of(name) if t in CLASS_OF and CLASS_OF[t] in in_task)
        r.update(targets=",".join(names_t), n_targets=len(tgt),
                 drop_target=float(mean_drop(A, k, tgt)), drop_rest=float(mean_drop(A, k, rest)))
        r["specificity"] = r["drop_target"] - r["drop_rest"]
        if B is not None:
            bm, bt, br = mean_drop(B, k, allpos), mean_drop(B, k, tgt), mean_drop(B, k, rest)
            for key, v in (("drop_macro", bm), ("drop_target", bt), ("drop_rest", br), ("specificity", bt - br)):
                r[f"{key}_lo"], r[f"{key}_hi"] = ci(v)
        rows.append(r)
    S = pd.DataFrame(rows)
    for key in ("drop_macro", "drop_target", "specificity"):
        S[f"{key}_sig"] = (S.get(f"{key}_lo", np.nan) > 0) | (S.get(f"{key}_hi", np.nan) < 0)
    per_class = pd.DataFrame({"subclass": [SUBCLASSES[c] for c in cols], "support": support[cols], "auroc_none": A[0]})
    for k, name in enumerate(names[1:], start=1):
        per_class[f"drop_{name}"] = A[0] - A[k]

    tag = args.split + ("_random" if args.random_frac > 0 else "")
    if not args.smoke:
        S.to_csv(odir / f"faithfulness_{tag}_summary.csv", index=False)
        per_class.to_csv(odir / f"faithfulness_{tag}_per_class.csv", index=False)
        np.savez_compressed(odir / f"faithfulness_{tag}_probs.npz", records=np.array(recs), y=y,
                            **{f"p__{k}": v for k, v in probs.items()})

    # ---------------- print ----------------
    print("\n" + "=" * 100 + f"\nDELETION TEST {args.variant} | {mode} | seed {seed} | baseline macro AUROC "
          f"{np.nanmean(A[0]):.4f} over {len(cols)} statements | drop = AUROC lost (> 0 = worse)"
          + (f" | {n_boot} resamples ({n_draws} drawn)" if B is not None else "") + "\n" + "=" * 100)
    cis = lambda r, k: (f"[{r[k + '_lo']:+.3f},{r[k + '_hi']:+.3f}]" if f"{k}_lo" in r and not np.isnan(r[f"{k}_lo"])
                        else " " * 15)
    star = lambda r, k: "*" if r.get(f"{k}_sig", False) else " "
    kn = list(kinds)
    print(f"{'intervention':31s} {'#p':>4s} {'drop macro':>23s} " + " ".join(f"{k[:6]:>6s}" for k in kn)
          + f"  {'#t':>2s} {'drop target':>23s} {'rest':>7s} {'specificity':>24s}")
    for _, r in S.iloc[1:].iterrows():
        t = (f"{r.drop_target:+.3f} {cis(r, 'drop_target')}{star(r, 'drop_target')} {r.drop_rest:+.4f} "
             f"{r.specificity:+.3f} {cis(r, 'specificity')}{star(r, 'specificity')}") if r.n_targets else "   (no target statement)"
        print(f"{r.intervention:31s} {r.n_prototypes:4d} {r.drop_macro:+.4f} {cis(r, 'drop_macro')}{star(r, 'drop_macro')} "
              + " ".join(f"{r[f'drop_{k}']:+.3f}" for k in kn) + f"  {r.n_targets:2d} {t}")
    print("#p = prototypes removed, #t = target statements in the task; * = 95% CI excludes 0")
    bad = S[S.n_below_chance > 0]
    if len(bad):
        print(f"WARNING statements pushed BELOW chance (AUROC < 0.5, baseline >= 0.6, support >= {args.min_support_list}) "
              "-- the intervention is out of distribution there, its drop is not a pure 'reliance' measure:")
        for _, r in bad.iterrows():
            print(f"  {r.intervention:31s} {r.below_chance}")

    print(f"\nMost affected statements per intervention (largest drop, support >= {args.min_support_list}; "
          f"(t) = target):")
    for k, name in enumerate(names[1:], start=1):
        tg = {SUBCLASSES[cols[j]] for j in positions(targets_of(name), cols)}
        d = (per_class[per_class.support >= args.min_support_list]
             .sort_values(f"drop_{name}", ascending=False).head(args.top))
        print(f"  {name:31s} " + ", ".join(f"{r.subclass}{'(t)' if r.subclass in tg else ''} {r[f'drop_{name}']:+.3f}"
                                           for _, r in d.iterrows()))
    rnd = S[S.intervention.str.startswith("drop_random:")]
    if len(rnd):
        rnd = rnd.assign(group=rnd.intervention.str.split(":").str[1].str.split("#").str[0])
        T = rnd.groupby("group", sort=False).agg(removed=("n_prototypes", "first"), draws=("intervention", "size"),
                                                  drop_target=("drop_target", "mean"), target_sd=("drop_target", "std"),
                                                  target_max=("drop_target", "max"), drop_rest=("drop_rest", "mean"),
                                                  specificity=("specificity", "mean"))
        whole = {r.intervention.split(":", 1)[1]: (r.n_prototypes, r.drop_target)
                 for r in S.itertuples() if r.intervention.startswith("drop_group:")}
        T["group_size"] = [whole.get(g, (0, np.nan))[0] for g in T.index]
        T["whole_group_target"] = [whole.get(g, (0, np.nan))[1] for g in T.index]
        print(f"\nRANDOM REMOVAL {args.random_frac:.0%} of each group (mean / sd / max over the draws) vs the whole group "
              f"(drop_group) | drop = AUROC lost on the group's TARGETS")
        print(T.to_string(float_format=lambda v: f"{v:+.4f}"))
    print("\n--smoke: nothing saved" if args.smoke else f"\nsaved -> {odir}/faithfulness_{tag}_*.csv / _probs.npz")
    return S


def seed_table(S):
    """seed-mean per (mode, intervention) + in how many seeds the CI excludes 0."""
    S = S[S.intervention != "none"]
    S = S.assign(intervention=S.intervention.str.replace(r"#\d+$", "", regex=True))   # drop_random: draws pooled
    g = S.groupby(["mode", "intervention"], sort=False)
    T = g[["n_prototypes", "drop_macro", "drop_target", "drop_rest", "specificity"]].mean()
    T["n_prototypes"] = T.n_prototypes.round().astype(int)
    n = g.size()                                      # = seeds (x draws for drop_random)
    for key in ("drop_macro", "specificity"):
        if f"{key}_sig" in S:
            T[f"{key}_sig"] = g[f"{key}_sig"].sum().astype(int).astype(str) + "/" + n.astype(str)
    T["n_targets"] = g.n_targets.first()
    if "specificity_sig" in T:
        T.loc[T.n_targets == 0, "specificity_sig"] = "-"
    return T.reset_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all4_avg_linhead")
    ap.add_argument("--modes", default="full", help="comma list, e.g. full,noweak")
    ap.add_argument("--seeds", default="42", help="comma list, e.g. 42,43,44")
    ap.add_argument("--task", default="all", choices=TASKS + ["71"],
                    help="PTB-XL label set (read by ablation_common at import): all (71) | diag | form | rhythm | subdiag")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--records", default="all", choices=["all", "common"], help="as in eval_ablation.py")
    ap.add_argument("--min_support", type=int, default=1, help="statements in the macro AUROC (1 = all, as in the benchmark)")
    ap.add_argument("--min_support_list", type=int, default=10, help="only for the 'most affected statements' list")
    ap.add_argument("--top", type=int, default=5, help="most affected statements printed per intervention")
    ap.add_argument("--n_boot", type=int, default=1000, help="paired bootstrap resamples (0 = no CIs); --smoke: 0")
    ap.add_argument("--seed_boot", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8, help="CPU workers for the bootstrap (1 = no multiprocessing)")
    ap.add_argument("--group_ablation", default="pooled", choices=["pooled", "token"],
                    help="pooled = mean of the pooled group evidence (default); token = older token-level mean")
    ap.add_argument("--random_frac", type=float, default=0.0,
                    help="drop_random: share of each predicate group's prototypes removed at random (0 = off, e.g. 0.25)")
    ap.add_argument("--random_reps", type=int, default=10, help="drop_random: random draws per group")
    ap.add_argument("--random_seed", type=int, default=0)
    ap.add_argument("--no_families", dest="families", action="store_false")
    ap.add_argument("--no_groups", dest="groups", action="store_false")
    ap.add_argument("--no_residual", dest="residual", action="store_false",
                    help="skip drop_residual (all groups without a predicate removed at once)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip_fresh_check", action="store_true")
    args = ap.parse_args()
    assert args.variant in VARIANTS, f"unknown variant {args.variant}"
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    allS = pd.concat([run(args, m, s) for m in modes for s in seeds], ignore_index=True)
    out = ABLATION_ROOT / (f"faithfulness_{args.variant}_{args.split}{'_random' if args.random_frac > 0 else ''}"
                           f"_{'-'.join(modes)}.csv")
    if not args.smoke:
        allS.to_csv(out, index=False)
    T = seed_table(allS)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None); pd.set_option("display.max_colwidth", 40)
    for mode, t in T.groupby("mode", sort=False):
        print(f"\n===== {args.variant} | {mode} | {TASK} | mean over seeds {seeds} (drop > 0 = worse) =====")
        print(t.drop(columns="mode").to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\n--smoke: nothing saved" if args.smoke else f"\nall models -> {out}")