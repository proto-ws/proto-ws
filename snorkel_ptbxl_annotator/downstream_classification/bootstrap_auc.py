"""
bootstrap_auc.py -- 95% bootstrap confidence intervals for macro AUROC (71 SCP statements), and paired
differences between models evaluated on the SAME test records.

Protocol = Strodthoff et al. (PTB-XL benchmark, Appendix I):
  * point estimate on the whole test set; 95% CI from 1,000 bootstrap resamples of the test records
  * sparsely populated statements are NOT excluded: macro AUROC over every statement with >= 1 positive
    test record (with the stratified PTB-XL folds this is all 71)
  * a resample without at least one positive for every statement is discarded and redrawn
  * the same set of resamples is used for every model (paired bootstrap; fixed seed -> reproducible)
A difference whose 95% CI excludes 0 is significant at the 5% level.
Summary-table format: "auroc_pm" = point estimate and the maximal absolute deviation to the CI bounds,
e.g. 0.873(09) = 0.873 +- 0.009 (as in their tables).

Three entry points (all read the files your scripts already write):

  # 1) whole architectural ablation of one or more modes, vs a reference variant
  python bootstrap_auc.py ablation --modes full --seed 42 --ref all_full
  python bootstrap_auc.py ablation --modes full,no_mask,mask_only --variants all_full --ref all_full --ref_mode full

  # 2) faithfulness interventions (faithfulness_ablation.py) vs no intervention
  python bootstrap_auc.py faithfulness --variant all_full --mode full --seed 42

  # 3) any two prediction files (diff = B - A)
  python bootstrap_auc.py files --a A/test_probs.npz --b B/test_probs.npz --out A_vs_B.csv

Label sets: "71" = the 71-statement macro AUROC (the reported number), plus "diagnostic" / "form" / "rhythm" =
the macro AUROC over those statement groups WITHIN the 71 outputs (subsets, no aggregation; same resamples).
With --task diag|form|rhythm|subdiag (models trained on that PTB-XL task, see ablation_common.py) the label set is
the task itself, e.g. "form" = macro AUROC over the 19 form statements, and the files come from
outputs/ablation_<task>/:
  python bootstrap_auc.py ablation --task form --modes full,noweak --variants all4_avg_linhead \
      --ref all4_avg_linhead --ref_mode full --seed 42 --tag all4_avg_linhead
--targets (task all): also the a-priori TARGET statements of each family (faithfulness_ablation.FAMILY_TARGETS),
all 33 targets and the 38 non-targets as label sets (subsets of the 71 outputs, same resamples), e.g. weak labels
vs none on the targets (diff = model - reference):
  python bootstrap_auc.py ablation --modes full,noweak,mask_only --variants all4_avg_linhead_sched \
      --ref all4_avg_linhead_sched --ref_mode noweak --seed 42 --targets --tag targets
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ablation_common import (ABLATION_ROOT, VARIANTS, out_dir, TASK, TASKS, NUM_CLASSES, statement_kinds,   # noqa: E402
                             SUBCLASSES, CLASS_OF)
from eval_ablation import PTBXL_5, aggregate                    # noqa: E402

N_BOOT = 1000
MIN_SUPPORT = 1                 # every statement with >= 1 positive test record (sparse classes not excluded)
SEED = 0
SUPERS = list(PTBXL_5)
MAIN = "71" if TASK == "all" else TASK          # name of the task's macro AUROC in the tables / csv


# =========================================================
# AUROC (vectorised over columns; identical to sklearn's roc_auc_score incl. ties)
# =========================================================
def auc_columns(y, p):
    """Per-column AUROC via the Mann-Whitney rank formula; NaN where a column has only one class."""
    y = np.asarray(y, dtype=float)
    n_pos = y.sum(0)
    n_neg = len(y) - n_pos
    r = rankdata(p, axis=0)                              # average ranks for ties
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((r * y).sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc[(n_pos == 0) | (n_neg == 0)] = np.nan
    return auc


def draw_resamples(Y, n_boot, seed, max_factor=1000):
    """n_boot resamples of the rows of Y (indices), each containing >= 1 positive in EVERY column of Y;
    resamples that miss a column are discarded and redrawn (Strodthoff et al.). Returns (list, n_draws)."""
    Y = np.asarray(Y)
    rng = np.random.default_rng(seed)
    out, n_draws = [], 0
    while len(out) < n_boot:
        idx = rng.integers(0, len(Y), len(Y))
        n_draws += 1
        if Y[idx].sum(0).min() > 0:
            out.append(idx)
        assert n_draws < max_factor * n_boot, "almost no resample contains every class -- raise --min_support"
    return out, n_draws


def target_sets():
    """--targets (task all): class indices of the 71 outputs for the a-priori target statements of each family,
    all targets together and the other statements (the lists of faithfulness_ablation.FAMILY_TARGETS)."""
    from faithfulness_ablation import FAMILY_TARGETS             # imported here: that module imports this one
    assert TASK == "all", "--targets needs the 71-statement task"
    name = {"qrs": "QRS", "st": "ST", "prav": "PR/AV", "axv": "AXV"}
    idx = lambda sts: sorted({SUBCLASSES.index(CLASS_OF[s]) for s in sts if s in CLASS_OF})
    out = {f"{name[f]} targets": idx(s) for f, s in FAMILY_TARGETS.items()}
    out["targets"] = idx(sum(FAMILY_TARGETS.values(), []))
    out["non-targets"] = [c for c in range(NUM_CLASSES) if c not in set(out["targets"])]
    return out


def pm_string(auroc, lo, hi):
    """0.873(09): point estimate and the maximal absolute deviation to the CI bounds, in units of 0.001."""
    return f"{auroc:.3f}({int(round(max(auroc - lo, hi - auroc) * 1000)):02d})"


# =========================================================
# PAIRED BOOTSTRAP
# =========================================================
def paired_bootstrap(y, probs, ref, n_boot=N_BOOT, min_support=MIN_SUPPORT, seed=SEED, extra=None):
    """
    y:     (n_records, 71) labels
    probs: {name: (n_records, 71) probabilities}, all on the same records in the same order
    ref:   name of the reference model (differences are name - ref)
    extra: further label sets {name: class indices of the 71 outputs} (--targets: target_sets())
    Returns one row per (model, label set) with AUROC, 95% CI, difference to ref and its 95% CI.
    """
    assert ref in probs, f"reference {ref!r} not among {list(probs)}"
    y = np.asarray(y)
    cols71 = np.flatnonzero(y.sum(0) >= min_support)              # the task's classes with >= min_support positives
    kinds = dict(statement_kinds(), **(extra or {})) if y.shape[1] == NUM_CLASSES else {}
    groups = {k: [j for j, c in enumerate(cols71) if c in set(idx)]  # 71 task: statement groups (column subsets)
              for k, idx in kinds.items()}
    sets = {}
    for name, p in probs.items():
        Y, P = y[:, cols71], p[:, cols71]
        sets[name] = {MAIN: (Y, P)}                                # only the model's own outputs; nothing derived
        for k, j in groups.items():
            if j:
                sets[name][k] = (Y[:, j], P[:, j])

    def scores(name, idx=None):
        out = {}
        for tag, (Y, P) in sets[name].items():
            if idx is not None:
                Y, P = Y[idx], P[idx]
            if tag == "5":                       # superclass protocol: only records with >= 1 superclass label
                keep = Y.sum(1) > 0
                Y, P = Y[keep], P[keep]
            a = auc_columns(Y, P)
            out[tag] = np.nanmean(a)
            if tag == "5":
                for s, v in zip(SUPERS, a):
                    out[s] = v
        return out

    point = {n: scores(n) for n in probs}
    resamples, n_draws = draw_resamples(y[:, cols71], n_boot, seed)
    boot = {nm: {k: [] for k in point[nm]} for nm in probs}
    for idx in resamples:                       # one resample, shared by all models (paired)
        for nm in probs:
            for k, v in scores(nm, idx).items():
                boot[nm][k].append(v)

    rows = []
    for nm in probs:
        for k in point[nm]:
            b = np.asarray(boot[nm][k])
            d = b - np.asarray(boot[ref][k])
            lo, hi = np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)
            dlo, dhi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
            rows.append(dict(model=nm, label_set=k, auroc=point[nm][k], ci_low=lo, ci_high=hi,
                             pm=max(point[nm][k] - lo, hi - point[nm][k]), auroc_pm=pm_string(point[nm][k], lo, hi),
                             diff=point[nm][k] - point[ref][k], diff_low=dlo, diff_high=dhi,
                             significant=bool(nm != ref and (dlo > 0 or dhi < 0))))
    meta = dict(n_records=len(y), n_classes_71=len(cols71), n_boot=n_boot, min_support=min_support, n_draws=n_draws,
                sizes={k: len(j) for k, j in groups.items()})
    return pd.DataFrame(rows), meta


def align(files):
    """{name: (records, y, p)} -> common records, y, {name: p} (rows reordered to the common records)."""
    common = None
    for recs, _, _ in files.values():
        common = set(recs.tolist()) if common is None else common & set(recs.tolist())
    common = np.array(sorted(common))
    probs, y = {}, None
    for name, (recs, yy, p) in files.items():
        pos = {r: i for i, r in enumerate(recs.tolist())}
        sel = np.array([pos[r] for r in common])
        if y is None:
            y = yy[sel]
        else:
            assert np.array_equal(y, yy[sel]), f"{name}: labels differ on the common records"
        probs[name] = p[sel]
    dropped = {name: len(recs) - len(common) for name, (recs, _, _) in files.items() if len(recs) != len(common)}
    return y, probs, common, dropped


# =========================================================
# PRINT
# =========================================================
def report(df, meta, ref, title):
    f = lambda v: f"{v:.3f}"
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
    print(f"{meta['n_records']} test records | task {TASK}: macro over {meta['n_classes_71']} classes "
          f"with >= {meta['min_support']} positives | {meta['n_boot']} paired resamples "
          f"({meta['n_draws']} drawn; resamples missing a class were redrawn) | reference = {ref}")
    for tag in df.label_set.unique():
        t = df[df.label_set == tag]
        n_cls = "" if tag == MAIN else f"   ({meta.get('sizes', {}).get(tag, 0)} of the {meta['n_classes_71']} outputs)"
        print(f"\n--- {tag} ---" + n_cls)
        for _, r in t.iterrows():
            line = f"  {r.model:28s} {r.auroc_pm:>10s}  [{f(r.ci_low)}, {f(r.ci_high)}]"
            if r.model != ref:
                line += (f"   diff {r['diff']:+.3f} [{r.diff_low:+.3f}, {r.diff_high:+.3f}]"
                         + ("  *" if r.significant else ""))
            print(line)
    print("\n0.873(09) = 0.873 +- 0.009 (maximal deviation to the 95% CI bounds) | * = 95% CI of the difference excludes 0")


# =========================================================
# ENTRY POINTS
# =========================================================
def run_ablation(args):
    modes = [m.strip() for m in args.modes.split(",")]
    variants = [v.strip() for v in args.variants.split(",")] if args.variants else list(VARIANTS)
    ref_mode = args.ref_mode or modes[0]
    files = {}
    for mode in modes:
        for v in variants:
            path = out_dir(v, mode, args.seed, args.smoke) / f"{args.split}_probs.npz"
            if not path.exists():
                continue
            z = np.load(path)
            name = v if len(modes) == 1 else f"{v}/{mode}"
            files[name] = (z["records"], z["y"], z["final"])
    ref = args.ref if len(modes) == 1 else f"{args.ref}/{ref_mode}"
    assert files, "no *_probs.npz found -- run eval_ablation.py first"
    assert ref in files, f"reference {ref} has no {args.split}_probs.npz"
    y, probs, common, dropped = align(files)
    if dropped:
        print("records not shared by all models were dropped:", dropped)
    df, meta = paired_bootstrap(y, probs, ref, args.n_boot, args.min_support, args.seed_boot,
                                extra=target_sets() if args.targets else None)
    report(df, meta, ref, f"ABLATION  modes={modes}  seed={args.seed}  split={args.split}")
    base = ABLATION_ROOT / ("_smoke" if args.smoke else "")
    out = base / f"bootstrap_{args.split}_{'-'.join(modes)}_seed{args.seed}{'_' + args.tag if args.tag else ''}.csv"
    df.assign(n_records=meta["n_records"], n_classes_71=meta["n_classes_71"]).to_csv(out, index=False)
    print("saved", out)


def run_faithfulness(args):
    odir = out_dir(args.variant, args.mode, args.seed, args.smoke)
    path = odir / f"faithfulness_{args.split}_probs.npz"
    assert path.exists(), f"{path} not found -- run faithfulness_ablation.py first"
    z = np.load(path)
    names = [k[len("p__"):] for k in z.files if k.startswith("p__")]
    probs = {n: z[f"p__{n}"] for n in names}
    df, meta = paired_bootstrap(z["y"], probs, "none", args.n_boot, args.min_support, args.seed_boot,
                                extra=target_sets() if args.targets else None)
    report(df, meta, "none", f"FAITHFULNESS  {args.variant} | {args.mode} | seed {args.seed} | {args.split}")
    out = odir / f"faithfulness_{args.split}_bootstrap.csv"
    df.assign(n_records=meta["n_records"], n_classes_71=meta["n_classes_71"]).to_csv(out, index=False)
    print("saved", out)


def run_files(args):
    """A against one or more models (--b path, or name=path,name=path,...), all on the same resamples."""
    za = np.load(args.a)
    files, title = {args.name_a: (za["records"], za["y"], za[args.key_a])}, [f"{args.name_a} = {args.a}"]
    for i, spec in enumerate(s for s in args.b.split(",") if s):
        name, _, path = spec.rpartition("=")
        name = name or ("B" if i == 0 else f"B{i + 1}")
        zb = np.load(path)
        files[name] = (zb["records"], zb["y"], zb[args.key_b])
        title.append(f"{name} = {path}")
    y, probs, common, dropped = align(files)
    if dropped:
        print("records not shared by all files were dropped:", dropped)
    df, meta = paired_bootstrap(y, probs, args.name_a, args.n_boot, args.min_support, args.seed_boot,
                                extra=target_sets() if args.targets else None)
    report(df, meta, args.name_a, "\n".join(title) + f"\n(diff = model - {args.name_a})")
    if args.out:
        df.assign(n_records=meta["n_records"], n_classes_71=meta["n_classes_71"]).to_csv(args.out, index=False)
        print("saved", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--n_boot", type=int, default=N_BOOT)
        p.add_argument("--min_support", type=int, default=MIN_SUPPORT)
        p.add_argument("--seed_boot", type=int, default=SEED)
        p.add_argument("--split", default="test", choices=["test", "val"])
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--targets", action="store_true",
                       help="task all: also the target statements of each family, all 33 targets and the non-targets")
        p.add_argument("--task", default="all", choices=TASKS + ["71"],
                       help="PTB-XL label set (read by ablation_common at import): all (71) | diag | form | rhythm | subdiag")

    a = sub.add_parser("ablation"); common(a)
    a.add_argument("--modes", default="full"); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--variants", default="", help="comma list; default = every variant with a probs file")
    a.add_argument("--ref", default="all_full"); a.add_argument("--ref_mode", default="")
    a.add_argument("--tag", default="")

    f = sub.add_parser("faithfulness"); common(f)
    f.add_argument("--variant", default="all_full"); f.add_argument("--mode", default="full")
    f.add_argument("--seed", type=int, default=42)

    g = sub.add_parser("files"); common(g)
    g.add_argument("--a", required=True); g.add_argument("--name_a", default="A")
    g.add_argument("--b", default="", help="one file, or several as name=path,name=path (diff = model - A)")
    g.add_argument("--key_a", default="final"); g.add_argument("--key_b", default="final")
    g.add_argument("--out", default="")
    args = ap.parse_args()
    
    {"ablation": run_ablation, "faithfulness": run_faithfulness, "files": run_files}[args.cmd](args)