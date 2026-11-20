"""
compare_protoecgnet.py -- per-statement test AUROC of our 71-statement models vs ProtoECGNet
(the per-label AUROCs with 95% CIs from their appendix, pasted below).

    python compare_protoecgnet.py                                        # 3 models, full, seeds 42,43,44 (whatever exists)
    python compare_protoecgnet.py --variants all4_avg_linhead --seeds 42 --experts
    python compare_protoecgnet.py --variants all4_avg_linhead,all4_full --min_n 20

Reads <variant>/<mode>/seed<s>/test_probs.npz (eval_ablation.py). Per model and statement:
  AUROC       mean over the available seeds (each seed scored on the whole test set)
  [lo, hi]    95% bootstrap CI of that seed-mean (1,000 resamples of the test records, shared by all models)
  delta       ours - ProtoECGNet
  * / q       z-test of the difference, SE(ours) from our bootstrap, SE(ProtoECGNet) = CI width / 3.92,
              Benjamini-Hochberg over the statements that have a ProtoECGNet CI (q < 0.05 -> *).
              Treating the two estimates as independent is CONSERVATIVE: both are on PTB-XL fold 10, and
              errors on the same records are positively correlated, so the true SE of the difference is smaller.
Statements without a ProtoECGNet CI (N/A, n <= 10) get a delta but no test.
The first variant is the main model (full per-statement table); the others are shown as deltas.
Writes <ABLATION_ROOT>/compare_protoecgnet_<split>.csv (long format, one row per model x statement).
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from ablation_common import ABLATION_ROOT, SUBCLASSES, out_dir

# ProtoECGNet, per-label test AUROC (95% CI); "-" = N/A in their table. Group as listed in their appendix;
# NDT / NST / DIG / LNGQT are diagnostic AND form statements in PTB-XL ("diag+form").
PROTOECGNET = """
diag+form NDT 182 0.918 0.900 0.935 | diag+form NST_ 77 0.851 0.813 0.887 | diag+form DIG 18 0.936 0.902 0.966
diag+form LNGQT 11 0.834 0.632 0.981 | diag NORM 963 0.930 0.919 0.940 | diag IMI 267 0.890 0.872 0.907
diag ASMI 234 0.952 0.939 0.963 | diag LVH 214 0.932 0.915 0.948 | diag LAFB 162 0.967 0.957 0.976
diag ISC_ 128 0.956 0.940 0.969 | diag IRBBB 112 0.924 0.903 0.943 | diag 1AVB 79 0.949 0.933 0.963
diag IVCD 79 0.656 0.591 0.718 | diag ISCAL 66 0.937 0.920 0.952 | diag CRBBB 54 0.997 0.996 0.999
diag CLBBB 54 0.996 0.992 0.999 | diag ILMI 48 0.930 0.880 0.969 | diag LAO/LAE 42 0.756 0.680 0.825
diag AMI 35 0.865 0.810 0.915 | diag ALMI 27 0.957 0.924 0.981 | diag ISCIN 22 0.928 0.886 0.963
diag INJAS 22 0.989 0.981 0.995 | diag LMI 20 0.867 0.804 0.923 | diag ISCIL 18 0.950 0.921 0.975
diag LPFB 18 0.935 0.865 0.984 | diag ISCAS 17 0.972 0.954 0.985 | diag INJAL 14 0.974 0.942 0.995
diag ISCLA 13 0.893 0.832 0.949 | diag RVH 12 0.974 0.957 0.988 | diag ANEUR 10 0.952 - -
diag RAO/RAE 10 0.951 - - | diag EL 9 0.836 0.668 0.951 | diag WPW 8 0.881 - - | diag ILBBB 8 0.895 - -
diag IPLMI 5 0.772 - - | diag ISCAN 4 0.931 - - | diag IPMI 3 0.826 - - | diag SEHYP 2 0.989 - -
diag INJIN 2 0.996 - - | diag INJLA 2 0.800 - - | diag PMI 2 0.995 - - | diag 3AVB 2 0.984 - -
diag INJIL 2 0.881 - - | diag 2AVB 1 0.980 - -
form ABQRS 322 0.781 0.753 0.808 | form PVC 114 0.980 0.971 0.987 | form STD_ 101 0.853 0.818 0.884
form VCLVH 87 0.893 0.864 0.917 | form QWAVE 55 0.831 0.781 0.878 | form LOWT 44 0.904 0.877 0.929
form NT_ 42 0.917 0.886 0.945 | form PAC 40 0.862 0.803 0.914 | form LPR 34 0.959 0.943 0.973
form INVT 29 0.952 0.929 0.970 | form LVOLT 18 0.916 0.871 0.957 | form HVOLT 6 0.965 - -
form TAB_ 3 0.864 - - | form STE_ 3 0.669 - - | form PRC(S) 1 0.867 - -
rhythm SR 1674 0.892 0.875 0.908 | rhythm AFIB 152 0.982 0.967 0.993 | rhythm STACH 82 0.981 0.968 0.990
rhythm SARRH 77 0.895 0.862 0.922 | rhythm SBRAD 64 0.938 0.901 0.966 | rhythm PACE 28 0.977 0.942 0.997
rhythm SVARR 14 0.829 0.754 0.900 | rhythm BIGU 8 0.979 - - | rhythm AFLT 7 0.968 - -
rhythm SVTAC 3 0.995 - - | rhythm PSVT 2 0.999 - - | rhythm TRIGU 2 0.903 - -
"""
GROUPS = {"diagnostic": ("diag", "diag+form"), "form": ("form", "diag+form"), "rhythm": ("rhythm",)}


def protoecgnet_table():
    rows = []
    for item in PROTOECGNET.replace("\n", " | ").split("|"):
        if item.strip():
            g, s, n, a, lo, hi = item.split()
            f = lambda v: np.nan if v == "-" else float(v)
            rows.append(dict(label=s, group=g, n_pe=int(n), pe=float(a), pe_lo=f(lo), pe_hi=f(hi)))
    T = pd.DataFrame(rows).set_index("label")
    assert len(T) == 71 and set(T.index) == set(SUBCLASSES), sorted(set(T.index) ^ set(SUBCLASSES))
    return T


def auc_columns(y, p):
    """Per-column AUROC (Mann-Whitney ranks, ties averaged = sklearn); NaN where a column has one class only."""
    y = np.asarray(y, dtype=float)
    n_pos = y.sum(0)
    n_neg = len(y) - n_pos
    r = rankdata(p, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = ((r * y).sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    auc[(n_pos == 0) | (n_neg == 0)] = np.nan
    return auc


def bh(p):
    """Benjamini-Hochberg q-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    if len(ok):
        o = ok[np.argsort(p[ok])]
        r = p[o] * len(o) / np.arange(1, len(o) + 1)
        q[o] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1])
    return q


def load(args):
    """{model name: [probs per seed]} on the common test records, y, notes."""
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    files, notes = {}, []
    for v in variants:
        got = []
        for s in seeds:
            f = out_dir(v, args.mode, s) / f"{args.split}_probs.npz"
            if f.exists():
                got.append((s, np.load(f, allow_pickle=True)))
        if not got:
            notes.append(f"{v}: no {args.split}_probs.npz for seeds {seeds} -> skipped")
            continue
        notes.append(f"{v}: seeds {[s for s, _ in got]}")
        files[v] = [z for _, z in got]
        if args.experts and v == variants[0]:
            for k in [k for k in got[0][1].files if k.startswith("expert_")]:
                files[f"{v}:{k[len('expert_'):]}"] = [(z, k) for _, z in got]
    common = None
    for zs in files.values():
        for z in zs:
            z = z[0] if isinstance(z, tuple) else z
            common = set(z["records"].tolist()) if common is None else common & set(z["records"].tolist())
    common = np.array(sorted(common))
    probs, y = {}, None
    for name, zs in files.items():
        probs[name] = []
        for z in zs:
            z, key = z if isinstance(z, tuple) else (z, "final")
            pos = {r: i for i, r in enumerate(z["records"].tolist())}
            sel = np.array([pos[r] for r in common])
            if y is None:
                y = np.asarray(z["y"])[sel] > 0
            else:
                assert np.array_equal(y, np.asarray(z["y"])[sel] > 0), f"{name}: labels differ on the common records"
            probs[name].append(np.asarray(z[key], dtype=float)[sel])
    return probs, y.astype(int), notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all4_avg_linhead,all4_full,all4_norouter", help="first = main model")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--seeds", default="42,43,44", help="mean over the seeds that have a probs file")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--experts", action="store_true", help="also score each family expert of the main model alone")
    ap.add_argument("--min_n", type=int, default=20, help="'reliable' statements for the counts: >= min_n positives")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed_boot", type=int, default=0)
    args = ap.parse_args()

    PE = protoecgnet_table()
    probs, y, notes = load(args)
    assert probs, "nothing to compare -- run eval_ablation.py first"
    names, main_m = list(probs), list(probs)[0]
    cls = list(SUBCLASSES)
    n_ours = y.sum(0)

    point = np.array([np.mean([auc_columns(y, p) for p in probs[m]], 0) for m in names])     # (models, 71)
    rng = np.random.default_rng(args.seed_boot)
    boot = np.empty((args.n_boot, len(names), len(cls)))
    for b in range(args.n_boot):
        idx = rng.integers(0, len(y), len(y))
        for i, m in enumerate(names):
            boot[b, i] = np.mean([auc_columns(y[idx], p[idx]) for p in probs[m]], 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)
        se = np.nanstd(boot, axis=0, ddof=1)

    pe = PE.loc[cls]
    se_pe = ((pe.pe_hi - pe.pe_lo) / (2 * 1.96)).values
    rows = []
    for i, m in enumerate(names):
        d = point[i] - pe.pe.values
        z = d / np.sqrt(se[i] ** 2 + se_pe ** 2)
        pv = 2 * norm.sf(np.abs(z))
        q = bh(pv)
        for j, c in enumerate(cls):
            rows.append(dict(model=m, label=c, group=pe.group.iloc[j], n_ours=int(n_ours[j]), n_pe=int(pe.n_pe.iloc[j]),
                             pe=pe.pe.iloc[j], pe_lo=pe.pe_lo.iloc[j], pe_hi=pe.pe_hi.iloc[j], auroc=point[i, j],
                             lo=lo[i, j], hi=hi[i, j], delta=d[j], z=z[j], p=pv[j], q=q[j]))
    D = pd.DataFrame(rows)
    D["sig"] = D.q < 0.05

    print(f"{args.split} split | {len(y)} records | mode {args.mode} | {args.n_boot} bootstrap resamples")
    for n in notes:
        print("  " + n)
    bad = D[(D.model == main_m) & (D.n_ours != D.n_pe)]
    if len(bad):
        print(f"  WARNING positives differ from ProtoECGNet's test counts for {len(bad)} statements "
              f"(different test records?): " + ", ".join(f"{r.label} {r.n_ours}/{r.n_pe}" for r in bad.itertuples()))
    else:
        print("  test positives identical to ProtoECGNet's for all 71 statements (same fold-10 test set)")

    # ---- per statement, main model + deltas of the others
    others = names[1:]
    order = {"diag+form": 0, "diag": 1, "form": 2, "rhythm": 3}
    M = D[D.model == main_m].assign(o=lambda t: t.group.map(order)).sort_values(["o", "n_pe"], ascending=[True, False])
    W = {m: D[D.model == m].set_index("label") for m in others}
    short = lambda m: m.replace("all4_", "").replace("_linhead", "_lin")[:12]
    hdr = (f"\n{'statement':9s} {'group':9s} {'n':>4s}  {'ProtoECGNet':>21s}  {short(main_m) + ' [95% CI]':>21s}  {'delta':>7s}"
           + "".join(f"  {('d ' + short(m)):>14s}" for m in others))
    print(hdr + "\n" + "-" * (len(hdr) - 1))
    fmt_ci = lambda a, l, h: f"{a:.3f}" + (f" [{l:.3f},{h:.3f}]" if not np.isnan(l) else "                ")
    for r in M.itertuples():
        line = (f"{r.label:9s} {r.group:9s} {r.n_ours:4d}  {fmt_ci(r.pe, r.pe_lo, r.pe_hi):>21s}  "
                f"{fmt_ci(r.auroc, r.lo, r.hi):>21s}  {r.delta:+.3f}{'*' if r.sig else ' '}")
        for m in others:
            o = W[m].loc[r.label]
            line += f"  {o.delta:+13.3f}{'*' if o.sig else ' '}"
        print(line)
    print("* = BH q < 0.05 (conservative unpaired z-test, see header); no star without a ProtoECGNet CI")

    # ---- summary per model
    wavg = lambda a, n: float(np.nansum(a * n) / n[~np.isnan(a)].sum())
    print(f"\n{'model':28s} {'macro':>6s} {'wtd':>6s} {'diag':>6s} {'form':>6s} {'rhythm':>6s}   "
          f"{'better/worse (all 71)':>21s}   {'n>=' + str(args.min_n) + ': better/worse':>19s}   {'better*/worse*':>14s}")
    pe_row = dict(macro=pe.pe.mean(), wtd=wavg(pe.pe.values, pe.n_pe.values.astype(float)),
                  **{g: pe.pe[pe.group.isin(k)].mean() for g, k in GROUPS.items()})
    print(f"{'ProtoECGNet':28s} {pe_row['macro']:6.3f} {pe_row['wtd']:6.3f} {pe_row['diagnostic']:6.3f} "
          f"{pe_row['form']:6.3f} {pe_row['rhythm']:6.3f}")
    for m in names:
        t = D[D.model == m]
        a = t.auroc.values
        g = {k: np.nanmean(a[t.group.isin(v).values]) for k, v in GROUPS.items()}
        rel = t[t.n_ours >= args.min_n]
        print(f"{m:28s} {np.nanmean(a):6.3f} {wavg(a, t.n_ours.values.astype(float)):6.3f} {g['diagnostic']:6.3f} "
              f"{g['form']:6.3f} {g['rhythm']:6.3f}   {(t.delta > 0).sum():>10d} / {(t.delta < 0).sum():<10d}   "
              f"{(rel.delta > 0).sum():>8d} / {(rel.delta < 0).sum():<8d}   "
              f"{(t.sig & (t.delta > 0)).sum():>6d} / {(t.sig & (t.delta < 0)).sum():<6d}")
    print("macro = unweighted mean of the 71 per-statement AUROCs; wtd = weighted by positives "
          "(ProtoECGNet's weighting, here from their per-label table); diagnostic/form overlap in 4 statements")

    # ---- where the main model is ahead
    up = M[M.delta > 0].sort_values("delta", ascending=False)
    print(f"\n{main_m} ahead of ProtoECGNet on {len(up)} statements "
          f"({(up.n_ours >= args.min_n).sum()} with >= {args.min_n} positives, {int(up.sig.sum())} significant):")
    print("  " + ", ".join(f"{r.label} {r.delta:+.3f}{'*' if r.sig else ''} (n={r.n_ours})" for r in up.itertuples()))

    out = ABLATION_ROOT / f"compare_protoecgnet_{args.split}.csv"
    D.to_csv(out, index=False)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()