# ============================================================
# PER-CODE NEIGHBOUR PURITY OVER ALL 71 PTB-XL SCP STATEMENTS
# QRS, ST, PR/AV and AXV in one run, multi-label, no group priority
#
# Reads the neighbours that the purity scripts saved, so no model
# and no GPU are needed:
#   purity_qrs.py   -> qrs_neighbors_{mode}.npz
#   purity_st.py    -> st_neighbors_{mode}.npz
#   purity_pr_av.py -> pr_av_neighbors_{mode}.npz
#   purity_axv.py   -> axv_neighbors_{mode}.npz (one query per test record)
# (fold-10 queries, record-deduplicated neighbours from train folds 1-8)
# Modes: full, noweak (signal only, weak-label free; for QRS and AXV these
# are the no_mask files, see FILE_MODE) and mask_only.
#
# For every branch, mode and SCP code c:
#   purity@k   = share of the k neighbours whose record carries c,
#                over all query items whose record carries c
#   chance     = share of store items whose record carries c
#                (= expected purity if the neighbours were random store items)
#   enrichment = purity / chance
# A record can carry several codes; every code is scored on its own, so
# no priority order is needed. A code counts if it appears in scp_codes
# (any likelihood), as in the downstream labels.
#
# Mean enrichment over all / target / other codes, for each inclusion level in
# SUMMARY_MIN_RECORDS (codes with >= 1, >= 10, >= 20 query records), with 95%
# bootstrap CIs of the means and of the differences full - noweak and
# full - mask_only (paired: the same resamples of the test records for every
# family, mode and level; * = CI of the difference excludes 0).
#
# Output: per_code_purity_all.csv   (all branches, modes, codes)
#         enrichment_summary.csv    (means, CIs, differences, significance; read by the figure script)
#         printed tables per branch, the mean enrichment tables, the bootstrap table, and two heatmaps
#         of enrichment@5 (codes x branches) for FIGURE_MODE: codes with >= MIN_RECORDS query records,
#         and all codes (suffix _all).
# ============================================================

import os
import ast
import warnings
import numpy as np
import pandas as pd

# ============================================================
# CONFIG
# ============================================================

# project root: $PROTO_ROOT, or the repository root (parent folder of evaluation/)
PROJECT_ROOT = os.environ.get("PROTO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def root_path(relative):
    return os.path.join(PROJECT_ROOT, relative)


MODES = ["full", "noweak", "mask_only"]
FILE_MODE = {("QRS", "noweak"): "no_mask",   # QRS and AXV signal-only files are named no_mask;
             ("AXV", "noweak"): "no_mask"}   # ST and PR/AV have their own noweak files
FIGURE_MODE = "full"
K_VALUES = [5, 10]
FIGURE_K = 5
MIN_RECORDS = 10                  # per-code tables and heatmap: codes with fewer query records are listed, not drawn
SUMMARY_MIN_RECORDS = [1, 10, 20] # inclusion levels of the mean enrichment (1 = every code present in the queries)
N_BOOT, BOOT_SEED = 1000, 0       # paired bootstrap over the test records
CHUNK = 20000                     # queries per block when counting neighbour hits (memory)

PTBXL_DB = root_path("ptbxl/ptbxl_database.csv")
SCP_FILE = root_path("ptbxl/scp_statements.csv")
OUT_DIR = root_path("purity_per_code")

TRAIN_FOLDS = set(range(1, 9))
ST_KNOWN_LABELS = {"up", "down", "none"}      # the ST store holds known-label episodes only

BRANCHES = {                                 # paper order: QRS, ST, PR/AV, AXV
    "QRS": {
        "query_meta": root_path("snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv"),
        "store_meta": lambda m: root_path(
            f"snorkel_ptbxl_QRS_annotator/outputs/vector_store/{m}/qrs_metadata.csv"),
        "neighbours": lambda m: root_path(
            f"snorkel_ptbxl_QRS_annotator/outputs/purity/qrs_neighbors_{m}.npz"),
        "nn_key": "neighbors",               # rows of the store metadata
    },
    "ST": {
        "query_meta": root_path("snorkel_ptbxl_annotator/outputs/st_episode_metadata.csv"),
        "store_meta": None,                  # store = train-fold rows of the query metadata
        "neighbours": lambda m: root_path(
            f"snorkel_ptbxl_annotator/outputs/purity/st_neighbors_{m}.npz"),
        "nn_key": "neighbors_meta_idx",      # rows of the episode metadata
    },
    "PR/AV": {
        "query_meta": root_path("snorkel_ptbxl_PR_AV_annotator/outputs/pr_rhythm_metadata.csv"),
        "store_meta": lambda m: root_path(
            f"snorkel_ptbxl_PR_AV_annotator/outputs/vector_store/{m}/pr_av_metadata.csv"),
        "neighbours": lambda m: root_path(
            f"snorkel_ptbxl_PR_AV_annotator/outputs/purity/pr_av_neighbors_{m}.npz"),
        "nn_key": "neighbors",               # rows of the store metadata
    },
    "AXV": {
        "query_meta": root_path("snorkel_ptbxl_AXV_annotator/outputs/axv_beat_metadata.csv"),
        "store_meta": lambda m: root_path(
            f"snorkel_ptbxl_AXV_annotator/outputs/vector_store/{m}/axv_metadata.csv"),
        "neighbours": lambda m: root_path(
            f"snorkel_ptbxl_AXV_annotator/outputs/purity/axv_neighbors_{m}.npz"),
        "nn_key": "neighbors",               # rows of the store metadata
    },
}

TARGETS = {   # a-priori target statements per family (tab:target_statements)
    "QRS":   ["CRBBB", "IRBBB", "CLBBB", "ILBBB", "IVCD"],
    "ST":    ["ISC_", "ISCAL", "ISCAS", "ISCIN", "ISCIL", "ISCLA", "ISCAN", "INJAS", "INJAL", "INJIL",
              "INJIN", "INJLA", "STD_", "STE_", "NST_", "DIG"],
    "PR/AV": ["1AVB", "2AVB", "3AVB", "LPR", "WPW"],
    "AXV":   ["LAFB", "LPFB", "RVH", "LVH", "VCLVH", "HVOLT", "LVOLT"],
}

CATEGORY_ORDER = ["NORM", "MI", "STTC", "CD", "HYP", "Form", "Rhythm", "Other"]

# ============================================================
# SCP CODES AND RECORD x CODE MATRIX
# ============================================================

os.makedirs(OUT_DIR, exist_ok=True)

scp = pd.read_csv(SCP_FILE, index_col=0)
CODES = list(scp.index)


def category(code):
    row = scp.loc[code]
    if row.get("diagnostic") == 1 and isinstance(row.get("diagnostic_class"), str):
        return row["diagnostic_class"]
    if row.get("rhythm") == 1:
        return "Rhythm"
    if row.get("form") == 1:
        return "Form"
    return "Other"


CATEGORY = {c: category(c) for c in CODES}
CODE_COL = {c: j for j, c in enumerate(CODES)}
print(f"SCP statements: {len(CODES)}  "
      f"({', '.join(f'{g} {sum(v == g for v in CATEGORY.values())}' for g in CATEGORY_ORDER if g in CATEGORY.values())})")

db = pd.read_csv(PTBXL_DB)
db_records = db["filename_lr"].map(os.path.basename).to_numpy()
REC_ID = {r: i for i, r in enumerate(db_records)}
NO_RECORD = len(db)                                   # extra all-zero row for unknown records

R = np.zeros((len(db) + 1, len(CODES)), dtype=bool)   # record x code
for i, s in enumerate(db["scp_codes"]):
    for c in ast.literal_eval(s):
        j = CODE_COL.get(c)
        if j is not None:
            R[i, j] = True
print(f"PTB-XL records: {len(db):,} | codes per record: {R[:-1].sum(1).mean():.2f}")


def record_ids(records):
    ids = pd.Series(records).map(REC_ID)
    n_missing = int(ids.isna().sum())
    if n_missing:
        print(f"  [warn] {n_missing:,} rows with a record not in the PTB-XL database (counted as no codes)")
    return ids.fillna(NO_RECORD).astype(np.int64).to_numpy()

# ============================================================
# NEIGHBOURS -> RECORD IDS
# ============================================================

_meta_cache = {}


def query_meta(branch):
    """Record ids (and, for ST, the store rows) of the branch's full metadata."""
    if branch not in _meta_cache:
        cfg = BRANCHES[branch]
        cols = {"record", "strat_fold", "label"} if cfg["store_meta"] is None else {"record"}
        meta = pd.read_csv(cfg["query_meta"], usecols=lambda c: c in cols)
        entry = {"rid": record_ids(meta["record"])}
        if cfg["store_meta"] is None:
            entry["store_rows"] = np.flatnonzero(meta["strat_fold"].isin(TRAIN_FOLDS).to_numpy()
                                                 & meta["label"].isin(ST_KNOWN_LABELS).to_numpy())
        _meta_cache[branch] = entry
    return _meta_cache[branch]


def load_neighbours(branch, mode):
    """(query record ids [n_q], neighbour record ids [n_q, k], store record ids [n_store])."""
    cfg = BRANCHES[branch]
    fm = FILE_MODE.get((branch, mode), mode)
    path = cfg["neighbours"](fm)
    if not os.path.exists(path):
        print(f"[skip] {branch} {mode}: {path} not found")
        return None

    d = np.load(path)
    q_idx = d["query_idx"].astype(np.int64)
    nn = d[cfg["nn_key"]].astype(np.int64)
    assert nn.ndim == 2 and nn.shape[1] >= max(K_VALUES), f"{path}: need >= {max(K_VALUES)} neighbours per query"
    assert len(q_idx) == len(nn), f"{path}: query_idx and neighbours differ in length"

    meta = query_meta(branch)
    assert q_idx.max() < len(meta["rid"]), f"{path}: query_idx outside the metadata"
    q_rid = meta["rid"][q_idx]

    if cfg["store_meta"] is None:                     # ST: neighbours are metadata rows
        s_rid = meta["rid"][meta["store_rows"]]
        assert nn.max() < len(meta["rid"]), f"{path}: neighbours outside the metadata"
        nn_rid = meta["rid"][nn]
    else:                                             # PR/AV, QRS: neighbours are store rows
        store = pd.read_csv(cfg["store_meta"](fm), usecols=["record"])
        s_rid = record_ids(store["record"])
        assert nn.max() < len(s_rid), f"{path}: neighbours outside the store metadata"
        nn_rid = s_rid[nn]

    overlap = set(np.unique(q_rid)) & set(np.unique(s_rid)) - {NO_RECORD}
    assert not overlap, f"{branch} {mode}: {len(overlap)} query records are also in the store"
    return q_rid, nn_rid, s_rid

# ============================================================
# METRICS
# ============================================================

def per_code(q_rid, nn_rid, s_rid):
    rows = []
    for j, code in enumerate(CODES):
        q_has = R[q_rid, j]
        s_has = R[s_rid, j]
        chance = float(s_has.mean())
        r = {"code": code, "category": CATEGORY[code],
             "N_records": int(np.unique(q_rid[q_has]).size), "N_queries": int(q_has.sum()),
             "store_records": int(np.unique(s_rid[s_has]).size), "store_items": int(s_has.sum()),
             "store_total": int(len(s_rid)), "chance": chance}
        for k in K_VALUES:
            p = float(R[nn_rid[q_has, :k], j].mean()) if q_has.any() else np.nan
            r[f"purity@{k}"] = p
            r[f"enrichment@{k}"] = p / chance if chance > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def record_hits(q_rid, nn_rid):
    """Per test record and code: neighbour hits H and neighbour slots N over the record's queries that carry
    the code, so that purity@k of code c = H[:, c].sum() / N[:, c].sum(). The bootstrap reweights the records."""
    urec, inv = np.unique(q_rid, return_inverse=True)
    Q = R[q_rid].astype(np.int32)                              # (n_q, codes): the query carries the code
    n_q = np.zeros((len(urec), len(CODES)))
    np.add.at(n_q, inv, Q)                                     # queries per record and code
    out = {"records": urec}
    for k in K_VALUES:
        H = np.zeros((len(urec), len(CODES)))
        for a in range(0, len(q_rid), CHUNK):
            hits = R[nn_rid[a:a + CHUNK, :k]].sum(axis=1)      # (block, codes): neighbours carrying the code
            np.add.at(H, inv[a:a + CHUNK], hits * Q[a:a + CHUNK])
        out[k] = (H, n_q * k)
    return out


results, HITS = [], {}
for branch in BRANCHES:
    for mode in MODES:
        loaded = load_neighbours(branch, mode)
        if loaded is None:
            continue
        q_rid, nn_rid, s_rid = loaded
        print(f"{branch:6s} {mode:9s} queries {len(q_rid):>8,} | query records {np.unique(q_rid).size:>5,} | "
              f"store items {len(s_rid):>8,} | store records {np.unique(s_rid).size:>6,}")
        results.append(per_code(q_rid, nn_rid, s_rid).assign(branch=branch, mode=mode))
        HITS[(branch, mode)] = record_hits(q_rid, nn_rid)

assert results, "no neighbour files found"
res = pd.DataFrame(pd.concat(results, ignore_index=True))
res = res[["branch", "mode", "code", "category", "N_records", "N_queries",
           *[f"purity@{k}" for k in K_VALUES], "chance", *[f"enrichment@{k}" for k in K_VALUES],
           "store_records", "store_items", "store_total"]]
csv_path = os.path.join(OUT_DIR, "per_code_purity_all.csv")
res.to_csv(csv_path, index=False)

# the record-level counts must reproduce the per-code purity exactly
for (branch, mode), h in HITS.items():
    sub = res[(res["branch"] == branch) & (res["mode"] == mode)].set_index("code").reindex(CODES)
    for k in K_VALUES:
        H, N = h[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            p = H.sum(0) / N.sum(0)
        dev = np.nanmax(np.abs(p - sub[f"purity@{k}"].to_numpy(dtype=float)))
        assert dev < 1e-9, f"{branch} {mode} k={k}: record counts differ from the per-code purity by {dev}"

# ============================================================
# PRINT: per branch, codes with >= MIN_RECORDS query records
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)
fmt = lambda x: f"{x:.3f}"

for k in K_VALUES:
    for branch in BRANCHES:
        sub = res[res["branch"] == branch]
        if sub.empty:
            continue
        modes = [m for m in MODES if m in set(sub["mode"])]
        ref = sub[sub["mode"] == (FIGURE_MODE if FIGURE_MODE in modes else modes[0])].set_index("code")
        keep = ref.index[ref["N_records"] >= MIN_RECORDS]

        t = sub.pivot(index="code", columns="mode", values=[f"purity@{k}", f"enrichment@{k}", "chance"])
        t = t.rename(columns={f"purity@{k}": "purity", f"enrichment@{k}": "enr"}, level=0)
        t = t.reindex(columns=pd.MultiIndex.from_product([["purity", "chance", "enr"], modes]))
        t.insert(0, ("N_rec", ""), ref["N_records"])
        t.insert(0, ("category", ""), ref["category"])
        t = t.loc[keep].sort_values(("enr", modes[0]), ascending=False)

        n_small = int((ref["N_records"].between(1, MIN_RECORDS - 1)).sum())
        n_none = int((ref["N_records"] == 0).sum())
        print("\n" + "=" * 70 + f"\n{branch}  per-code purity @{k}  "
              f"({len(keep)} codes with >= {MIN_RECORDS} query records; "
              f"{n_small} with fewer, {n_none} absent from the queries)\n" + "=" * 70)
        print(t.to_string(float_format=fmt))

print("\nSaved:", csv_path)

# ============================================================
# PRINT: mean enrichment over all / target / other codes, per inclusion level
# ============================================================

def keep_sets(branch, min_records):
    """Codes with >= min_records query records (chosen on FIGURE_MODE): all, the family's targets, the others."""
    ref = res[(res["branch"] == branch) & (res["mode"] == FIGURE_MODE)].set_index("code").reindex(CODES)
    keep = (ref["N_records"] >= min_records).to_numpy()
    tgt = np.isin(CODES, TARGETS[branch])
    return {"All": keep, "Target": keep & tgt, "Other": keep & ~tgt}


def mean_enrichment(min_records):
    """Mean enrichment over the codes with >= min_records query records (chosen on FIGURE_MODE),
    for all codes, the family's target codes and the other codes. n_codes = codes with a defined
    enrichment (a code absent from a mode's store has chance 0 and no enrichment)."""
    summ = []
    for branch in BRANCHES:
        for mode in MODES:
            sub = res[(res["branch"] == branch) & (res["mode"] == mode)].set_index("code").reindex(CODES)
            if sub["N_records"].isna().all():
                continue
            for name, m in keep_sets(branch, min_records).items():
                for k in K_VALUES:
                    e = sub[f"enrichment@{k}"].to_numpy(dtype=float)[m]
                    summ.append({"branch": branch, "k": k, "set": name, "mode": mode,
                                 "n_codes": int(np.isfinite(e).sum()),
                                 "enrichment": float(np.nanmean(e)) if np.isfinite(e).any() else np.nan})
    return pd.DataFrame(summ)


cols = pd.MultiIndex.from_product([list(BRANCHES), MODES])
SUMM = {}
for min_rec in SUMMARY_MIN_RECORDS:
    label = ("all codes present in the queries (>= 1 query record)" if min_rec == 1
             else f"codes with >= {min_rec} query records")
    SUMM[min_rec] = summ = mean_enrichment(min_rec)
    print("\n" + "=" * 70 + f"\nMEAN ENRICHMENT over {label}\n" + "=" * 70)
    print(summ.pivot_table(index=["k", "set"], columns=["branch", "mode"], values="enrichment")
          .reindex(columns=cols).to_string(float_format=lambda x: f"{x:.2f}"))
    print("\ncodes per set:")
    print(summ[summ.k == K_VALUES[0]].pivot_table(index="set", columns=["branch", "mode"], values="n_codes")
          .reindex(columns=cols).fillna(0).astype(int).to_string())

# ============================================================
# BOOTSTRAP: 95% CIs of the mean enrichment and of the differences full - noweak and full - mask_only,
# per inclusion level. Resampling unit = test record (all queries of a record together), N_BOOT resamples,
# the SAME resamples for every family, mode and level (paired). Fixed per code: the store (chance) and the
# set of codes. A code without any query in a resample drops out of that resample's mean.
# ============================================================

U = np.unique(np.concatenate([h["records"] for h in HITS.values()]))      # all test records of any family
rng = np.random.default_rng(BOOT_SEED)
WB = np.vstack([np.ones(len(U)),                                            # row 0: the original sample
                rng.multinomial(len(U), np.full(len(U), 1 / len(U)), size=N_BOOT)]).astype(float)

boot = {}
for (branch, mode), h in HITS.items():
    sub = res[(res["branch"] == branch) & (res["mode"] == mode)].set_index("code").reindex(CODES)
    chance = sub["chance"].to_numpy(dtype=float)
    W = WB[:, np.searchsorted(U, h["records"])]                             # (1 + N_BOOT, records of the family)
    for k in K_VALUES:
        H, N = h[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            enr = (W @ H) / (W @ N) / np.where(chance > 0, chance, np.nan)  # (1 + N_BOOT, codes)
        for min_rec in SUMMARY_MIN_RECORDS:
            for name, m in keep_sets(branch, min_rec).items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    boot[(branch, k, min_rec, name, mode)] = np.nanmean(enr[:, m], axis=1)

for min_rec, summ in SUMM.items():                                          # row 0 = the tables above
    for r in summ.itertuples():
        v = boot[(r.branch, r.k, min_rec, r.set, r.mode)][0]
        assert (np.isnan(v) and np.isnan(r.enrichment)) or abs(v - r.enrichment) < 1e-9, \
            f"bootstrap row 0 differs from the mean enrichment ({r.branch} {r.mode} k={r.k} >={min_rec} {r.set})"


def pct(v):
    return np.nanpercentile(v[1:], [2.5, 97.5]) if np.isfinite(v[1:]).any() else (np.nan, np.nan)


rows = []
for min_rec in SUMMARY_MIN_RECORDS:
    n_codes = SUMM[min_rec].set_index(["branch", "k", "set", "mode"])["n_codes"]
    for branch in BRANCHES:
        for k in K_VALUES:
            for name in ["All", "Target", "Other"]:
                full = boot.get((branch, k, min_rec, name, "full"))
                for mode in MODES:
                    v = boot.get((branch, k, min_rec, name, mode))
                    if v is None:
                        continue
                    lo, hi = pct(v)
                    row = {"branch": branch, "k": k, "min_records": min_rec, "set": name, "mode": mode,
                           "n_codes": int(n_codes.get((branch, k, name, mode), 0)),
                           "enrichment": v[0], "ci_lo": lo, "ci_hi": hi}
                    if mode != "full" and full is not None:
                        d = full - v
                        dlo, dhi = pct(d)
                        row.update(diff_full_minus=d[0], diff_lo=dlo, diff_hi=dhi,
                                   significant=bool(dlo > 0 or dhi < 0))
                    rows.append(row)
summary = pd.DataFrame(rows)
summary_path = os.path.join(OUT_DIR, "enrichment_summary.csv")
summary.to_csv(summary_path, index=False)


def cell(r):
    s = f"{r.enrichment:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
    if r.mode != "full" and isinstance(r.significant, (bool, np.bool_)) and r.significant:
        s += "*"
    return s


for min_rec in SUMMARY_MIN_RECORDS:
    t = summary[(summary.min_records == min_rec) & (summary.k == FIGURE_K)].copy()
    t["cell"] = [cell(r) for r in t.itertuples()]
    print("\n" + "=" * 70 + f"\nBOOTSTRAP 95% CI of the mean enrichment@{FIGURE_K}, codes with >= {min_rec} query records\n"
          f"({N_BOOT} paired resamples of the {len(U):,} test records; * after a condition = the CI of "
          f"full minus that condition excludes 0)\n" + "=" * 70)
    print(t.pivot_table(index=["branch", "set"], columns="mode", values="cell", aggfunc="first")
          .reindex(columns=MODES).reindex(index=[(b, s) for b in BRANCHES for s in ["All", "Target", "Other"]])
          .to_string())
print("\nSaved:", summary_path)

# ============================================================
# FIGURE: enrichment@FIGURE_K, codes x branches, FIGURE_MODE
# ============================================================

def draw_heatmap(df, min_records=MIN_RECORDS):
    """Codes with fewer than min_records query records are hatched. With min_records < MIN_RECORDS
    (all codes), the values of codes below MIN_RECORDS are shown in italics, and the file gets _all."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle, Patch

    SURFACE, INK, INK_2, GRID = "#fcfcfb", "#1f1f1e", "#5c5b57", "#d6d5d0"
    # diverging: blue arm (below chance) - gray midpoint (chance) - red arm (above chance)
    cmap = LinearSegmentedColormap.from_list(
        "enrichment", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f4b6b6", "#e34948", "#9f3332"])
    LIM = 5                                        # colour scale clipped at 1/32x and 32x
    norm = Normalize(-LIM, LIM)

    order = sorted(CODES, key=lambda c: (CATEGORY_ORDER.index(CATEGORY[c]), c))
    branches = [b for b in BRANCHES if b in set(df["branch"])]
    enr = df.pivot(index="code", columns="branch", values=f"enrichment@{FIGURE_K}").reindex(index=order, columns=branches)
    nrec = df.pivot(index="code", columns="branch", values="N_records").reindex(index=order, columns=branches)
    ok = (nrec >= min_records) & enr.notna()
    few = nrec < MIN_RECORDS                       # shown in italics (only reached when min_records < MIN_RECORDS)
    logv = np.log2(np.clip(enr.to_numpy(dtype=float), 2.0 ** -LIM, 2.0 ** LIM))

    n_rows, n_cols = enr.shape
    fig, ax = plt.subplots(figsize=(4.6, 0.165 * n_rows + 1.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.imshow(np.ma.masked_where(~ok.to_numpy(), logv), cmap=cmap, norm=norm, aspect="auto",
              interpolation="nearest")

    for i in range(n_rows):
        for j in range(n_cols):
            if not ok.iat[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=SURFACE, edgecolor=GRID,
                                       hatch="////", linewidth=0))
                continue
            e = enr.iat[i, j]
            txt = f"{e:.0f}" if e >= 9.95 else f"{e:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                    style="italic" if few.iat[i, j] else "normal",
                    color="white" if abs(logv[i, j]) > 3.2 else INK)

    # target statements: frame the cell of the family the statement is a target of
    for i, code in enumerate(order):
        for j, branch in enumerate(branches):
            if code in TARGETS.get(branch, ()):
                ax.add_patch(Rectangle((j - 0.44, i - 0.40), 0.88, 0.80, fill=False,
                                       edgecolor=INK, linewidth=1.0, zorder=3))

    # 2px surface gaps between cells, wider gaps between categories
    ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cats = [CATEGORY[c] for c in order]
    starts = [i for i in range(n_rows) if i == 0 or cats[i] != cats[i - 1]]
    for s in starts[1:]:
        ax.axhline(s - 0.5, color=SURFACE, linewidth=4)
    for a, b in zip(starts, starts[1:] + [n_rows]):
        ax.annotate(cats[a], xy=(0, (a + b - 1) / 2), xycoords=("axes fraction", "data"),
                    xytext=(-46, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=7, color=INK, fontweight="bold")

    ax.set_xticks(range(n_cols), branches, fontsize=8, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows), order, fontsize=6.5, color=INK_2)
    ax.tick_params(which="major", length=0, pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Neighbour enrichment per SCP code  ({FIGURE_MODE}, k = {FIGURE_K})",
                 fontsize=8.5, color=INK, pad=18)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.025, pad=0.02, aspect=30)
    ticks = [-4, -2, 0, 2, 4]
    cb.set_ticks(ticks, labels=["1/16×", "1/4×", "1× (chance)", "4×", "16×"])
    cb.ax.tick_params(labelsize=6.5, colors=INK_2, length=0)
    cb.outline.set_visible(False)
    cb.set_label("purity / chance (log scale)", fontsize=7, color=INK_2)
    hatch_label = (f"fewer than {min_records} query records" if min_records > 1
                   else "not in the queries or not in the store")
    handles = [Patch(facecolor=SURFACE, edgecolor=INK, linewidth=1.0, label="target statement of the family"),
               Patch(facecolor=SURFACE, edgecolor=GRID, hatch="////", label=hatch_label)]
    if min_records < MIN_RECORDS:
        handles.append(Patch(facecolor=SURFACE, edgecolor=SURFACE,
                             label=f"italic: fewer than {MIN_RECORDS} query records"))
    fig.legend(handles=handles, loc="lower center", frameon=False, fontsize=6.5, labelcolor=INK_2,
               bbox_to_anchor=(0.55, 0.0), ncol=2)

    fig.tight_layout(rect=(0, 0.035, 1, 1))
    suffix = "_all" if min_records < MIN_RECORDS else ""
    out = os.path.join(OUT_DIR, f"per_code_enrichment_{FIGURE_MODE}_k{FIGURE_K}{suffix}")
    fig.savefig(out + ".png", dpi=220, facecolor=SURFACE)
    fig.savefig(out + ".pdf", facecolor=SURFACE)
    plt.close(fig)
    print("Saved:", out + ".png")
    print("Saved:", out + ".pdf")


fig_df = res[res["mode"] == FIGURE_MODE]
if len(fig_df):
    draw_heatmap(fig_df)                     # codes with >= MIN_RECORDS query records
    draw_heatmap(fig_df, min_records=1)      # all codes present in the queries

print("\nDone.")
