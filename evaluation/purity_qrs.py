# ============================================================
# QRS SEMANTIC NEIGHBORHOOD PURITY  -  all modes in one run
# Record-level deduplication, same metrics as the PR/AV script
#
# For every MODE in MODES (full | no_mask | mask_only):
#   - queries are embedded in batches with the mode's model, using the
#     same channel slicing as train_qrs_embedder.py
#   - neighbours come from that mode's FAISS index (train folds),
#     the query's own record is excluded, at most ONE neighbour per record
#
# Metrics per weak predicate (Wide / RBBB / LBBB) and class 0/1:
#   label_purity          unknown neighbour is ignored
#   label_purity_strict   unknown neighbour counts as wrong   -> lower bound
#   label_purity_lenient  unknown neighbour counts as right   -> upper bound
#   chance levels + enrichment (purity / chance), neighbour label coverage,
#   lead purity, SCP-diagnosis-group purity (independent of the weak labels),
#   morphology purity (diagnostic_super, only if that column exists)
#
# QRS predicates are INDEPENDENT binary weak predicates.
# We do NOT construct Normal/RBBB/LBBB from p_rbbb/p_lbbb.
# ============================================================

import os
import sys
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import faiss

from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

MODES = ["full", "no_mask", "mask_only"]   # run a subset by shortening this list

# project root: $PROTO_ROOT, or the repository root (parent folder of evaluation/)
PROJECT_ROOT = os.environ.get("PROTO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


def root_path(relative):
    return os.path.join(PROJECT_ROOT, relative)


SIGNAL_FILE = root_path("snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_dataset.npy")
FULL_META_FILE = root_path("snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv")
PTBXL_DB = root_path("ptbxl/ptbxl_database.csv")
OUT_DIR = root_path("snorkel_ptbxl_QRS_annotator/outputs/purity")
os.makedirs(OUT_DIR, exist_ok=True)


def vector_dir(mode):
    return root_path(f"snorkel_ptbxl_QRS_annotator/outputs/vector_store/{mode}")


def model_file(mode):
    return root_path(f"snorkel_ptbxl_QRS_annotator/outputs/embeddings/qrs_embedder_{mode}.pt")


EMBED_DIM = 128
N_CHANNELS = 4            # train_qrs_embedder.py uses signals[:, :4] (ECG + 3 masks)
K_VALUES = [5, 10]
K_MAX = max(K_VALUES)
SEARCH_EXTRA = 200        # extra FAISS candidates, needed because of the record dedup
BATCH_SIZE = 1024         # queries embedded / searched per batch
USE_FAISS_GPU = True      # moves the index to the GPU if faiss-gpu is installed

TRAIN_FOLDS = set(range(1, 9))
QUERY_FOLDS = {10}        # same as PR/AV ({9, 10} = same queries as the earlier QRS runs;
                          # the QRS training does not use fold 9, so both are clean)

SAVE_QUERY_LEVEL = True   # per-query CSV (large: one row per evaluated beat)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PREDICATES = {
    "wide": "is_wide",
    "rbbb": "is_rbbb",
    "lbbb": "is_lbbb",
}

# SCP groups relevant for QRS morphology, checked in this order (first match wins)
QRS_SCP_GROUPS = ("CLBBB", "CRBBB", "ILBBB", "IRBBB", "IVCD", "WPW", "LAFB", "LPFB")
MASK_ONLY_DROP_EMPTY = False   # the QRS vector store keeps beats without masks
                               # (all three stores have the same 208,498 beats)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================================
# MODEL IMPORT
# ============================================================

from snorkel_ptbxl_QRS_annotator.models.qrs_embedder import (
    MultiLeadQRSEmbedder
)

# ============================================================
# SHARED DATA (loaded once for all modes)
# ============================================================

print("=" * 70)
print("Loading QRS purity evaluation data")
print("=" * 70)

signals = np.load(SIGNAL_FILE, mmap_mode="r")
full_meta = pd.read_csv(FULL_META_FILE)

print("\nSignals:", signals.shape)
print("Full metadata:", full_meta.shape)

assert len(full_meta) == len(signals), (
    f"Full metadata ({len(full_meta)}) != signals ({len(signals)})"
)
for c in ["record", "strat_fold", "lead"] + list(PREDICATES.values()):
    assert c in full_meta.columns, f"Missing required column in full metadata: {c}"


def label_array(df, col):
    """1 / 0 for known labels, -1 for anything else (-1, NaN, ...)."""
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    out = np.full(len(v), -1, dtype=np.int8)
    out[v == 0] = 0
    out[v == 1] = 1
    return out

# ------------------------------------------------------------
# SCP diagnosis groups (independent of the weak labels)
# ------------------------------------------------------------

def scp_group(codes):
    k = set(codes)
    for g in QRS_SCP_GROUPS:
        if g in k:
            return g
    return "NORM" if ("NORM" in k and k <= {"NORM", "SR"}) else np.nan

_db = pd.read_csv(PTBXL_DB)
_db["record"] = _db["filename_lr"].apply(os.path.basename)
SCP_GROUP = dict(zip(_db["record"], _db["scp_codes"].apply(lambda s: scp_group(ast.literal_eval(s)))))
full_meta["scp_group"] = full_meta["record"].map(SCP_GROUP)
print("\nscp_group counts (full, beats):", full_meta["scp_group"].value_counts().to_dict())

GROUP_NAMES = list(QRS_SCP_GROUPS) + ["NORM"]
GROUP_CODE = {g: i for i, g in enumerate(GROUP_NAMES)}


def group_codes(series):
    return series.map(GROUP_CODE).fillna(-1).astype(np.int16).to_numpy()


HAS_MORPHOLOGY = "diagnostic_super" in full_meta.columns
print("Morphology field (diagnostic_super) available:", HAS_MORPHOLOGY)

full_records = full_meta["record"].to_numpy()
full_leads = full_meta["lead"].to_numpy().astype(np.int64)
full_y = {n: label_array(full_meta, c) for n, c in PREDICATES.items()}
full_grp = group_codes(full_meta["scp_group"])

# ------------------------------------------------------------
# Query beats (same for every mode); beats unknown for every
# predicate are skipped before embedding
# ------------------------------------------------------------

assert not (QUERY_FOLDS & TRAIN_FOLDS), "query folds overlap the training folds"
in_query_folds = full_meta["strat_fold"].isin(QUERY_FOLDS).to_numpy()
any_known = np.zeros(len(full_meta), dtype=bool)
for n in PREDICATES:
    any_known |= full_y[n] >= 0
query_pool = np.flatnonzero(in_query_folds & any_known)
test_records = set(full_records[in_query_folds])

print("\nTotal QRS beats:", len(full_meta))
print("Beats in query folds:", int(in_query_folds.sum()))
print("Query beats with >= 1 known predicate:", len(query_pool))
print("Query records:", len(test_records))

n_train_beats = int(full_meta["strat_fold"].isin(TRAIN_FOLDS).sum())

# ============================================================
# HELPERS
# ============================================================

def slice_mode(x, mode):
    """Same channel selection as train_qrs_embedder.py."""
    x = x[:, :N_CHANNELS]
    if mode == "no_mask":
        return x[:, :1]
    if mode == "mask_only":
        return x[:, 1:]
    return x


def load_store(mode):
    d = vector_dir(mode)
    train_meta = pd.read_csv(os.path.join(d, "qrs_metadata.csv"))
    index = faiss.read_index(os.path.join(d, "qrs_index.faiss"))

    print("Train metadata:", train_meta.shape)
    print("FAISS ntotal:", index.ntotal)
    assert len(train_meta) == index.ntotal, (
        f"Train metadata ({len(train_meta)}) != FAISS ntotal ({index.ntotal})"
    )
    for c in ["record", "lead"] + list(PREDICATES.values()):
        assert c in train_meta.columns, f"Missing required column in train metadata: {c}"
    assert not (test_records & set(train_meta["record"])), "query-fold records found in the vector store"

    train_meta["scp_group"] = train_meta["record"].map(SCP_GROUP)

    if USE_FAISS_GPU and torch.cuda.is_available() and hasattr(faiss, "StandardGpuResources"):
        try:
            index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
            print("FAISS index on GPU")
        except Exception as e:                       # fall back to CPU search
            print("FAISS GPU not used:", e)

    return train_meta, index


def load_model(mode):
    model = MultiLeadQRSEmbedder(embed_dim=EMBED_DIM, mode=mode).to(DEVICE)
    model.load_state_dict(torch.load(model_file(mode), map_location=DEVICE))
    model.eval()
    return model


@torch.no_grad()
def embed_batch(model, idx, mode):
    """Shared embedding z (first model output), L2-normalized."""
    x = slice_mode(np.asarray(signals[idx]), mode)
    xb = torch.tensor(x, dtype=torch.float32, device=DEVICE)
    lb = torch.tensor(full_leads[idx], dtype=torch.long, device=DEVICE)
    out = model(xb, lb)
    z = out[0] if isinstance(out, (tuple, list)) else out
    z = F.normalize(z, dim=1)
    return z.cpu().numpy().astype(np.float32)


def dedup_neighbours(cand_rows, train_codes, query_code):
    """First K_MAX candidates from distinct training records, query record excluded."""
    cand_rows = cand_rows[cand_rows >= 0]
    codes = train_codes[cand_rows]
    keep = codes != query_code
    cand_rows, codes = cand_rows[keep], codes[keep]
    _, first = np.unique(codes, return_index=True)   # first hit of every record
    first.sort()                                     # back to similarity order
    return cand_rows[first[:K_MAX]]


def ratio(a, n):
    return a / n if n > 0 else np.nan

# ============================================================
# ONE MODE
# ============================================================

def evaluate_mode(mode):

    print("\n" + "#" * 70)
    print(f"# MODE: {mode}")
    print("#" * 70)

    torch.manual_seed(0)

    train_meta, index = load_store(mode)

    print("\nLoading model:", model_file(mode))
    model = load_model(mode)
    print("Model loaded on:", DEVICE)

    train_codes, uniques = pd.factorize(train_meta["record"])
    code_of = {r: i for i, r in enumerate(uniques)}
    train_leads = train_meta["lead"].to_numpy().astype(np.int64)
    train_y = {n: label_array(train_meta, c) for n, c in PREDICATES.items()}
    train_grp = group_codes(train_meta["scp_group"])

    if HAS_MORPHOLOGY and "diagnostic_super" in train_meta.columns:
        morph_codes, morph_uniques = pd.factorize(
            pd.concat([full_meta["diagnostic_super"], train_meta["diagnostic_super"]]))
        q_morph_all = morph_codes[:len(full_meta)]
        train_morph = morph_codes[len(full_meta):]
    else:
        q_morph_all = train_morph = None

    # mask_only: if the store dropped beats without masks, drop such queries too
        # mask_only: drop queries without masks only if the store builder did the same
    drop_empty = mode == "mask_only" and MASK_ONLY_DROP_EMPTY
    print(f"Store beats: {len(train_meta):,} -> drop empty-mask queries: {drop_empty}")
    # --------------------------------------------------------
    # coverage
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("WEAK LABEL COVERAGE (pos / neg / unknown)   query folds | store")
    print("=" * 70)
    for name in PREDICATES:
        q = full_y[name][in_query_folds]
        s = train_y[name]
        print(f"{name:6s} query {np.sum(q == 1):>8,} / {np.sum(q == 0):>8,} / {np.sum(q < 0):>8,} | "
              f"store {np.sum(s == 1):>9,} / {np.sum(s == 0):>9,} / {np.sum(s < 0):>9,}")

    # --------------------------------------------------------
    # chance levels (what a random store neighbour would score)
    # --------------------------------------------------------
    base_rate, known_rate = {}, {}
    for name in PREDICATES:
        v = train_y[name]
        known = v >= 0
        known_rate[name] = float(known.mean())
        kv = v[known]
        base_rate[name] = {1: float(np.mean(kv == 1)) if len(kv) else np.nan,
                           0: float(np.mean(kv == 0)) if len(kv) else np.nan}

    def chance_levels(name, c):
        b, q = base_rate[name][c], known_rate[name]
        return {"conditional": b, "strict": b * q, "lenient": b * q + (1 - q)}

    # --------------------------------------------------------
    # retrieval in batches
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"RUNNING QRS SEMANTIC NEIGHBORHOOD PURITY (mode = {mode}, "
          f"query folds = {sorted(QUERY_FOLDS)})")
    print("=" * 70)

    q_list, nn_list = [], []
    n_short = n_empty = 0

    for start in tqdm(range(0, len(query_pool), BATCH_SIZE), desc=f"QRS queries [{mode}]"):
        idx = query_pool[start:start + BATCH_SIZE]

        if drop_empty:
            masks = np.nan_to_num(slice_mode(np.asarray(signals[idx]), "mask_only"))
            keep = masks.sum(axis=(1, 2)) > 0
            n_empty += int((~keep).sum())
            idx = idx[keep]
            if len(idx) == 0:
                continue

        z = embed_batch(model, idx, mode)
        _, I = index.search(z, K_MAX + SEARCH_EXTRA)

        for row, qi in enumerate(idx):
            nn = dedup_neighbours(I[row], train_codes, code_of.get(full_records[qi], -1))
            if len(nn) < K_MAX:
                n_short += 1
                continue
            q_list.append(qi)
            nn_list.append(nn)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    Q = np.asarray(q_list, dtype=np.int64)
    NN = np.stack(nn_list).astype(np.int64)                  # [n_queries, K_MAX]

    print(f"\nEvaluated queries: {len(Q):,}")
    print(f"Skipped (fewer than {K_MAX} distinct records in {K_MAX + SEARCH_EXTRA} candidates): {n_short:,}")
    if drop_empty:
        print(f"Skipped (empty masks, mask_only): {n_empty:,}")

    nn_path = os.path.join(OUT_DIR, f"qrs_neighbors_{mode}.npz")
    np.savez(nn_path, query_idx=Q, neighbors=NN)
    print("Saved neighbours:", nn_path)

    # --------------------------------------------------------
    # metrics (vectorized over all queries)
    # --------------------------------------------------------
    q_leads = full_leads[Q]
    q_grp = full_grp[Q]
    nn_leads = train_leads[NN]
    nn_grp = train_grp[NN]

    per_query = {"query_idx": Q, "record": full_records[Q], "lead": q_leads,
                 "scp_group": full_meta["scp_group"].to_numpy()[Q]}

    lead_agree, grp_agree, grp_n, morph_agree, morph_n = {}, {}, {}, {}, {}
    for k in K_VALUES:
        lead_agree[k] = (nn_leads[:, :k] == q_leads[:, None]).sum(1)
        g_valid = (nn_grp[:, :k] >= 0) & (q_grp[:, None] >= 0)
        grp_agree[k] = ((nn_grp[:, :k] == q_grp[:, None]) & g_valid).sum(1)
        grp_n[k] = g_valid.sum(1)
        per_query[f"lead_purity@{k}"] = lead_agree[k] / k
        per_query[f"group_purity@{k}"] = np.where(grp_n[k] > 0, grp_agree[k] / np.maximum(grp_n[k], 1), np.nan)

        if q_morph_all is not None:
            qm = q_morph_all[Q]
            nm = train_morph[NN[:, :k]]
            m_valid = (nm >= 0) & (qm[:, None] >= 0)
            morph_agree[k] = ((nm == qm[:, None]) & m_valid).sum(1)
            morph_n[k] = m_valid.sum(1)
            per_query[f"morphology_purity@{k}"] = np.where(
                morph_n[k] > 0, morph_agree[k] / np.maximum(morph_n[k], 1), np.nan)

    class_rows, overall_rows = [], []

    for name in PREDICATES:
        qy = full_y[name][Q]
        ny = train_y[name][NN]
        per_query[f"{name}_query"] = np.where(qy >= 0, qy, np.nan)

        # per-query weak agreement
        agree, n_known = {}, {}
        for k in K_VALUES:
            nk = ny[:, :k]
            agree[k] = ((nk == qy[:, None]) & (qy[:, None] >= 0)).sum(1)
            n_known[k] = (nk >= 0).sum(1)
            ok = qy >= 0
            per_query[f"{name}_purity@{k}"] = np.where(
                ok & (n_known[k] > 0), agree[k] / np.maximum(n_known[k], 1), np.nan)
            per_query[f"{name}_purity_strict@{k}"] = np.where(ok, agree[k] / k, np.nan)
            per_query[f"{name}_purity_lenient@{k}"] = np.where(ok, (agree[k] + k - n_known[k]) / k, np.nan)

        for c in (0, 1):
            m = qy == c
            if not m.any():
                continue
            ch = chance_levels(name, c)
            r = {"predicate": name, "class": c, "N": int(m.sum()),
                 "base_rate": ch["conditional"], "known_rate": known_rate[name],
                 "chance_strict": ch["strict"], "chance_lenient": ch["lenient"]}
            for k in K_VALUES:
                a, n, tot = agree[k][m].sum(), n_known[k][m].sum(), k * int(m.sum())
                p = ratio(a, n)
                p_strict = ratio(a, tot)
                p_lenient = ratio(a + (tot - n), tot)
                r[f"label_purity@{k}"] = p
                r[f"lift@{k}"] = p - ch["conditional"]
                r[f"enrichment@{k}"] = ratio(p, ch["conditional"])
                r[f"label_purity_strict@{k}"] = p_strict
                r[f"enrichment_strict@{k}"] = ratio(p_strict, ch["strict"])
                r[f"label_purity_lenient@{k}"] = p_lenient
                r[f"enrichment_lenient@{k}"] = ratio(p_lenient, ch["lenient"])
                r[f"neighbour_coverage@{k}"] = ratio(n, tot)
                r[f"lead_purity@{k}"] = ratio(lead_agree[k][m].sum(), tot)
                r[f"group_purity@{k}"] = ratio(grp_agree[k][m].sum(), grp_n[k][m].sum())
                if q_morph_all is not None:
                    r[f"morphology_purity@{k}"] = ratio(morph_agree[k][m].sum(), morph_n[k][m].sum())
            class_rows.append(r)

        # overall per predicate (both classes pooled)
        m = qy >= 0
        if m.any():
            N0, N1 = int(np.sum(qy == 0)), int(np.sum(qy == 1))
            N = N0 + N1
            wch = lambda kind: (N0 * chance_levels(name, 0)[kind] + N1 * chance_levels(name, 1)[kind]) / N
            r = {"predicate": name, "N": N, "chance": wch("conditional"),
                 "chance_strict": wch("strict"), "chance_lenient": wch("lenient")}
            for k in K_VALUES:
                a, n, tot = agree[k][m].sum(), n_known[k][m].sum(), k * N
                r[f"label_purity@{k}"] = ratio(a, n)
                r[f"lift@{k}"] = r[f"label_purity@{k}"] - r["chance"]
                r[f"label_purity_strict@{k}"] = ratio(a, tot)
                r[f"label_purity_lenient@{k}"] = ratio(a + (tot - n), tot)
                r[f"neighbour_coverage@{k}"] = ratio(n, tot)
                r[f"lead_purity@{k}"] = ratio(lead_agree[k][m].sum(), tot)
            overall_rows.append(r)

    per_class_df = pd.DataFrame(class_rows)
    overall_df = pd.DataFrame(overall_rows)

    # --------------------------------------------------------
    # macro average over all predicate/class rows (each row equal weight)
    # --------------------------------------------------------
    macro_metrics = ["label_purity", "lift", "enrichment",
                     "label_purity_strict", "label_purity_lenient",
                     "neighbour_coverage", "lead_purity", "group_purity"]
    if q_morph_all is not None:
        macro_metrics.append("morphology_purity")
    macro_rows = []
    for k in K_VALUES:
        for metric in macro_metrics:
            v = per_class_df[f"{metric}@{k}"].dropna()
            macro_rows.append({"metric": metric, "k": k,
                               "macro_average": v.mean() if len(v) else np.nan,
                               "N_groups": len(v)})
    macro_df = pd.DataFrame(macro_rows)

    # --------------------------------------------------------
    # purity by actual diagnosis (SCP group of the query)
    # --------------------------------------------------------
    query_df = pd.DataFrame(per_query)
    gq = query_df.dropna(subset=["scp_group"])
    group_df = gq.groupby("scp_group")[[f"group_purity@{k}" for k in K_VALUES]].mean()
    group_df["N_queries"] = gq.groupby("scp_group").size()
    group_df["N_records"] = gq.groupby("scp_group")["record"].nunique()
    store_groups = pd.Series(train_meta["scp_group"]).dropna()
    group_df["chance"] = store_groups.value_counts(normalize=True).reindex(group_df.index)

    return {
        "query_level": query_df,
        "per_class": per_class_df,
        "overall": overall_df,
        "macro": macro_df,
        "by_group": group_df.reset_index(),
    }

# ============================================================
# PRINT + SAVE ONE MODE
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)
fmt = lambda x: f"{x:.4f}"


def report(mode, outputs):

    per_class_df = outputs["per_class"]

    main_cols = ["predicate", "class", "N", "base_rate"] + [
        f"{m}@{k}" for k in K_VALUES
        for m in ("label_purity", "enrichment", "lead_purity", "group_purity")
    ]
    print("\n" + "=" * 70 + f"\nQRS PURITY BY WEAK PREDICATE / CLASS  [{mode}]\n" + "=" * 70)
    print(per_class_df[main_cols].to_string(index=False, float_format=fmt))

    for k in K_VALUES:
        unk_cols = ["predicate", "class", "N", "known_rate", f"neighbour_coverage@{k}",
                    f"label_purity@{k}", f"label_purity_strict@{k}", f"label_purity_lenient@{k}",
                    "base_rate", "chance_strict", "chance_lenient",
                    f"enrichment@{k}", f"enrichment_strict@{k}", f"enrichment_lenient@{k}"]
        print("\n" + "=" * 70 + f"\nUNKNOWN HANDLING  (k = {k})  [{mode}]  "
              "label_purity = ignored | strict = wrong | lenient = correct\n" + "=" * 70)
        print(per_class_df[unk_cols].to_string(index=False, float_format=fmt))

    print("\n" + "=" * 70 + f"\nQRS OVERALL BY PREDICATE  [{mode}]\n" + "=" * 70)
    print(outputs["overall"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nQRS MACRO AVERAGE (all predicate/class rows)  [{mode}]\n" + "=" * 70)
    print(outputs["macro"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nPURITY BY SCP DIAGNOSIS GROUP  [{mode}]\n" + "=" * 70)
    print(outputs["by_group"].to_string(index=False, float_format=fmt))

    print("\n" + "=" * 70 + f"\nSAVED  [{mode}]\n" + "=" * 70)
    for tag, d in outputs.items():
        if tag == "query_level" and not SAVE_QUERY_LEVEL:
            continue
        path = os.path.join(OUT_DIR, f"qrs_purity_record_deduplicated_{tag}_{mode}.csv")
        d.to_csv(path, index=False)
        print(path)

# ============================================================
# RUN ALL MODES
# ============================================================

all_per_class, all_by_group = [], []

for mode in MODES:

    if not os.path.exists(model_file(mode)) or not os.path.isdir(vector_dir(mode)):
        print(f"\n[skip] {mode}: model or vector store not found")
        continue

    outputs = evaluate_mode(mode)
    report(mode, outputs)

    all_per_class.append(outputs["per_class"].assign(mode=mode))
    all_by_group.append(outputs["by_group"].assign(mode=mode))

# ============================================================
# SIDE-BY-SIDE COMPARISON OF THE MODES
# ============================================================

if all_per_class:

    cmp = pd.concat(all_per_class, ignore_index=True)
    done = [m for m in MODES if m in set(cmp["mode"])]

    for k in K_VALUES:
        print("\n" + "=" * 70 + f"\nMODE COMPARISON @{k}  (weak = label_purity, "
              "enr = enrichment over chance, lead = lead_purity, grp = SCP-group purity)\n" + "=" * 70)
        wide = cmp.pivot_table(
            index=["predicate", "class"], columns="mode",
            values=["N", f"label_purity@{k}", f"enrichment@{k}",
                    f"lead_purity@{k}", f"group_purity@{k}"],
        )
        wide = wide.rename(columns={f"label_purity@{k}": "weak", f"enrichment@{k}": "enr",
                                    f"lead_purity@{k}": "lead", f"group_purity@{k}": "grp"},
                           level=0)
        wide = wide.reindex(columns=pd.MultiIndex.from_product(
            [["N", "weak", "enr", "lead", "grp"], done]))
        print(wide.to_string(float_format=fmt))

    grp_cmp = pd.concat(all_by_group, ignore_index=True)
    print("\n" + "=" * 70 + "\nMODE COMPARISON: PURITY BY SCP DIAGNOSIS GROUP @5\n" + "=" * 70)
    g = grp_cmp.pivot_table(index="scp_group", columns="mode", values="group_purity@5")
    g = g.reindex(columns=done)
    g["N_records"] = grp_cmp.groupby("scp_group")["N_records"].max()
    g["chance"] = grp_cmp.groupby("scp_group")["chance"].first()
    print(g.to_string(float_format=fmt))

    cmp_path = os.path.join(OUT_DIR, "qrs_purity_mode_comparison.csv")
    cmp.to_csv(cmp_path, index=False)
    grp_path = os.path.join(OUT_DIR, "qrs_purity_mode_comparison_by_group.csv")
    grp_cmp.to_csv(grp_path, index=False)
    print("\nSaved:", cmp_path)
    print("Saved:", grp_path)

print("\nDone.")
