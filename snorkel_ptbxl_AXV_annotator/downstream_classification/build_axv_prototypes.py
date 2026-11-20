# =========================================================
# snorkel_ptbxl_AXV_annotator/build_axv_prototypes.py
# =========================================================
# AXV prototypes for both downstream tasks, written ONLY into the AXV vector store:
#   snorkel_ptbxl_AXV_annotator/outputs/vector_store/<mode>/axv_prototypes_hierarchical.npz   (71 statements)
#   snorkel_ptbxl_AXV_annotator/outputs/vector_store/<mode>/axv_prototypes_superclass.npz     (5 superclasses)
# The QRS / ST / PR/AV prototype files are never touched (rebuilding them would invalidate every trained
# ablation checkpoint: check_freshness / the prototype md5 check would refuse them).
#
# The prototype construction is copied from your two builders:
#   hierarchical -> build_prototypes_unified of the hierarchical builder (search inside the group,
#                   K_PER_GROUP 48, SIM_THRESHOLD 0.3), loop over subclass x superclass x group
#   superclass   -> build_prototypes_unified of the superclass builder (search in the whole store,
#                   K_PER_GROUP 24, K_NEIGHBORS_MAX 40, SIM_THRESHOLD 0.5), loop over superclass x group
#
# AXV groups -- one per token, priority axis -> voltage -> R-wave progression -> normal -> uncertain.
# EXACTLY the same rule as assign_groups("axv") in ablation_common.py:
#   LAD (p_lad > 0.5) | RAD | LVH_V | LOW_V | PRWP | AXV_NORMAL (is_axv_normal == 1) | uncertain
# (upper-case names, so they never collide with the PR/AV group "normal" in PROB_COL of the superclass code)
#
# Run from the project root, after build_axv_vector_store.py:
#   python snorkel_ptbxl_AXV_annotator/build_axv_prototypes.py
import json
import ast
import argparse
import numpy as np
import pandas as pd
import faiss

# =========================================================
# CONFIG
# =========================================================
AXV_BASE = "snorkel_ptbxl_AXV_annotator/outputs/vector_store"
PTBXL_FILE = "ptbxl/ptbxl_database.csv"
SCP_FILE = "ptbxl/scp_statements.csv"

MODES = ["full", "no_mask", "mask_only"]
# --record_key: what counts as one record in the neighbour rule ('10 other records', one neighbour per record)
# and in the pool size (>= MIN_SAMPLES records). ecg_id (default) = as before. patient_id = the recording of an
# ICBEB window (ptbxl_database.csv of the windows), so that overlapping windows of one recording count once.
_ap = argparse.ArgumentParser()
_ap.add_argument("--record_key", default="ecg_id", choices=["ecg_id", "patient_id"])
ARGS = _ap.parse_args()
SEED = 42
MIN_SAMPLES = 10

AXV_GROUPS = ["LAD", "RAD", "LVH_V", "LOW_V", "PRWP", "AXV_NORMAL", "uncertain"]
GROUP_PROB = {"LAD": "p_lad", "RAD": "p_rad", "LVH_V": "p_lvh_voltage", "LOW_V": "p_low_voltage",
              "PRWP": "p_prwp", "AXV_NORMAL": "p_axv_normal"}
TASK_PROBS = ["p_lad", "p_rad", "p_lvh_voltage", "p_low_voltage", "p_prwp"]

SUBCLASSES = [
    'DIG','ILMI','ABQRS','NORM','LMI','HVOLT','ISCIN','SVTAC','STACH','LPFB','TRIGU','SARRH',
    'TAB_','QWAVE','ISCLA','STE_','ISCAS','EL','AFIB','ANEUR','CRBBB','LAFB','STD_','LVOLT',
    'PMI','RAO/RAE','AMI','NT_','ASMI','ISCAL','LPR','NST_','SBRAD','IPMI','SEHYP','INVT',
    'ISCIL','INJIL','ISCAN','LVH','LNGQT','ALMI','LAO/LAE','INJLA','SR','IPLMI','3AVB','WPW',
    'PSVT','IVCD','LOWT','INJAL','INJIN','PACE','SVARR','IMI','VCLVH','INJAS','NDT','PAC',
    'RVH','PVC','PRC(S)','ILBBB','ISC_','CLBBB','2AVB','BIGU','AFLT','IRBBB','1AVB'
]
SUPERCLASSES = ["MI", "STTC", "NORM", "CD", "HYP"]


def assign_axv_groups(meta):
    """one group per token (priority order); identical to assign_groups('axv') in ablation_common.py"""
    g = np.full(len(meta), "uncertain", dtype=object)
    normal = meta["is_axv_normal"].values == 1
    g[normal] = "AXV_NORMAL"
    for name, col in reversed([("LAD", "p_lad"), ("RAD", "p_rad"), ("LVH_V", "p_lvh_voltage"),
                               ("LOW_V", "p_low_voltage"), ("PRWP", "p_prwp")]):
        g[meta[col].values > 0.5] = name                  # reversed -> the first task in the list wins
    return g


# =========================================================
# LABELS (as in your builders; per-ECG superclass sets precomputed once -- same semantics, faster)
# =========================================================
ptbxl = pd.read_csv(PTBXL_FILE)
ptbxl["scp_codes"] = ptbxl["scp_codes"].apply(ast.literal_eval)
scp_df = pd.read_csv(SCP_FILE, index_col=0)
scp_df = scp_df[scp_df["diagnostic"] == 1]
scp_to_super = dict(zip(scp_df.index, scp_df["diagnostic_class"]))

codes_of = dict(zip(ptbxl.ecg_id, ptbxl.scp_codes))
REC_OF = dict(zip(ptbxl.ecg_id, ptbxl[ARGS.record_key]))      # ecg_id -> record (identity for ecg_id)
supers_of = {e: {scp_to_super[c] for c in codes if c in scp_to_super} for e, codes in codes_of.items()}


def subclass_to_superclasses(subclass):
    return [scp_to_super[subclass]] if subclass in scp_to_super else []


# =========================================================
# PROTOTYPE FUNCTIONS (copied from your builders)
# =========================================================
def build_prototypes_hierarchical(emb, meta, idx_group):
    """build_prototypes_unified of the hierarchical builder: neighbours searched INSIDE the group."""
    K_PER_GROUP, K_NEIGHBORS_MAX = 48, 4000
    TOP_K, SIM_THRESHOLD, DEDUP_THRESHOLD = 10, 0.3, 0.95
    n = len(idx_group)
    if n < MIN_SAMPLES:
        return [], []
    K_NEIGHBORS = min(K_NEIGHBORS_MAX, max(15, int(0.1 * n)))

    group_vecs = emb[idx_group]
    group_index = faiss.IndexFlatIP(group_vecs.shape[1])
    group_index.add(group_vecs)

    sample_size = min(256, n)
    sample_local_idx = np.random.choice(n, size=sample_size, replace=False)
    sub = group_vecs[sample_local_idx]
    sims = sub @ sub.T
    np.fill_diagonal(sims, -1.0)
    density = np.percentile(sims, 97, axis=1)
    sample_idx = np.array(idx_group)[sample_local_idx]

    k = int(np.clip(n // 20, 3, K_PER_GROUP))
    anchors = []
    for idx in np.argsort(-density):
        cand = sample_idx[idx]
        if not anchors:
            anchors.append(cand)
            continue
        if max(np.dot(emb[cand], emb[a]) for a in anchors) < 0.75:
            anchors.append(cand)
        if len(anchors) >= k:
            break

    protos, infos = [], []
    for a in anchors:
        anchor_ecg = meta.iloc[a]["ecg_id"]
        anchor_rec = meta.iloc[a]["rec_id"]
        D, I = group_index.search(emb[a:a + 1], min(n, K_NEIGHBORS + 100))
        neighbors, seen_ecgs = [], set()
        for local_idx, score in zip(I[0], D[0]):
            if local_idx < 0:
                continue
            global_idx = idx_group[local_idx]
            neighbor_rec = meta.iloc[global_idx]["rec_id"]                # one record = --record_key
            if neighbor_rec == anchor_rec or neighbor_rec in seen_ecgs:
                continue
            neighbors.append(global_idx)
            seen_ecgs.add(neighbor_rec)
            if len(neighbors) >= K_NEIGHBORS:
                break
        if len(neighbors) < MIN_SAMPLES:
            continue
        neigh_idx = np.asarray(neighbors, dtype=int)
        vecs = emb[neigh_idx]
        sims_raw = vecs @ emb[a]
        mask = sims_raw > SIM_THRESHOLD
        neigh_idx, vecs, sims_raw = neigh_idx[mask], vecs[mask], sims_raw[mask]
        if len(neigh_idx) < MIN_SAMPLES:
            continue
        top_idx = np.argsort(-sims_raw)[:TOP_K]
        proto = vecs[top_idx].mean(axis=0)
        proto /= (np.linalg.norm(proto) + 1e-8)
        protos.append(proto.astype("float32"))
        infos.append({
            "anchor_index": int(a), "anchor_record": meta.iloc[a]["record"], "anchor_ecg_id": int(anchor_ecg),
            "num_neighbors": int(len(neigh_idx)),
            "neighbor_indices": [int(x) for x in neigh_idx[:50]],
            "neighbor_ecg_ids": [int(meta.iloc[x]["ecg_id"]) for x in neigh_idx[:50]],
            "mean_sim": float(sims_raw.mean()), "topk_sim": float(sims_raw[top_idx].mean()),
        })
    return dedup(protos, infos, DEDUP_THRESHOLD)


def build_prototypes_superclass(emb, meta, index, idx_group):
    """build_prototypes_unified of the superclass builder: neighbours searched in the WHOLE store."""
    K_PER_GROUP, K_NEIGHBORS_MAX = 24, 40
    TOP_K, SIM_THRESHOLD, DEDUP_THRESHOLD = 10, 0.3, 0.95
    n = len(idx_group)
    if n < MIN_SAMPLES:
        return [], []
    K_NEIGHBORS = min(K_NEIGHBORS_MAX, max(15, int(0.1 * n)))

    vecs_all = emb[idx_group]
    sample_local_idx = np.random.choice(n, size=min(256, n), replace=False)
    sub = vecs_all[sample_local_idx]
    density = np.percentile(sub @ sub.T, 97, axis=1)
    sample_idx = np.array(idx_group)[sample_local_idx]

    k = int(np.clip(n // 20, 3, K_PER_GROUP))
    anchors = []
    for idx in np.argsort(-density):
        cand = sample_idx[idx]
        if not anchors:
            anchors.append(cand)
            continue
        if max(np.dot(emb[cand], emb[a]) for a in anchors) < 0.75:
            anchors.append(cand)
        if len(anchors) >= k:
            break

    protos, infos = [], []
    for a in anchors:
        D, I = index.search(emb[a:a + 1], K_NEIGHBORS)
        neigh_idx = I[0][I[0] >= 0]
        neigh_idx = neigh_idx[meta.iloc[neigh_idx]["rec_id"].values != meta.iloc[a]["rec_id"]]
        if len(neigh_idx) < MIN_SAMPLES:
            continue
        vecs = emb[neigh_idx]
        sims_raw = vecs @ emb[a]
        mask = sims_raw > SIM_THRESHOLD
        neigh_idx, vecs, sims_raw = neigh_idx[mask], vecs[mask], sims_raw[mask]
        if len(neigh_idx) < MIN_SAMPLES:
            continue
        top_idx = np.argsort(-sims_raw)[:TOP_K]
        proto = vecs[top_idx].mean(axis=0)
        proto /= (np.linalg.norm(proto) + 1e-8)
        protos.append(proto.astype("float32"))
        infos.append({
            "anchor_index": int(a), "anchor_record": meta.iloc[a]["record"],
            "num_neighbors": int(len(neigh_idx)),
            "neighbor_indices": [int(x) for x in neigh_idx[:50]],
            "mean_sim": float(sims_raw.mean()), "topk_sim": float(sims_raw[top_idx].mean()),
        })
    return dedup(protos, infos, DEDUP_THRESHOLD)


def dedup(protos, infos, threshold):
    out_p, out_i = [], []
    for p, info in zip(protos, infos):
        if not out_p or max(np.dot(p, q) for q in out_p) < threshold:
            out_p.append(p)
            out_i.append(info)
    return out_p, out_i


def group_rows(meta, idx_pool, group, allow_fallback):
    """rows of idx_pool in `group`; fallback (superclass builder only): add rows with p > 0.3 for that group"""
    rows = idx_pool[meta["axv_group"].values[idx_pool] == group]
    if allow_fallback and group != "uncertain" and len(rows) < MIN_SAMPLES:
        extra = idx_pool[meta[GROUP_PROB[group]].values[idx_pool] > 0.3]
        rows = np.union1d(rows, extra)
    return rows


# =========================================================
# MAIN
# =========================================================
for MODE in MODES:
    np.random.seed(SEED)
    print(f"\n🚀 MODE: {MODE}")

    emb = np.load(f"{AXV_BASE}/{MODE}/axv_embeddings.npy").astype("float32")
    meta = pd.read_csv(f"{AXV_BASE}/{MODE}/axv_metadata.csv")
    assert len(emb) == len(meta)
    emb /= (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    meta["ecg_id"] = meta["record"].apply(lambda x: int(str(x).split("_")[0]))
    meta["rec_id"] = meta["ecg_id"].map(REC_OF)
    meta["p_axv_normal"] = 1.0 - meta[TASK_PROBS].max(axis=1)
    meta["axv_group"] = assign_axv_groups(meta)
    print("   tokens per group:", meta["axv_group"].value_counts().to_dict())

    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    ecg = meta["ecg_id"].values

    # ---------------- hierarchical (71 statements) ----------------
    h_protos, h_info = [], []
    for subclass in SUBCLASSES:
        ecg_sub = {e for e, codes in codes_of.items() if subclass in codes}
        supers = subclass_to_superclasses(subclass) or SUPERCLASSES      # fallback as in your builder
        for superclass in supers:
            ecg_ids = {e for e in ecg_sub if superclass in supers_of[e]}
            if len({REC_OF[e] for e in ecg_ids}) < MIN_SAMPLES:          # records (see --record_key)
                continue
            idx_pool = np.where(np.isin(ecg, list(ecg_ids)))[0]
            if len(idx_pool) < MIN_SAMPLES:
                print(f"⚠️ Not enough AXV samples for {subclass} in {superclass}")
                continue
            for group in AXV_GROUPS:
                rows = group_rows(meta, idx_pool, group, allow_fallback=False)
                if len(rows) < MIN_SAMPLES:
                    continue
                protos, infos = build_prototypes_hierarchical(emb, meta, rows)
                for p, inf in zip(protos, infos):
                    h_info.append({"prototype_id": len(h_protos), "subclass": subclass, "superclass": superclass,
                                   "group": group, "level": "axv", **inf})
                    h_protos.append(p)

    # ---------------- superclass (5) ----------------
    s_protos, s_info = [], []
    for superclass in SUPERCLASSES:
        ecg_ids = [e for e, s in supers_of.items() if superclass in s]
        idx_pool = np.where(np.isin(ecg, ecg_ids))[0]
        if len(idx_pool) < MIN_SAMPLES:
            print(f"⚠️ Not enough samples for superclass {superclass} in AXV (n={len(idx_pool)})")
            continue
        for group in AXV_GROUPS:
            rows = group_rows(meta, idx_pool, group, allow_fallback=True)
            if len(rows) < MIN_SAMPLES:
                print(f"⚠️ AXV | {superclass} | {group} | n={len(rows)}")
                continue
            protos, infos = build_prototypes_superclass(emb, meta, index, rows)
            for p, inf in zip(protos, infos):
                s_info.append({"prototype_id": len(s_protos), "superclass": superclass, "group": group,
                               "level": "axv", **inf})
                s_protos.append(p)

    for name, protos, info in [("hierarchical", h_protos, h_info), ("superclass", s_protos, s_info)]:
        if not protos:
            print(f"⚠️ no {name} prototypes built for {MODE}")
            continue
        path = f"{AXV_BASE}/{MODE}/axv_prototypes_{name}.npz"
        np.savez(path, prototypes=np.stack(protos).astype("float32"), metadata=json.dumps(info))
        per_group = pd.Series([i["group"] for i in info]).value_counts().to_dict()
        print(f"✅ {name}: {len(protos)} prototypes -> {path}\n   per group: {per_group}")

print("\n🎉 DONE")