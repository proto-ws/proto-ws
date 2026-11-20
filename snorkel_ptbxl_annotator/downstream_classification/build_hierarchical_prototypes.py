import os
import json
import argparse
import numpy as np
import pandas as pd
import faiss
import ast

# =========================================================
# CONFIG
# =========================================================
ST_BASE = "snorkel_ptbxl_annotator/outputs/vector_store_multilead"
QRS_BASE = "snorkel_ptbxl_QRS_annotator/outputs/vector_store"
PRAV_BASE = "snorkel_ptbxl_PR_AV_annotator/outputs/vector_store"

PRAV_GROUPS = [
    "normal",
    "first_deg_avb",
    "wenckebach",
    "mobitz_ii",
    "high_grade_block",
    "short_pr",
    "unknown",
]

PTBXL_FILE = "ptbxl/ptbxl_database.csv"

MODES = ["full", "no_mask", "mask_only"]

K_PER_GROUP = 48
K_NEIGHBORS_MAX = 4000
MIN_SAMPLES = 10
SEED = 42
TAU = 0.35

TOP_K = 10

MAX_PER_ECG = 1       # analogous to your first code's MAX_PER_REC_LEAD
SIM_THRESHOLD = 0.3
DEDUP_THRESHOLD = 0.95
SEARCH_EXTRA = 1000

np.random.seed(SEED)

# --record_key: what counts as one record in the neighbour rule ('10 other records', one neighbour per record)
# and in the pool size (>= MIN_SAMPLES records). ecg_id (default) = as before. patient_id = the recording of an
# ICBEB window (ptbxl_database.csv of the windows), so that overlapping windows of one recording count once.
_ap = argparse.ArgumentParser()
_ap.add_argument("--record_key", default="ecg_id", choices=["ecg_id", "patient_id"])
ARGS = _ap.parse_args()

# =========================================================
# LABELS
# =========================================================
SUBCLASSES = [
    'DIG','ILMI','ABQRS','NORM','LMI','HVOLT','ISCIN','SVTAC','STACH','LPFB','TRIGU','SARRH',
    'TAB_','QWAVE','ISCLA','STE_','ISCAS','EL','AFIB','ANEUR','CRBBB','LAFB','STD_','LVOLT',
    'PMI','RAO/RAE','AMI','NT_','ASMI','ISCAL','LPR','NST_','SBRAD','IPMI','SEHYP','INVT',
    'ISCIL','INJIL','ISCAN','LVH','LNGQT','ALMI','LAO/LAE','INJLA','SR','IPLMI','3AVB','WPW',
    'PSVT','IVCD','LOWT','INJAL','INJIN','PACE','SVARR','IMI','VCLVH','INJAS','NDT','PAC',
    'RVH','PVC','PRC(S)','ILBBB','ISC_','CLBBB','2AVB','BIGU','AFLT','IRBBB','1AVB'
]

ptbxl = pd.read_csv(PTBXL_FILE)
ptbxl["scp_codes"] = ptbxl["scp_codes"].apply(ast.literal_eval)

def make_multilabel(x):
    return [int(c in x) for c in SUBCLASSES]

ptbxl["labels"] = ptbxl["scp_codes"].apply(make_multilabel)
label_map = dict(zip(ptbxl.ecg_id, ptbxl.labels))
REC_OF = dict(zip(ptbxl.ecg_id, ptbxl[ARGS.record_key]))      # ecg_id -> record (identity for ecg_id)

SCP_FILE = "ptbxl/scp_statements.csv"

scp_df = pd.read_csv(SCP_FILE, index_col=0)
scp_df = scp_df[scp_df["diagnostic"] == 1]

scp_to_super = dict(zip(scp_df.index, scp_df["diagnostic_class"]))

SUPERCLASSES = ["MI", "STTC", "NORM", "CD", "HYP"]

def subclass_to_superclasses(subclass):
    supers = set()
    for code, sup in scp_to_super.items():
        if code == subclass:
            supers.add(sup)
    return list(supers)
# =========================================================
# 🔥 UNIFIED PROTOTYPE BUILDER
# =========================================================

def build_prototypes_unified(
    emb,
    meta,
    index,
    idx_group,
    weights_vec=None
):

    n = len(idx_group)

    if n < MIN_SAMPLES:
        return [], []

    # =========================================================
    # PARAMETERS
    # =========================================================

    K_NEIGHBORS = min(
        K_NEIGHBORS_MAX,
        max(15, int(0.1 * n))
    )

    TOP_K = 10
    SIM_THRESHOLD = 0.3
    DEDUP_THRESHOLD = 0.95

    # =========================================================
    # IMPORTANT:
    # BUILD GROUP-ONLY FAISS INDEX
    # =========================================================

    group_vecs = emb[idx_group]

    group_index = faiss.IndexFlatIP(
        group_vecs.shape[1]
    )

    group_index.add(group_vecs)

    # Set lookup ONCE
    group_set = set(idx_group)

    # =========================================================
    # SAMPLE FOR DENSITY
    # =========================================================

    sample_size = min(256, n)

    vecs_all = emb[idx_group]

    sample_local_idx = np.random.choice(
        len(vecs_all),
        size=sample_size,
        replace=False
    )

    sub = vecs_all[sample_local_idx]

    sims = sub @ sub.T
    np.fill_diagonal(sims, -1.0)

    density = np.percentile(
        sims,
        97,
        axis=1
    )

    sample_idx = np.array(idx_group)[sample_local_idx]

    # =========================================================
    # SELECT ANCHORS
    # =========================================================

    k = int(
        np.clip(
            n // 20,
            3,
            K_PER_GROUP
        )
    )

    candidate_order = np.argsort(-density)

    anchors = []

    for idx in candidate_order:

        cand = sample_idx[idx]

        if len(anchors) == 0:
            anchors.append(cand)
            continue

        max_sim = max(
            np.dot(emb[cand], emb[a])
            for a in anchors
        )

        if max_sim < 0.75:
            anchors.append(cand)

        if len(anchors) >= k:
            break

    protos = []
    infos = []

    # =========================================================
    # BUILD PROTOTYPES
    # =========================================================

    for a in anchors:

        anchor_ecg = meta.iloc[a]["ecg_id"]
        anchor_rec = meta.iloc[a]["rec_id"]

        # =====================================================
        # SEARCH ONLY WITHIN THIS GROUP
        # =====================================================

        SEARCH_K = min(
            len(idx_group),
            K_NEIGHBORS + 100
        )

        D, I = group_index.search(
            emb[a:a + 1],
            SEARCH_K
        )

        neighbors = []
        scores = []

        seen_ecgs = set()

        # =====================================================
        # FILTER
        # =====================================================

        for local_idx, score in zip(I[0], D[0]):

            if local_idx < 0:
                continue

            # Convert GROUP-local index -> GLOBAL index
            global_idx = idx_group[local_idx]

            m = meta.iloc[global_idx]

            neighbor_rec = m["rec_id"]

            # -----------------------------------------------
            # Exclude anchor ECG (its record, see --record_key)
            # -----------------------------------------------

            if neighbor_rec == anchor_rec:
                continue

            # -----------------------------------------------
            # One beat per ECG (per record, see --record_key)
            # -----------------------------------------------

            if neighbor_rec in seen_ecgs:
                continue

            neighbors.append(global_idx)
            scores.append(float(score))

            seen_ecgs.add(neighbor_rec)

            if len(neighbors) >= K_NEIGHBORS:
                break

        # =====================================================
        # NOT ENOUGH NEIGHBORS
        # =====================================================

        if len(neighbors) < MIN_SAMPLES:

            print(
                f"Anchor {a}: only {len(neighbors)} "
                f"group neighbours after ECG exclusion"
            )

            continue

        neigh_idx = np.asarray(
            neighbors,
            dtype=int
        )

        vecs = emb[neigh_idx]

        # =====================================================
        # SIMILARITY FILTER
        # =====================================================

        sims_raw = vecs @ emb[a]

        mask = sims_raw > SIM_THRESHOLD

        neigh_idx = neigh_idx[mask]
        vecs = vecs[mask]
        sims_raw = sims_raw[mask]

        if len(neigh_idx) < MIN_SAMPLES:

            print(
                f"Anchor {a}: only {len(neigh_idx)} "
                f"neighbours after similarity filter "
                f"(max="
                f"{sims_raw.max() if len(sims_raw) else -1:.3f})"
            )

            continue

        # =====================================================
        # TOP-K
        # =====================================================

        top_idx = np.argsort(-sims_raw)[:TOP_K]

        vecs_top = vecs[top_idx]

        proto = vecs_top.mean(axis=0)

        proto /= (
            np.linalg.norm(proto) + 1e-8
        )

        protos.append(
            proto.astype("float32")
        )

        # =====================================================
        # INFO
        # =====================================================

        infos.append({
            "anchor_index": int(a),
            "anchor_record": meta.iloc[a]["record"],
            "anchor_ecg_id": int(anchor_ecg),

            "num_neighbors": int(len(neigh_idx)),

            "neighbor_indices": [
                int(x)
                for x in neigh_idx[:50]
            ],

            "neighbor_ecg_ids": [
                int(meta.iloc[x]["ecg_id"])
                for x in neigh_idx[:50]
            ],

            "mean_sim": float(
                sims_raw.mean()
            ),

            "topk_sim": float(
                sims_raw[top_idx].mean()
            )
        })

    # =========================================================
    # REMOVE DUPLICATE PROTOTYPES
    # =========================================================

    filtered_protos = []
    filtered_infos = []

    for p, info in zip(protos, infos):

        if len(filtered_protos) == 0:

            filtered_protos.append(p)
            filtered_infos.append(info)

            continue

        sims = [
            np.dot(p, q)
            for q in filtered_protos
        ]

        if max(sims) < DEDUP_THRESHOLD:

            filtered_protos.append(p)
            filtered_infos.append(info)

    return filtered_protos, filtered_infos

# =========================================================
# DIAGNOSTIC
# =========================================================
def check_group_collapse(protos, meta):

    groups = ["RBBB", "LBBB", "NARROW"]
    centroids = {}

    for g in groups:
        vecs = [p for p, m in zip(protos, meta) if m["group"] == g]
        if len(vecs) == 0:
            print(f"{g}: ❌ no prototypes")
            continue

        vecs = np.stack(vecs)
        centroids[g] = vecs.mean(axis=0)
        centroids[g] /= (np.linalg.norm(centroids[g]) + 1e-8)

    print("\n🔍 Centroid cosine similarity:")
    for g1 in groups:
        for g2 in groups:
            if g1 < g2 and g1 in centroids and g2 in centroids:
                sim = float(np.dot(centroids[g1], centroids[g2]))
                print(f"{g1} vs {g2}: {sim:.4f}")

# =========================================================
# MAIN
# =========================================================
for MODE in MODES:

    print(f"\n🚀 MODE: {MODE}")

    # ========================= ST =========================
    st_emb = np.load(f"{ST_BASE}/{MODE}/st_embeddings.npy").astype("float32")
    st_meta = pd.read_csv(f"{ST_BASE}/{MODE}/st_metadata.csv")

    st_emb /= (np.linalg.norm(st_emb, axis=1, keepdims=True) + 1e-8)
    st_meta["ecg_id"] = st_meta["record"].apply(lambda x: int(str(x).split("_")[0]))
    st_meta["rec_id"] = st_meta["ecg_id"].map(REC_OF)

    st_index = faiss.IndexFlatIP(st_emb.shape[1])
    st_index.add(st_emb)

    # ========================= QRS =========================
    qrs_emb = np.load(f"{QRS_BASE}/{MODE}/qrs_embeddings.npy").astype("float32")
    qrs_meta = pd.read_csv(f"{QRS_BASE}/{MODE}/qrs_metadata.csv")

    qrs_emb /= (np.linalg.norm(qrs_emb, axis=1, keepdims=True) + 1e-8)
    qrs_meta["ecg_id"] = qrs_meta["record"].apply(lambda x: int(str(x).split("_")[0]))
    qrs_meta["rec_id"] = qrs_meta["ecg_id"].map(REC_OF)

    qrs_index = faiss.IndexFlatIP(qrs_emb.shape[1])
    qrs_index.add(qrs_emb)
    
        # ========================= PR/AV =========================
    prav_emb = np.load(
        f"{PRAV_BASE}/{MODE}/pr_av_embeddings.npy"
    ).astype("float32")

    prav_meta = pd.read_csv(
        f"{PRAV_BASE}/{MODE}/pr_av_metadata.csv"
    )

    for g in PRAV_GROUPS:
        col = f"prob_{g}"
        if col in prav_meta.columns:
            prav_meta[col] = prav_meta[col].fillna(0.0)

    prav_emb /= (
        np.linalg.norm(prav_emb, axis=1, keepdims=True) + 1e-8
    )

    prav_meta["ecg_id"] = prav_meta["record"].apply(
        lambda x: int(str(x).split("_")[0])
    )
    prav_meta["rec_id"] = prav_meta["ecg_id"].map(REC_OF)

    prav_index = faiss.IndexFlatIP(prav_emb.shape[1])
    prav_index.add(prav_emb)

    st_protos, st_info = [], []
    qrs_protos, qrs_info = [], []
    prav_protos, prav_info = [], []

    st_id, qrs_id = 0, 0
    prav_id = 0
    # =====================================================
    # LOOP SUBCLASSES
    # =====================================================
    for s_idx, subclass in enumerate(SUBCLASSES):

        ecg_ids_all = [k for k, v in label_map.items() if v[s_idx] == 1]

        # 🔥 find valid superclasses for this subclass
        candidate_supers = subclass_to_superclasses(subclass)

        # fallback: if empty, allow all (robustness)
        if len(candidate_supers) == 0:
            candidate_supers = SUPERCLASSES

        for superclass in candidate_supers:

            # 🔥 filter ECGs by BOTH subclass AND superclass
            ecg_ids = [
                k for k in ecg_ids_all
                if k in label_map and superclass in [
                    scp_to_super.get(code)
                    for code in ptbxl.loc[
                        ptbxl.ecg_id == k,
                        "scp_codes"
                    ].values[0].keys()
                    if code in scp_to_super
                ]
            ]

            if len({REC_OF[k] for k in ecg_ids}) < MIN_SAMPLES:     # records (see --record_key)
                continue

            # ========================= ST =========================
            idx_st = st_meta.index[
                st_meta["ecg_id"].isin(ecg_ids)
            ].values

            if len(idx_st) >= MIN_SAMPLES:

                for direction in ["up", "down", "none", "uncertain"]:

                    meta_sub = st_meta.iloc[idx_st].copy()

                    if direction == "up":
                        weights_vec = st_meta["p_up"].values.astype("float32")
                        confident_mask = (meta_sub["label"] == "up") & (meta_sub["p_up"] >= 0.5)

                    elif direction == "down":
                        weights_vec = st_meta["p_down"].values.astype("float32")
                        confident_mask = (meta_sub["label"] == "down") & (meta_sub["p_down"] >= 0.5)

                    elif direction == "none":
                        weights_vec = st_meta["p_none"].values.astype("float32")
                        confident_mask = (meta_sub["label"] == "none") & (meta_sub["p_none"] >= 0.5)

                    else:  # "uncertain" — everything that didn't clear any confident threshold above
                        up_ok    = (meta_sub["label"] == "up")   & (meta_sub["p_up"]   >= 0.5)
                        down_ok  = (meta_sub["label"] == "down") & (meta_sub["p_down"] >= 0.5)
                        none_ok  = (meta_sub["label"] == "none") & (meta_sub["p_none"] >= 0.5)
                        confident_mask = np.logical_not(up_ok | down_ok | none_ok)
                        weights_vec = np.ones(len(st_meta), dtype="float32")  # no confidence signal to weight by

                    idx_group = idx_st[confident_mask.values]

                    if len(idx_group) < MIN_SAMPLES:
                        continue   # no fallback needed for "uncertain" — it should have plenty of samples

                    protos, infos = build_prototypes_unified(
                        st_emb,
                        st_meta,
                        st_index,
                        idx_group,
                        weights_vec=weights_vec
                    )

                    for p, inf in zip(protos, infos):

                        st_protos.append(p)

                        st_info.append({
                            "prototype_id": st_id,
                            "subclass": subclass,
                            "superclass": superclass,
                            "group": direction,
                            "level": "st",
                            **inf
                        })

                        st_id += 1

            else:

                print(
                    f"⚠️ Not enough ST samples "
                    f"for {subclass} in {superclass}"
                )

            # ========================= QRS =========================
            idx_qrs = qrs_meta.index[
                qrs_meta["ecg_id"].isin(ecg_ids)
            ].values

            if len(idx_qrs) >= MIN_SAMPLES:

                for morph in ["RBBB", "LBBB", "NARROW", "uncertain"]:

                    if morph == "RBBB":
                        weights_vec = qrs_meta["p_rbbb"].values.astype("float32")
                        confident_mask = weights_vec > 0.5
                    elif morph == "LBBB":
                        weights_vec = qrs_meta["p_lbbb"].values.astype("float32")
                        confident_mask = weights_vec > 0.5
                    elif morph == "NARROW":
                        weights_vec = qrs_meta["p_narrow"].values.astype("float32")
                        confident_mask = weights_vec > 0.5
                    else:  # "uncertain"
                        rbbb_ok = qrs_meta["p_rbbb"].values > 0.5
                        lbbb_ok = qrs_meta["p_lbbb"].values > 0.5
                        narrow_ok = qrs_meta["p_narrow"].values > 0.5
                        confident_mask = np.abs(rbbb_ok | lbbb_ok | narrow_ok)
                        weights_vec = np.ones(len(qrs_meta), dtype="float32")

                    mask_subclass = qrs_meta["ecg_id"].isin(ecg_ids)
                    idx_group = qrs_meta.index[confident_mask & mask_subclass].values

                    if len(idx_group) < MIN_SAMPLES:
                        continue
                    protos, infos = build_prototypes_unified(
                        qrs_emb,
                        qrs_meta,
                        qrs_index,
                        idx_group,
                        weights_vec=weights_vec
                    )

                    for p, inf in zip(protos, infos):

                        qrs_protos.append(p)

                        qrs_info.append({
                            "prototype_id": qrs_id,
                            "subclass": subclass,
                            "superclass": superclass,
                            "group": morph,
                            "level": "qrs",
                            **inf
                        })

                        qrs_id += 1

            else:

                print(
                    f"⚠️ Not enough QRS samples "
                    f"for {subclass} in {superclass}"
                )

            # ========================= PR/AV =========================
            idx_prav = prav_meta.index[
                prav_meta["ecg_id"].isin(ecg_ids)
            ].values
            #print(f"\n{subclass} in {superclass}: {len(idx_prav)} PR/AV samples")

            if len(idx_prav) >= MIN_SAMPLES:

                meta_sub = prav_meta.iloc[idx_prav]

                for group in PRAV_GROUPS:

                    if group == "unknown":

                        idx_group = idx_prav[
                            meta_sub["dominant_label"]
                            .str.lower()
                            .values == "unknown"
                        ]

                        weights_vec = np.ones(
                            len(prav_meta),
                            dtype="float32"
                        )

                    else:

                        prob_col = f"prob_{group}"

                        if prob_col not in prav_meta.columns:
                            continue

                        weights_vec = prav_meta[
                            prob_col
                        ].values.astype("float32")

                        idx_group = idx_prav[
                            meta_sub["dominant_label"]
                            .str.lower()
                            .values == group
                        ]

                        if len(idx_group) < MIN_SAMPLES:

                            idx_group = idx_prav[
                                weights_vec[idx_prav] > 0.5
                            ]

                        if len(idx_group) < MIN_SAMPLES:

                            idx_group = idx_prav[
                                weights_vec[idx_prav] > 0.3
                            ]

                    if len(idx_group) < MIN_SAMPLES:
                        continue

                    protos, infos = build_prototypes_unified(
                        prav_emb,
                        prav_meta,
                        prav_index,
                        idx_group,
                        weights_vec=weights_vec
                    )

                    for p, inf in zip(protos, infos):

                        prav_protos.append(p)

                        prav_info.append({
                            "prototype_id": prav_id,
                            "subclass": subclass,
                            "superclass": superclass,
                            "group": group,
                            "level": "prav",
                            **inf
                        })

                        prav_id += 1

            else:

                print(
                    f"⚠️ Not enough PR/AV samples "
                    f"for {subclass} in {superclass}"
                )

    if len(st_protos) == 0:
        continue

    if len(qrs_protos) == 0:
        continue

    st_protos = np.stack(st_protos).astype("float32")
    qrs_protos = np.stack(qrs_protos).astype("float32")
    if len(prav_protos) > 0:
        prav_protos = np.stack(prav_protos).astype("float32")

    check_group_collapse(qrs_protos, qrs_info)

    # =====================================================
    # 🔥 SINGLE SAVE FILE
    # =====================================================
    np.savez(
        f"{ST_BASE}/{MODE}/st_prototypes_hierarchical.npz",
        prototypes=st_protos,
        metadata=json.dumps(st_info)
    )

    np.savez(
        f"{QRS_BASE}/{MODE}/qrs_prototypes_hierarchical.npz",
        prototypes=qrs_protos,
        metadata=json.dumps(qrs_info)
    )

    if len(prav_protos) > 0:

        np.savez(
            f"{PRAV_BASE}/{MODE}/pr_av_prototypes_hierarchical.npz",
            prototypes=prav_protos,
            metadata=json.dumps(prav_info)
        )

    print("✅ Saved unified hierarchical prototypes")

print("\n🎉 DONE")