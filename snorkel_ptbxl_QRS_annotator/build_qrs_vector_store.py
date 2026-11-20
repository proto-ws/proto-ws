# =========================================================
# snorkel_ptbxl_QRS_annotator/build_qrs_vector_store.py
# =========================================================
import os
import sys
import numpy as np
import pandas as pd
import torch
import faiss
from tqdm import tqdm

# =========================================================
# PATH SETUP
# =========================================================
PROJECT_ROOT = os.environ.get("PROTO_ROOT", ".")
sys.path.insert(0, PROJECT_ROOT)

from snorkel_ptbxl_QRS_annotator.models.qrs_embedder import MultiLeadQRSEmbedder

# =========================================================
# CONFIG
# =========================================================
SIGNAL_FILE = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_dataset.npy"
META_FILE   = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv"

BASE_MODEL_DIR = "snorkel_ptbxl_QRS_annotator/outputs/embeddings"
BASE_OUT_DIR   = "snorkel_ptbxl_QRS_annotator/outputs/vector_store"

MODES = ["full", "no_mask", "mask_only"]

EMBED_DIM = 128
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_FOLDS = set(range(1, 9))

# =========================================================
# LOAD DATA (ONCE)
# =========================================================
print("📦 Loading QRS dataset")

signals_all = np.load(SIGNAL_FILE, mmap_mode="r")
meta = pd.read_csv(META_FILE)

assert len(signals_all) == len(meta)

print(f"   Total beats: {len(signals_all):,}")
print(f"   Signal shape: {signals_all.shape}")

# =========================================================
# TRAIN FILTER
# =========================================================
train_mask = meta.strat_fold.isin(TRAIN_FOLDS).values

signals_all = signals_all[train_mask]
meta = meta.iloc[train_mask].reset_index(drop=True)

print(f"   ➜ TRAIN beats before dedup: {len(signals_all):,}")

# =========================================================
# REC-LEAD DEDUP
# =========================================================
meta["rec_lead"] = meta.record.astype(str) + "_" + meta.lead.astype(str)

keep_idx = (
    meta.groupby("rec_lead", sort=False)
        .sample(n=1, random_state=0)
        .index
)

signals_all = signals_all[keep_idx]
meta = meta.iloc[keep_idx].reset_index(drop=True)

leads = torch.tensor(meta.lead.values, dtype=torch.long)

print(f"   ➜ TRAIN beats after rec_lead dedup: {len(signals_all):,}")

# =========================================================
# 🚀 LOOP OVER MODES
# =========================================================
for MODE in MODES:

    print(f"\n==============================")
    print(f"🚀 Building vector store: {MODE}")
    print(f"==============================")
    # =====================================================
    # SIGNAL SELECTION
    # =====================================================
    if MODE == "no_mask":
        signals = signals_all[:, :1, :]
    elif MODE == "mask_only":
        signals = signals_all[:, 1:, :]
    else:
        signals = signals_all[:, :4, :]

    MODEL_FILE = f"{BASE_MODEL_DIR}/qrs_embedder_{MODE}.pt"
    OUT_DIR    = f"{BASE_OUT_DIR}/{MODE}"

    os.makedirs(OUT_DIR, exist_ok=True)

    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("🧠 Loading trained QRS embedder")

    model = MultiLeadQRSEmbedder(embed_dim=EMBED_DIM, mode=MODE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    # =====================================================
    # COMPUTE EMBEDDINGS
    # =====================================================
    print("🚀 Computing TRAIN embeddings (shared space)")

    N = len(signals)
    embeddings = np.zeros((N, EMBED_DIM), dtype="float32")

    with torch.no_grad():
        for i in tqdm(range(0, N, BATCH_SIZE)):

            xb = torch.tensor(signals[i:i+BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            leadb = leads[i:i+BATCH_SIZE].to(DEVICE)

            z_shared, _, _, _ = model(xb, leadb)  # ✅ FIXED

            z = torch.nn.functional.normalize(z_shared, dim=1)
            embeddings[i:i+BATCH_SIZE] = z.cpu().numpy()

    # =====================================================
    # SANITY CHECK
    # =====================================================
    print("\n📊 Embedding sanity check")

    norms = np.linalg.norm(embeddings, axis=1)
    print(f"   mean norm: {norms.mean():.3f}")
    print(f"   std norm : {norms.std():.3f}")

    # =====================================================
    # FAISS INDEX
    # =====================================================
    print("📦 Building FAISS index")

    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    # =====================================================
    # SAVE (MODE-SPECIFIC)
    # =====================================================
    faiss.write_index(index, os.path.join(OUT_DIR, "qrs_index.faiss"))
    np.save(os.path.join(OUT_DIR, "qrs_embeddings.npy"), embeddings)
    meta.to_csv(os.path.join(OUT_DIR, "qrs_metadata.csv"), index=False)

    print("\n✅ Vector store ready")
    print(f"   Mode:       {MODE}")
    print(f"   Embeddings: {embeddings.shape}")
    print(f"   Metadata:   {meta.shape}")
