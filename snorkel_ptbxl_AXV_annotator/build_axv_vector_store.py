# =========================================================
# snorkel_ptbxl_AXV_annotator/build_axv_vector_store.py
# =========================================================
# AXV vector store (training folds) -- same as snorkel_ptbxl_QRS_annotator/build_qrs_vector_store.py,
# with one difference in the de-duplication:
#   QRS keeps one random beat per (record, lead). An AXV beat already contains all 12 leads, so the
#   analogue is ONE beat per record -- the most typical one (highest correlation with the record's
#   median beat, `morph_corr` from the annotator) instead of a random one. Label-free, deterministic.
#
# Run from the project root, after train_axv_embedder.py:
#   python snorkel_ptbxl_AXV_annotator/build_axv_vector_store.py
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

from snorkel_ptbxl_AXV_annotator.models.axv_embedder import AXVEmbedder, N_LEADS   # noqa: E402

# =========================================================
# CONFIG
# =========================================================
SIGNAL_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_dataset.npy"
META_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_metadata.csv"

BASE_MODEL_DIR = "snorkel_ptbxl_AXV_annotator/outputs/embeddings"
BASE_OUT_DIR = "snorkel_ptbxl_AXV_annotator/outputs/vector_store"

MODES = ["full", "no_mask", "mask_only"]

EMBED_DIM = 128
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_FOLDS = set(range(1, 9))


def one_beat_per_record(meta):
    """Row positions of the most typical beat of every record (ties -> first beat)."""
    return np.sort(meta.groupby("record", sort=False).morph_corr.idxmax().to_numpy())


def select_channels(signals, mode):
    if mode == "no_mask":
        return signals[:, :N_LEADS, :]
    if mode == "mask_only":
        return signals[:, N_LEADS:, :]
    return signals


# =========================================================
# LOAD DATA (ONCE)
# =========================================================
print("📦 Loading AXV dataset")
signals_mm = np.load(SIGNAL_FILE, mmap_mode="r")
meta = pd.read_csv(META_FILE)
assert len(signals_mm) == len(meta)
print(f"   Total beats: {len(signals_mm):,}")
print(f"   Signal shape: {signals_mm.shape}")

# =========================================================
# TRAIN FILTER + ONE BEAT PER RECORD
# =========================================================
train_pos = np.where(meta.strat_fold.isin(TRAIN_FOLDS).values)[0]
meta = meta.iloc[train_pos].reset_index(drop=True)
print(f"   ➜ TRAIN beats before dedup: {len(meta):,}")

keep = one_beat_per_record(meta)
signals_all = np.asarray(signals_mm[train_pos[keep]], dtype=np.float32)
meta = meta.iloc[keep].reset_index(drop=True)
print(f"   ➜ TRAIN beats after record dedup: {len(meta):,} (one per record)")

# =========================================================
# 🚀 LOOP OVER MODES
# =========================================================
for MODE in MODES:
    print("\n==============================")
    print(f"🚀 Building vector store: {MODE}")
    print("==============================")
    signals = select_channels(signals_all, MODE)

    MODEL_FILE = f"{BASE_MODEL_DIR}/axv_embedder_{MODE}.pt"
    OUT_DIR = f"{BASE_OUT_DIR}/{MODE}"
    os.makedirs(OUT_DIR, exist_ok=True)

    print("🧠 Loading trained AXV embedder")
    model = AXVEmbedder(embed_dim=EMBED_DIM, mode=MODE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    print("🚀 Computing TRAIN embeddings (shared space)")
    N = len(signals)
    embeddings = np.zeros((N, EMBED_DIM), dtype="float32")
    with torch.no_grad():
        for i in tqdm(range(0, N, BATCH_SIZE)):
            xb = torch.tensor(signals[i:i + BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            z_shared = model(xb)[0]
            embeddings[i:i + BATCH_SIZE] = torch.nn.functional.normalize(z_shared, dim=1).cpu().numpy()

    print("\n📊 Embedding sanity check")
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"   mean norm: {norms.mean():.3f}")
    print(f"   std norm : {norms.std():.3f}")

    print("📦 Building FAISS index")
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(OUT_DIR, "axv_index.faiss"))
    np.save(os.path.join(OUT_DIR, "axv_embeddings.npy"), embeddings)
    meta.to_csv(os.path.join(OUT_DIR, "axv_metadata.csv"), index=False)

    print("\n✅ Vector store ready")
    print(f"   Mode:       {MODE}")
    print(f"   Embeddings: {embeddings.shape}")
    print(f"   Metadata:   {meta.shape}")