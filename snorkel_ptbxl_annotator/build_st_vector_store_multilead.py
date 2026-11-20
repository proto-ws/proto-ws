# =========================================================
# build_st_vector_store_multilead.py  (MULTI-MODE, TRAIN ONLY)
# =========================================================
import os
import sys
import inspect
import argparse
import numpy as np
import pandas as pd
import torch
import faiss
import torch.nn.functional as F

# =========================================================
# PATH SETUP
# =========================================================
current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from models.st_embedder import MultiLeadSTEmbedder

# =========================================================
# CONFIG
# =========================================================
SIGNAL_FILE = "snorkel_ptbxl_annotator/outputs/st_episode_dataset.npy"
META_FILE   = "snorkel_ptbxl_annotator/outputs/st_episode_metadata.csv"

MODEL_BASE  = "snorkel_ptbxl_annotator/outputs/embeddings/st_embedder_multilead"

OUT_DIR = "snorkel_ptbxl_annotator/outputs/vector_store_multilead"

EMBED_DIM = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 512

TRAIN_FOLDS = set(range(1, 9))

# 🔥 MODES
ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only", help="noweak: run it alone")
MODES = [m.strip() for m in ap.parse_args().modes.split(",") if m.strip()]
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES

os.makedirs(OUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================
raw = np.load(SIGNAL_FILE)
meta = pd.read_csv(META_FILE)

# ---------------------------------------------------------
# TRAIN-ONLY FILTER
# ---------------------------------------------------------
train_mask = meta.strat_fold.isin(TRAIN_FOLDS).values

raw = raw[train_mask]
meta = meta[train_mask].reset_index(drop=True)

print(f"Using TRAIN ONLY: {len(meta):,} episodes")

# =========================================================
# BUILD SIGNAL TENSOR
# =========================================================
N, T = raw.shape

signals_all = np.zeros((N, 4, T), np.float32)
signals_all[:, 0, :] = raw

for i, r in meta.iterrows():

    st_start = int(r.episode_st_start_sample)
    st_end   = int(r.episode_st_end_sample)

    p_up   = r.p_up
    p_down = r.p_down
    p_none = r.p_none

    magnitude = (1.0 - p_none) * abs(p_up - p_down)

    signals_all[i, 1, st_start:st_end] = p_up
    signals_all[i, 2, st_start:st_end] = p_down
    signals_all[i, 3, st_start:st_end] = p_none

signals_all = torch.tensor(signals_all, dtype=torch.float32)
leads   = torch.tensor(meta.lead.values, dtype=torch.long)

# =========================================================
# LOOP OVER MODES
# =========================================================
for MODE in MODES:

    print("\n======================================")
    print(f"🔧 Building vector store for mode: {MODE}")
    print("======================================")
    
    # =====================================================
    # 🔥 MODE-SPECIFIC SIGNAL SELECTION
    # =====================================================
    if MODE in ("no_mask", "noweak"):            # noweak: ECG channel only, as no_mask
        signals = signals_all[:, :1, :]
    elif MODE == "mask_only":
        signals = signals_all[:, 1:, :]
    else:
        signals = signals_all[:, :, :]
    # -----------------------------------------------------
    # PATHS
    # -----------------------------------------------------
    MODEL_FILE = f"{MODEL_BASE}_{MODE}.pt"

    OUT_DIR_MODE = os.path.join(OUT_DIR, MODE)
    os.makedirs(OUT_DIR_MODE, exist_ok=True)

    # -----------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------
    model = MultiLeadSTEmbedder(EMBED_DIM, mode="no_mask" if MODE == "noweak" else MODE).to(DEVICE)

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Missing model: {MODEL_FILE}")

    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    # -----------------------------------------------------
    # EMBEDDING
    # -----------------------------------------------------
    embeddings = []

    with torch.no_grad():
        for i in range(0, len(signals), BATCH):

            xb = signals[i:i+BATCH].to(DEVICE)
            lb = leads[i:i+BATCH].to(DEVICE)

            z, _ = model(xb, lb)
            z = F.normalize(z, dim=1)

            embeddings.append(z.cpu().numpy())

    embeddings = np.vstack(embeddings).astype("float32")

    print("Embeddings shape:", embeddings.shape)

    # -----------------------------------------------------
    # SANITY CHECKS
    # -----------------------------------------------------
    unique_count = np.unique(embeddings, axis=0).shape[0]
    print(f"Unique embeddings: {unique_count} / {len(embeddings)}")

    assert len(meta) == embeddings.shape[0], "Metadata / embedding mismatch"

    # -----------------------------------------------------
    # FAISS INDEX (COSINE via INNER PRODUCT)
    # -----------------------------------------------------
    index = faiss.IndexFlatIP(EMBED_DIM)
    index.add(embeddings)

    # -----------------------------------------------------
    # SAVE EVERYTHING (MODE-SPECIFIC)
    # -----------------------------------------------------
    faiss.write_index(index, os.path.join(OUT_DIR_MODE, "st_index.faiss"))

    np.save(
        os.path.join(OUT_DIR_MODE, "st_embeddings.npy"),
        embeddings
    )

    meta.to_csv(
        os.path.join(OUT_DIR_MODE, "st_metadata.csv"),
        index=False
    )

    print(f"✅ Done: {MODE}")
    print(f"   Index size: {index.ntotal}")

# =========================================================
print("\n🎉 All vector stores built successfully.")