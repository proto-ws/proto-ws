# =========================================================
# snorkel_ptbxl_AXV_annotator/build_axv_downstream_embeddings.py
# =========================================================
# AXV val/test embeddings (folds 9 / 10) -- same as the QRS val/test embedding script, with the same
# de-duplication as build_axv_vector_store.py: one beat per record, the most typical one
# (highest `morph_corr`), instead of one random beat per (record, lead).
#
# Output: snorkel_ptbxl_AXV_annotator/outputs/downstream_classification/<mode>/{val,test}_axv_embeddings.npy
#                                                                            {val,test}_axv_metadata.csv
# Run from the project root, after train_axv_embedder.py:
#   python snorkel_ptbxl_AXV_annotator/build_axv_downstream_embeddings.py
import os
import sys
import numpy as np
import pandas as pd
import torch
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
MODES = ["full", "no_mask", "mask_only"]

SIGNAL_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_dataset.npy"
META_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_metadata.csv"

BASE_OUT_DIR = "snorkel_ptbxl_AXV_annotator/outputs/downstream_classification"

EMBED_DIM = 128
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VAL_FOLDS = {9}
TEST_FOLDS = {10}

# =========================================================
# LOAD DATA
# =========================================================
signals_mm = np.load(SIGNAL_FILE, mmap_mode="r")
meta = pd.read_csv(META_FILE)
assert len(signals_mm) == len(meta)


def split_beats(fold_set):
    """One beat per record (the most typical one) of the given folds: (signals, metadata)."""
    pos = np.where(meta.strat_fold.isin(fold_set).values)[0]
    m = meta.iloc[pos].reset_index(drop=True)
    keep = np.sort(m.groupby("record", sort=False).morph_corr.idxmax().to_numpy())
    return np.asarray(signals_mm[pos[keep]], dtype=np.float32), m.iloc[keep].reset_index(drop=True)


SPLITS = {name: split_beats(folds) for name, folds in [("val", VAL_FOLDS), ("test", TEST_FOLDS)]}
for name, (s, m) in SPLITS.items():
    print(f"{name}: {len(m):,} records (one beat each), signals {s.shape}")


def select_channels(signals, mode):
    if mode == "no_mask":
        return signals[:, :N_LEADS, :]
    if mode == "mask_only":
        return signals[:, N_LEADS:, :]
    return signals


# =========================================================
# FUNCTION
# =========================================================
def build_split(model, name, mode, out_dir):
    print(f"\n🚀 Building {name.upper()} embeddings")
    sig_all, meta_split = SPLITS[name]
    sig = select_channels(sig_all, mode)

    N = len(sig)
    emb = np.zeros((N, EMBED_DIM), dtype="float32")
    with torch.no_grad():
        for i in tqdm(range(0, N, BATCH_SIZE)):
            xb = torch.tensor(sig[i:i + BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            z = model(xb)[0]
            emb[i:i + BATCH_SIZE] = torch.nn.functional.normalize(z, dim=1).cpu().numpy()

    np.save(f"{out_dir}/{name}_axv_embeddings.npy", emb)
    meta_split.to_csv(f"{out_dir}/{name}_axv_metadata.csv", index=False)
    print(f"✅ {name} saved: {emb.shape}")


# =========================================================
# RUN ALL MODES
# =========================================================
for mode in MODES:
    print("\n==============================")
    print(f"🚀 MODE: {mode}")
    print("==============================")

    MODEL_FILE = f"snorkel_ptbxl_AXV_annotator/outputs/embeddings/axv_embedder_{mode}.pt"
    OUT_DIR = f"{BASE_OUT_DIR}/{mode}"
    os.makedirs(OUT_DIR, exist_ok=True)

    model = AXVEmbedder(embed_dim=EMBED_DIM, mode=mode).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    build_split(model, "val", mode, OUT_DIR)
    build_split(model, "test", mode, OUT_DIR)