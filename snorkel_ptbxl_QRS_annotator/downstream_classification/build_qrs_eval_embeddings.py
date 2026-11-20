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

from snorkel_ptbxl_QRS_annotator.models.qrs_embedder import MultiLeadQRSEmbedder

# =========================================================
# CONFIG
# =========================================================
MODES = ["full", "no_mask", "mask_only"]

SIGNAL_FILE = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_dataset.npy"
META_FILE   = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv"

BASE_OUT_DIR = "snorkel_ptbxl_QRS_annotator/outputs/downstream_classification"

EMBED_DIM = 128
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VAL_FOLDS  = {9}
TEST_FOLDS = {10}

# =========================================================
# LOAD DATA
# =========================================================
signals_all = np.load(SIGNAL_FILE, mmap_mode="r")
meta = pd.read_csv(META_FILE)



# =========================================================
# FUNCTION
# =========================================================
def build_split(model, name, fold_set, out_dir, signals):

    print(f"\n🚀 Building {name.upper()} embeddings")

    mask = meta.strat_fold.isin(fold_set).values

    sig = signals[mask]
    meta_split = meta.iloc[mask].reset_index(drop=True)

    # dedup rec-lead
    meta_split["rec_lead"] = meta_split.record.astype(str) + "_" + meta_split.lead.astype(str)
    keep_idx = meta_split.groupby("rec_lead").sample(n=1, random_state=0).index

    sig = sig[keep_idx]
    meta_split = meta_split.iloc[keep_idx].reset_index(drop=True)

    leads = torch.tensor(meta_split.lead.values, dtype=torch.long)

    N = len(sig)
    emb = np.zeros((N, EMBED_DIM), dtype="float32")

    with torch.no_grad():
        for i in tqdm(range(0, N, BATCH_SIZE)):

            xb = torch.tensor(sig[i:i+BATCH_SIZE], dtype=torch.float32, device=DEVICE)
            lb = leads[i:i+BATCH_SIZE].to(DEVICE)

            z = model(xb, lb)[0]
            z = torch.nn.functional.normalize(z, dim=1)

            emb[i:i+BATCH_SIZE] = z.cpu().numpy()

    np.save(f"{out_dir}/{name}_qrs_embeddings.npy", emb)
    meta_split.to_csv(f"{out_dir}/{name}_qrs_metadata.csv", index=False)

    print(f"✅ {name} saved: {emb.shape}")

# =========================================================
# RUN ALL MODES
# =========================================================
for mode in MODES:

    print(f"\n==============================")
    print(f"🚀 MODE: {mode}")
    print(f"==============================")
    # =====================================================
    # SIGNAL SELECTION
    # =====================================================
    if mode == "no_mask":
        signals = signals_all[:, :1, :]
    elif mode == "mask_only":
        signals = signals_all[:, 1:, :]
    else:
        signals = signals_all[:, :4, :]

    MODEL_FILE = f"snorkel_ptbxl_QRS_annotator/outputs/embeddings/qrs_embedder_{mode}.pt"
    OUT_DIR = f"{BASE_OUT_DIR}/{mode}"

    os.makedirs(OUT_DIR, exist_ok=True)

    model = MultiLeadQRSEmbedder(embed_dim=EMBED_DIM, mode=mode).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    build_split(model, "val", VAL_FOLDS, OUT_DIR, signals)
    build_split(model, "test", TEST_FOLDS, OUT_DIR, signals)