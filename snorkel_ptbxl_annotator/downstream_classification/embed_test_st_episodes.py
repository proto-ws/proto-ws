# =========================================================
# embed_test_st_episodes.py (MULTI-MODE)
# =========================================================
import os
import sys
import inspect
import argparse
import numpy as np
import pandas as pd
import torch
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
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SIGNAL_FILE = "snorkel_ptbxl_annotator/outputs/st_episode_dataset.npy"
META_FILE   = "snorkel_ptbxl_annotator/outputs/st_episode_metadata.csv"

MODEL_BASE  = "snorkel_ptbxl_annotator/outputs/embeddings/st_embedder_multilead"

OUT_BASE = "snorkel_ptbxl_annotator/outputs/downstream_classification"

VAL_FOLD  = 9
TEST_FOLD = 10
BATCH = 512

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only", help="noweak: run it alone")
MODES = [m.strip() for m in ap.parse_args().modes.split(",") if m.strip()]
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES

# =========================================================
# LOAD DATA
# =========================================================
raw  = np.load(SIGNAL_FILE)
meta = pd.read_csv(META_FILE)

# =========================================================
# PROCESS PER MODE
# =========================================================
for MODE in MODES:

    print("\n======================================")
    print(f"🚀 Embedding test data for mode: {MODE}")
    print("======================================")
    MODEL_FILE = f"{MODEL_BASE}_{MODE}.pt"
    OUT_DIR = os.path.join(OUT_BASE, MODE)
    os.makedirs(OUT_DIR, exist_ok=True)

    # -----------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------
    model = MultiLeadSTEmbedder(128, mode="no_mask" if MODE == "noweak" else MODE).to(DEVICE)   # noweak: no_mask architecture
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()

    # -----------------------------------------------------
    # SPLITS
    # -----------------------------------------------------
    splits = {
        "val":  meta.strat_fold == VAL_FOLD,
        "test": meta.strat_fold == TEST_FOLD
    }

    for split, mask in splits.items():
        if mask.sum() == 0:
            print(f"⚠️ {MODE} | {split}: no samples, skipped")
            continue

        print(f"\n🔎 {MODE} | {split}")

        meta_split = meta[mask].reset_index(drop=True)
        raw_split  = raw[mask.values]

        N, T = raw_split.shape

        signals = np.zeros((N,4,T),np.float32)
        signals[:,0] = raw_split

        for i,r in meta_split.iterrows():

            p_up   = r.p_up
            p_down = r.p_down
            p_none = r.p_none

            st0 = int(r.episode_st_start_sample)
            st1 = int(r.episode_st_end_sample)

            signals[i,1,st0:st1] = p_up
            signals[i,2,st0:st1] = p_down
            signals[i,3,st0:st1] = p_none

        signals = torch.tensor(signals, dtype=torch.float32)
        leads   = torch.tensor(meta_split.lead.values)
        if MODE in ("no_mask", "noweak"):        # noweak: ECG channel only, as no_mask
            signals = signals[:, :1, :]
        elif MODE == "mask_only":
            signals = signals[:, 1:, :]
        else:
            signals = signals[:, :, :]
        embeddings = []

        with torch.no_grad():
            for i in range(0, N, BATCH):

                xb = signals[i:i+BATCH].to(DEVICE)
                lb = leads[i:i+BATCH].to(DEVICE)

                z,_ = model(xb,lb)
                z = F.normalize(z,dim=1)

                embeddings.append(z.cpu().numpy())

        embeddings = np.vstack(embeddings)

        np.save(f"{OUT_DIR}/{split}_embeddings.npy", embeddings)
        meta_split.to_csv(f"{OUT_DIR}/{split}_metadata.csv", index=False)

        print(f"✅ Saved {MODE} | {split}")

print("\n🎉 All embeddings generated.")