# =========================================================
# build_pr_av_vector_store.py
# =========================================================

import os
import sys
import inspect
import argparse

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

import faiss

# =========================================================
# PATH SETUP
# =========================================================

current_dir = os.path.dirname(
    os.path.abspath(
        inspect.getfile(inspect.currentframe())
    )
)

parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from models.pr_av_rhythm_embedder import (
    PRAVRhythmEncoder
)

# =========================================================
# CONFIG
# =========================================================

SIGNAL_FILE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_dataset.npy"
)

META_FILE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_metadata.csv"
)

MODEL_BASE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/embeddings/"
    "pr_av_rhythm_embedder"
)

OUT_DIR = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/vector_store"
)

EMBED_DIM = 128

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 512

TRAIN_FOLDS = set(range(1, 9))

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only", help="noweak: run it alone")
MODES = [m.strip() for m in ap.parse_args().modes.split(",") if m.strip()]
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES

os.makedirs(
    OUT_DIR,
    exist_ok=True
)

# =========================================================
# LOAD DATA
# =========================================================

print("📦 Loading dataset")

signals_all = np.load(
    SIGNAL_FILE,
    mmap_mode="r"
)
# 🔴 CRITICAL: remove NaNs (same as training)
signals_all = np.nan_to_num(
    signals_all,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)
meta = pd.read_csv(
    META_FILE
)

print(
    "Signals shape:",
    signals_all.shape
)

# =========================================================
# TRAIN ONLY
# =========================================================

train_mask = meta.strat_fold.isin(
    TRAIN_FOLDS
).values

signals_all = signals_all[
    train_mask
]

meta = (
    meta.loc[train_mask]
    .reset_index(drop=True)
)

print(
    f"Using TRAIN ONLY: "
    f"{len(meta):,} samples"
)

# =========================================================
# LEADS
# =========================================================

leads = torch.tensor(

    meta.lead.values,

    dtype=torch.long
)

# =========================================================
# LOOP MODES
# =========================================================

for MODE in MODES:

    print("\n================================")
    print(f"🔧 Building mode: {MODE}")
    print("================================")
 
        # 🔴 CREATE MODE-LOCAL COPIES (CRITICAL)
    leads_mode = leads.clone()
    meta_mode = meta.copy()

    # -----------------------------------------------------
    # MODE-SPECIFIC INPUTS
    # -----------------------------------------------------

    if MODE in ("no_mask", "noweak"):            # noweak: ECG channel only, as no_mask

        signals = signals_all[:, :1, :]

    elif MODE == "mask_only":

        signals = signals_all[:, 1:, :]

        # 🔴 FILTER EMPTY MASK SAMPLES
        keep = signals.sum(axis=(1, 2)) > 0

        print(f"Mask-only filtering: keeping {keep.sum():,} / {len(keep):,}")

        signals = signals[keep]
        leads_mode = leads_mode[keep]
        meta_mode = meta_mode.loc[keep].reset_index(drop=True)

    else:

        signals = signals_all

    signals = torch.tensor(
        signals,
        dtype=torch.float32
    )
    if not torch.isfinite(signals).all():
        print("⚠️ Found non-finite values in signals — fixing")
        signals = torch.nan_to_num(signals)

    # -----------------------------------------------------
    # PATHS
    # -----------------------------------------------------

    MODEL_FILE = (
        f"{MODEL_BASE}_{MODE}.pt"
    )

    MODE_DIR = os.path.join(
        OUT_DIR,
        MODE
    )

    os.makedirs(
        MODE_DIR,
        exist_ok=True
    )

    # -----------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------

    print(
        f"Loading model: "
        f"{MODEL_FILE}"
    )

    model = PRAVRhythmEncoder(

        embed_dim=EMBED_DIM,

        proj_dim=EMBED_DIM,

        mode="no_mask" if MODE == "noweak" else MODE    # same architecture as no_mask
    ).to(DEVICE)

    if not os.path.exists(
        MODEL_FILE
    ):
        raise FileNotFoundError(
            MODEL_FILE
        )

    model.load_state_dict(

        torch.load(
            MODEL_FILE,
            map_location=DEVICE
        )
    )

    model.eval()

    # -----------------------------------------------------
    # EMBEDDINGS
    # -----------------------------------------------------

    embeddings = []

    with torch.no_grad():

        for i in range(
            0,
            len(signals),
            BATCH_SIZE
        ):

            xb = signals[
                i:i+BATCH_SIZE
            ].to(DEVICE)

            lb = leads_mode[
                i:i+BATCH_SIZE
            ].to(DEVICE)

            z, _ = model(
                xb,
                lb
            )
            z = F.normalize(
                z,
                dim=1
            )

            embeddings.append(
                z.cpu().numpy()
            )

    embeddings = np.vstack(
        embeddings
    ).astype("float32")

    # -----------------------------------------------------
    # SANITY
    # -----------------------------------------------------

    print(
        "Embeddings:",
        embeddings.shape
    )

    unique_count = np.unique(
        embeddings,
        axis=0
    ).shape[0]

    print(
        f"Unique embeddings: "
        f"{unique_count:,} / "
        f"{len(embeddings):,}"
    )

    assert len(meta_mode) == len(embeddings)

    # -----------------------------------------------------
    # FAISS
    # -----------------------------------------------------

    index = faiss.IndexFlatIP(
        EMBED_DIM
    )

    index.add(
        embeddings
    )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    faiss.write_index(

        index,

        os.path.join(
            MODE_DIR,
            "pr_av_index.faiss"
        )
    )

    np.save(

        os.path.join(
            MODE_DIR,
            "pr_av_embeddings.npy"
        ),

        embeddings
    )

    meta_mode.to_csv(

        os.path.join(
            MODE_DIR,
            "pr_av_metadata.csv"
        ),

        index=False
    )

    print(
        f"✅ Done: {MODE}"
    )

    print(
        f"Index size: "
        f"{index.ntotal:,}"
    )

# =========================================================
# DONE
# =========================================================

print(
    "\n🎉 All PR/AV vector stores built."
)