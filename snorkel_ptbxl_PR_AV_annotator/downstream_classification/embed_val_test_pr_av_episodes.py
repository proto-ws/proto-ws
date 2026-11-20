# =========================================================
# build_pr_av_val_test_embeddings.py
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
# ROOT PATH
# =========================================================

PROJECT_ROOT = os.environ.get(
    "PROTO_ROOT",
    os.environ.get("PROTO_ROOT", ".")
)

def root_path(rel_path):

    return os.path.join(
        PROJECT_ROOT,
        rel_path
    )

# =========================================================
# CONFIG
# =========================================================

SIGNAL_FILE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_dataset.npy"
)

META_FILE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_metadata.csv"
)

MODEL_BASE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/embeddings/"
    "pr_av_rhythm_embedder"
)

OUT_BASE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/downstream_classification"
)

EMBED_DIM = 128

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

BATCH_SIZE = 512

VAL_FOLD = 9
TEST_FOLD = 10

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="full,no_mask,mask_only", help="noweak: run it alone")
MODES = [m.strip() for m in ap.parse_args().modes.split(",") if m.strip()]
assert set(MODES) <= {"full", "no_mask", "mask_only", "noweak"}, MODES

os.makedirs(
    OUT_BASE,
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

# 🔴 ADD THIS EXACTLY HERE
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

print(
    "Metadata shape:",
    meta.shape
)

# =========================================================
# LOOP MODES
# =========================================================

for MODE in MODES:

    print("\n================================")
    print(f"🔧 MODE: {MODE}")
    print("================================")

    # -----------------------------------------------------
    # MODE-SPECIFIC INPUTS
    # -----------------------------------------------------

    if MODE in ("no_mask", "noweak"):            # noweak: ECG channel only, as no_mask

        signals_mode = signals_all[:, :1, :]
        meta_mode = meta.copy()

    elif MODE == "mask_only":

        signals_mode = signals_all[:, 1:, :]

        # 🔴 REMOVE EMPTY MASK SAMPLES
        keep_global = signals_mode.sum(axis=(1, 2)) > 0

        print(f"Mask-only filtering: {keep_global.sum():,} / {len(keep_global):,}")

        signals_mode = signals_mode[keep_global]
        meta_mode = meta.loc[keep_global].reset_index(drop=True)

    else:

        signals_mode = signals_all
        meta_mode = meta.copy()

    # -----------------------------------------------------
    # PATHS
    # -----------------------------------------------------

    MODEL_FILE = (
        f"{MODEL_BASE}_{MODE}.pt"
    )

    OUT_DIR = os.path.join(
        OUT_BASE,
        MODE
    )

    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )

    # -----------------------------------------------------
    # LOAD MODEL
    # -----------------------------------------------------

    print(
        f"📥 Loading model: "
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

    # 👇 ADD THIS BLOCK RIGHT HERE
    # =====================================================
    # SPLITS (mode-specific!)
    # =====================================================

    splits = {

        "val": (
            meta_mode.strat_fold == VAL_FOLD
        ).values,

        "test": (
            meta_mode.strat_fold == TEST_FOLD
        ).values,
    }

    # =====================================================
    # LOOP SPLITS
    # =====================================================

    for split_name, split_mask in splits.items():
        if split_mask.sum() == 0:
            print(f"⚠️ {split_name}: no samples, skipped")
            continue

        print("\n--------------------------------")
        print(f"📂 Split: {split_name}")
        print("--------------------------------")

        # -------------------------------------------------
        # FILTER SPLIT
        # -------------------------------------------------

        signals_split = signals_mode[
            split_mask
        ]

        meta_split = (
            meta_mode.loc[split_mask]
            .reset_index(drop=True)
        )

        print(
            f"Samples: "
            f"{len(meta_split):,}"
        )

        # -------------------------------------------------
        # LEADS
        # -------------------------------------------------

        leads = torch.tensor(

            meta_split.lead.values,

            dtype=torch.long
        )

        # -------------------------------------------------
        # SIGNALS
        # -------------------------------------------------

        signals_tensor = torch.tensor(

            signals_split,

            dtype=torch.float32
        )

        # -------------------------------------------------
        # EMBEDDINGS
        # -------------------------------------------------

        embeddings = []

        with torch.no_grad():

            for i in range(
                0,
                len(signals_tensor),
                BATCH_SIZE
            ):

                xb = signals_tensor[
                    i:i+BATCH_SIZE
                ].to(DEVICE)

                lb = leads[
                    i:i+BATCH_SIZE
                ].to(DEVICE)

                z, _ = model(
                    xb,
                    lb
                )
                if torch.isnan(z).any():
                    print("❌ NaNs detected in raw embeddings BEFORE normalization")
                    print("Batch index:", i)
                    print("Input stats:", xb.min().item(), xb.max().item())
                    raise RuntimeError("NaNs in model output")

                z = z / (z.norm(dim=1, keepdim=True) + 1e-8)

                embeddings.append(
                    z.cpu().numpy()
                )

        embeddings = np.vstack(
            embeddings
        ).astype("float32")

        # -------------------------------------------------
        # SANITY CHECKS
        # -------------------------------------------------

        print(
            "Embeddings shape:",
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

        assert (
            len(meta_split)
            == len(embeddings)
        )

        assert not np.isnan(
            embeddings
        ).any()

        # -------------------------------------------------
        # SAVE
        # -------------------------------------------------

        np.save(

            os.path.join(
                OUT_DIR,
                f"{split_name}_pr_av_embeddings.npy"
            ),

            embeddings
        )

        meta_split.to_csv(

            os.path.join(
                OUT_DIR,
                f"{split_name}_pr_av_metadata.csv"
            ),

            index=False
        )

        print(
            f"✅ Saved: "
            f"{MODE} | {split_name}"
        )

# =========================================================
# DONE
# =========================================================

print(
    "\n🎉 PR/AV val/test embeddings complete."
)