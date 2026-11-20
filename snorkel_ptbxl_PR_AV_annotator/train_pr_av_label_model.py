# snorkel_ptbxl_PR_AV_annotator/train_pr_av_label_model.py

import os
import glob
import inspect
import sys
import pickle
import numpy as np
import pandas as pd

from snorkel.labeling import PandasLFApplier
from snorkel.labeling import LFAnalysis
from snorkel.labeling.model import LabelModel

# =========================================================
# PATH SETUP
# =========================================================

current_dir = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)

parent_dir = os.path.dirname(current_dir)

sys.path.insert(0, parent_dir)

from annotators.pr_av_from_delineation import (
    PR_AV_LFS,
)

# =========================================================
# CONFIG
# =========================================================

OUT_ROOT = "snorkel_ptbxl_PR_AV_annotator/outputs"

BEAT_DIR = os.path.join(
    OUT_ROOT,
    "beat_level"
)

SEQUENCE_DIR = os.path.join(
    OUT_ROOT,
    "sequence_level"
)

CARDINALITY = 6
PR_LEADS = {0, 1, 5, 6, 8, 9, 10, 11}   # I, II, aVF, V1, V3, V4, V5, V6

ABSTAIN = -1

EPOCHS = 200
LR = 0.001

CLASS_NAMES = [

    "NORMAL",

    "FIRST_DEG_AVB",

    "WENCKEBACH",

    "MOBITZ_II",

    "HIGH_GRADE_BLOCK",

    "SHORT_PR",
]

# =========================================================
# LOAD DATA
# =========================================================

def load_dataset(folder):

    files = glob.glob(
        os.path.join(folder, "*.csv")
    )

    if len(files) == 0:

        print(f"⚠ No files found in {folder}")

        return None

    dfs = []

    for f in files:

        try:

            dfs.append(
                pd.read_csv(f)
            )

        except Exception as e:

            print(f"Failed loading {f}: {e}")

            continue

    if len(dfs) == 0:

        print("⚠ No readable CSVs.")

        return None

    df = pd.concat(
        dfs,
        ignore_index=True
    )

    print(
        f"Loaded {len(files)} files -> {df.shape}"
    )

    return df

# =========================================================
# TRAIN LABEL MODEL
# =========================================================
CLASS_BALANCE = [0.92, 0.05, 0.005, 0.005, 0.005, 0.015]  # order = CLASS_NAMES; rough placeholders

def train_label_model(L):

    label_model = LabelModel(
        cardinality=CARDINALITY,
        verbose=True
    )

    label_model.fit(
        L_train=L,
        #class_balance=CLASS_BALANCE,
        n_epochs=EPOCHS,
        lr=LR,
        log_freq=50
    )

    return label_model

# =========================================================
# SAVE OUTPUTS
# =========================================================

def save_outputs(
    df,
    probs,
    weak_labels,
    scale_name,
    label_model=None,
):

    # -----------------------------------------------------
    # SAVE MODEL
    # -----------------------------------------------------

    if label_model is not None:

        model_path = os.path.join(
            OUT_ROOT,
            f"label_model_{scale_name}.pkl"
        )

        with open(model_path, "wb") as f:

            pickle.dump(label_model, f)

        print(f"Saved model -> {model_path}")

    # -----------------------------------------------------
    # SAVE PROBABILITIES
    # -----------------------------------------------------

    prob_path = os.path.join(
        OUT_ROOT,
        f"prob_labels_{scale_name}.csv"
    )

    for i, name in enumerate(CLASS_NAMES):

        df[f"prob_{name.lower()}"] = probs[:, i]

    df["weak_label"] = weak_labels

    df.to_csv(
        prob_path,
        index=False
    )

    print(
        f"Saved probabilistic labels -> {prob_path}"
    )

    
FIRE_CONF = [0.90, 0.85, 0.50, 0.50, 0.50, 0.50]   # per-LF confidence when it fires (placeholders)
EPS = 0.05

def votes_to_probs(L):
    """LF j votes for class j. Soft labels from direct votes; no LabelModel."""
    n = L.shape[0]
    S = np.zeros((n, CARDINALITY))
    for j in range(L.shape[1]):
        rows = np.flatnonzero(L[:, j] != ABSTAIN)
        S[rows, L[rows, j]] += FIRE_CONF[j]

    voted = S.sum(axis=1) > 0
    probs = np.full((n, CARDINALITY), 1.0 / CARDINALITY)
    probs[voted] = (S[voted] + EPS) / (S[voted] + EPS).sum(axis=1, keepdims=True)

    weak = np.full(n, ABSTAIN)
    weak[voted] = S[voted].argmax(axis=1)
    top2 = np.sort(S, axis=1)[:, -2:]
    weak[voted & (top2[:, 0] == top2[:, 1])] = ABSTAIN     # exact ties between LFs
    return probs, weak

# =========================================================
# RUN SCALE
# =========================================================

def run_scale(scale_name, folder):

    print("\n=====================================")

    print("Processing scale:", scale_name)

    print("=====================================")

    df = load_dataset(folder)

    if df is None:

        return

    # =====================================================
    # SEQUENCE SCALE
    # =====================================================

    if scale_name == "sequence":

        # -------------------------------------------------
        # APPLY LABELING FUNCTIONS
        # -------------------------------------------------

        lfs = PR_AV_LFS["sequence_head"]

        applier = PandasLFApplier(
            lfs=lfs
        )

        L = applier.apply(df)
        
        L[~df["lead"].isin(PR_LEADS).to_numpy(), :] = ABSTAIN

        # -------------------------------------------------
        # LF ANALYSIS
        # -------------------------------------------------

        print("\nLF Summary:\n")

        lf_analysis = LFAnalysis(
            L=L,
            lfs=lfs
        )

        print(
            lf_analysis.lf_summary()
        )

        print("\nAggregate statistics:")

        print(
            f"  Coverage: "
            f"{lf_analysis.label_coverage():.3%}"
        )

        print(
            f"  Overlap:  "
            f"{lf_analysis.label_overlap():.3%}"
        )

        print(
            f"  Conflict: "
            f"{lf_analysis.label_conflict():.3%}"
        )

        # -------------------------------------------------
        # TRAIN LABEL MODEL
        # -------------------------------------------------

        probs, weak_labels = votes_to_probs(L)
        label_model = None

        # -------------------------------------------------
        # SAVE
        # -------------------------------------------------

        save_outputs(
            df=df,
            probs=probs,
            weak_labels=weak_labels,
            scale_name=scale_name,
            label_model=label_model,
        )

        return

    # =====================================================
    # BEAT SCALE
    # =====================================================

    if scale_name == "beat":

        print(
            "⚠ Beat-level LFs not configured yet."
        )

        return

# =========================================================
# MAIN
# =========================================================

def main():

    # -----------------------------------------------------
    # SEQUENCE LEVEL
    # -----------------------------------------------------

    run_scale(
        "sequence",
        SEQUENCE_DIR
    )

    # -----------------------------------------------------
    # OPTIONAL FUTURE
    # -----------------------------------------------------

    # run_scale(
    #     "beat",
    #     BEAT_DIR
    # )

    print(
        "\n✅ PR/AV label model training complete."
    )

# =========================================================
# ENTRY
# =========================================================

if __name__ == "__main__":

    main()
