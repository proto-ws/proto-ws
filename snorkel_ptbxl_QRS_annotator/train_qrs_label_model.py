# snorkel_ptbxl_QRS_annotator/train_qrs_label_model.py
#
# =========================================================
# TRAIN SNORKEL LABEL MODELS FOR QRS TASKS
# =========================================================
#
# LEVEL-2 COMPATIBLE VERSION
#
# The runner now provides ECG-level weak labels/confidence:
#
#   ecg_wide_label
#   ecg_wide_confidence
#   ecg_rbbb_label
#   ecg_rbbb_confidence
#   ecg_lbbb_label
#   ecg_lbbb_confidence
#
# These are preserved.
#
# The existing Snorkel LabelModel outputs remain:
#
#   p_wide
#   p_not_wide
#   p_rbbb
#   p_not_rbbb
#   p_lbbb
#   p_not_lbbb
#
# Therefore existing downstream code does not break.
# =========================================================

import os
import glob
import numpy as np
import pandas as pd
import random

from snorkel.labeling.model import LabelModel
from snorkel.labeling import LFAnalysis


SEED = 42

np.random.seed(SEED)
random.seed(SEED)


# =========================================================
# CONFIG
# =========================================================

IN_DIR = (
    "snorkel_ptbxl_QRS_annotator/"
    "outputs/beat_level"
)

OUT_CSV = (
    "snorkel_ptbxl_QRS_annotator/"
    "outputs/qrs_beat_probabilities.csv"
)

ABSTAIN = -1

CARDINALITY = 2

N_EPOCHS = 500
LR = 0.001

MIN_LABELED_BEATS = 1000

MIN_POS_FRAC = 0.01
MAX_POS_FRAC = 0.99


# =========================================================
# LOAD DATA
# =========================================================

csv_files = sorted(
    glob.glob(
        os.path.join(
            IN_DIR,
            "*.csv"
        )
    )
)

if not csv_files:
    raise RuntimeError(
        f"No CSV files found in {IN_DIR}"
    )


dfs = []

for f in csv_files:

    try:

        dfs.append(
            pd.read_csv(f)
        )

    except Exception as e:

        print(
            f"⚠️ Skipping {f}: {e}"
        )


if not dfs:
    raise RuntimeError(
        "No readable CSV files found."
    )


df = pd.concat(
    dfs,
    ignore_index=True
)


print(
    f"🔎 Loaded "
    f"{len(df):,} beats "
    f"from {len(dfs)} files"
)


# =========================================================
# CHECK LEVEL-2 COLUMNS
# =========================================================

LEVEL2_COLUMNS = [

    "ecg_wide_label",
    "ecg_wide_confidence",

    "ecg_rbbb_label",
    "ecg_rbbb_confidence",

    "ecg_lbbb_label",
    "ecg_lbbb_confidence",
]


print(
    "\n🔎 Level-2 ECG supervision"
)

for col in LEVEL2_COLUMNS:

    if col in df.columns:

        n_valid = (
            df[col]
            .notna()
            .sum()
        )

        print(
            f"   {col:25s} "
            f"{n_valid:,}/{len(df):,}"
        )

    else:

        print(
            f"   ⚠️ Missing: {col}"
        )


# =========================================================
# TASK DEFINITIONS
# =========================================================

QRS_TASKS = {

    "wide": [

        "lf_wide_definite",
        "lf_wide_soft",

        "lf_narrow_definite",
        "lf_narrow_strict",
        "lf_very_narrow_clean",
    ],

    "rbbb": [

        "lf_rbbb_v1_pattern",
        "lf_rbbb_v1_terminal_r",
        "lf_rbbb_lateral_s",

        "lf_not_rbbb_narrow_clean",
        "lf_not_rbbb_lbbb_pattern",
    ],

    "lbbb": [

        "lf_lbbb_v1_qs_strict",
        "lf_lbbb_v6_monophasic_r",
        "lf_lbbb_lateral_smooth",
        "lf_lbbb_delayed_rs_strict",

        "lf_not_lbbb_narrow",
        "lf_not_lbbb_rbbb_pattern",
        "lf_not_lbbb_fragmented",
        "lf_not_lbbb_v1_positive",

        "lf_lbbb_asymmetry_strict",
        "lf_lbbb_asymmetry_soft",
        "lf_not_lbbb_symmetric",

        # intentionally unchanged:
        # "lf_lbbb_v1_negative_wide",
        # "lf_lbbb_lateral_positive_wide",
        # "lf_not_lbbb_low_amplitude",
        # "lf_not_lbbb_short_rs",
    ],
}


# =========================================================
# OUTPUT COPY
# =========================================================

outputs = df.copy(
    deep=True
)


# =========================================================
# TRAIN LABEL MODEL PER TASK
# =========================================================

for task, lf_cols in QRS_TASKS.items():

    print(
        "\n================================================="
    )

    print(
        f" TASK: {task}"
    )

    print(
        "================================================="
    )


    # -----------------------------------------------------
    # CHECK LF COLUMNS
    # -----------------------------------------------------

    missing = [
        c
        for c in lf_cols
        if c not in df.columns
    ]

    if missing:

        print(
            f"⚠️ Missing LF columns: "
            f"{missing}"
        )

        continue


    # -----------------------------------------------------
    # BUILD LF MATRIX
    # -----------------------------------------------------

    L = df[lf_cols].values


    # -----------------------------------------------------
    # LF ANALYSIS
    # -----------------------------------------------------

    print(
        LFAnalysis(L).lf_summary()
    )


    # -----------------------------------------------------
    # KEEP BEATS WITH AT LEAST ONE VOTE
    # -----------------------------------------------------

    mask = (
        L != ABSTAIN
    ).any(axis=1)

    L_train = L[mask]


    n = len(L_train)


    if n < MIN_LABELED_BEATS:

        print(
            f"⚠️ Too few labeled beats "
            f"({n}) — skipping"
        )

        continue


    # -----------------------------------------------------
    # CLASS BALANCE
    # -----------------------------------------------------

    usable = (
        L_train != ABSTAIN
    )

    total_usable = usable.sum()

    if total_usable == 0:

        print(
            "⚠️ No usable LF votes — skipping"
        )

        continue


    pos_rate = (
        (L_train == 1).sum()
        /
        total_usable
    )


    pos_frac = (
        (L_train == 1)
        .any(axis=1)
        .mean()
    )

    neg_frac = (
        (L_train == 0)
        .any(axis=1)
        .mean()
    )


    print(
        f"🧠 Training LabelModel"
    )

    print(
        f"   labeled beats: "
        f"{n:,}"
    )

    print(
        f"   positive frac: "
        f"{pos_frac:.3f}"
    )

    print(
        f"   negative frac: "
        f"{neg_frac:.3f}"
    )


    if not (
        MIN_POS_FRAC
        <
        pos_frac
        <
        MAX_POS_FRAC
    ):

        print(
            "⚠️ Degenerate supervision "
            "— skipping"
        )

        continue


    # -----------------------------------------------------
    # TRAIN LABEL MODEL
    # -----------------------------------------------------

    lm = LabelModel(
        cardinality=CARDINALITY,
        verbose=False
    )


    lm.fit(

        L_train,

        n_epochs=N_EPOCHS,

        class_balance=[
            1 - pos_rate,
            pos_rate,
        ],

        lr=LR,

        seed=SEED,

        log_freq=200,
    )


    # -----------------------------------------------------
    # PREDICT BEAT-LEVEL PROBABILITIES
    # -----------------------------------------------------

    probs = lm.predict_proba(L)


    # -----------------------------------------------------
    # PRESERVE EXISTING OUTPUT INTERFACE
    # -----------------------------------------------------

    outputs[
        f"p_{task}"
    ] = probs[:, 1]

    outputs[
        f"p_not_{task}"
    ] = probs[:, 0]


# =========================================================
# FILL MISSING PROBABILITY COLUMNS
# =========================================================

for col in [

    "p_wide",
    "p_not_wide",

    "p_rbbb",
    "p_not_rbbb",

    "p_lbbb",
    "p_not_lbbb",
]:

    if col not in outputs.columns:

        outputs[col] = np.nan


# =========================================================
# ADD LEVEL-2 TRAINING TARGETS
# =========================================================
#
# These are intentionally separate from p_*.
#
# p_*:
#     Snorkel LabelModel beat-level probability
#
# ecg_*:
#     ECG-level weak supervision generated by the
#     Level-2 aggregation stage
#
# This lets downstream experiments compare:
#
#     raw Snorkel beat probability
#     vs.
#     ECG-context weak target
#
# without breaking the existing interface.
# =========================================================

for task in [
    "wide",
    "rbbb",
    "lbbb",
]:

    label_col = (
        f"ecg_{task}_label"
    )

    confidence_col = (
        f"ecg_{task}_confidence"
    )

    if label_col not in outputs.columns:

        outputs[label_col] = np.nan

    if confidence_col not in outputs.columns:

        outputs[confidence_col] = np.nan


# =========================================================
# OPTIONAL: BEAT TRAINING TARGETS
# =========================================================
#
# These are aliases for the ECG-level targets.
#
# They are useful for the embedder because each raw beat
# can now be paired with an ECG-context target.
#
# Existing columns are NOT overwritten.
# =========================================================

for task in [
    "wide",
    "rbbb",
    "lbbb",
]:

    ecg_label = (
        f"ecg_{task}_label"
    )

    ecg_confidence = (
        f"ecg_{task}_confidence"
    )

    beat_label = (
        f"beat_weak_{task}"
    )

    beat_confidence = (
        f"beat_weak_{task}_confidence"
    )

    outputs[beat_label] = (
        outputs[ecg_label]
    )

    outputs[beat_confidence] = (
        outputs[ecg_confidence]
    )


# =========================================================
# SAVE
# =========================================================

os.makedirs(
    os.path.dirname(OUT_CSV),
    exist_ok=True
)


outputs.to_csv(
    OUT_CSV,
    index=False
)


print(
    "\n✅ Saved probabilistic "
    "beat + Level-2 ECG labels"
)

print(
    f"   → {OUT_CSV}"
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print(
    "\n📊 Final output columns:"
)

for col in [

    "p_wide",
    "p_not_wide",

    "p_rbbb",
    "p_not_rbbb",

    "p_lbbb",
    "p_not_lbbb",

    "ecg_wide_label",
    "ecg_wide_confidence",

    "ecg_rbbb_label",
    "ecg_rbbb_confidence",

    "ecg_lbbb_label",
    "ecg_lbbb_confidence",

    "beat_weak_wide",
    "beat_weak_wide_confidence",

    "beat_weak_rbbb",
    "beat_weak_rbbb_confidence",

    "beat_weak_lbbb",
    "beat_weak_lbbb_confidence",
]:

    if col in outputs.columns:

        print(
            f"   ✓ {col}"
        )