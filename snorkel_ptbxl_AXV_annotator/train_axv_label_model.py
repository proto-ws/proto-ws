# snorkel_ptbxl_AXV_annotator/train_axv_label_model.py
#
# =========================================================
# TRAIN SNORKEL LABEL MODELS FOR THE AXV TASKS (Axis/Voltage)
# =========================================================
# Same structure as snorkel_ptbxl_QRS_annotator/train_qrs_label_model.py.
#
# Input : snorkel_ptbxl_AXV_annotator/outputs/beat_level/*.csv   (run_axv_snorkel_delineation.py)
# Output: snorkel_ptbxl_AXV_annotator/outputs/axv_beat_probabilities.csv, one row per beat with
#
#   p_<task>, p_not_<task>              Snorkel LabelModel beat-level probability
#   ecg_<task>_label, _confidence       Level-2 ECG-level weak label from the runner (kept)
#   beat_weak_<task>, _confidence       aliases of the Level-2 targets, read by build_axv_beat_dataset.py
#
# tasks: lad, rad, lvh_voltage, low_voltage, prwp
#
# Run from the project root:
#   python snorkel_ptbxl_AXV_annotator/train_axv_label_model.py
import os
import sys
import glob
import random

import numpy as np
import pandas as pd
from snorkel.labeling.model import LabelModel
from snorkel.labeling import LFAnalysis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from annotators.axv_from_delineation import AXV_LFS, ABSTAIN   # noqa: E402  (LF names stay in sync)

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# =========================================================
# CONFIG
# =========================================================
IN_DIR = "snorkel_ptbxl_AXV_annotator/outputs/beat_level"
OUT_CSV = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_probabilities.csv"

CARDINALITY = 2
N_EPOCHS = 500
LR = 0.001
MIN_LABELED_BEATS = 1000
MIN_POS_FRAC = 0.01
MAX_POS_FRAC = 0.99

AXV_TASKS = {task: [lf.name for lf in lfs] for task, lfs in AXV_LFS.items()}
TASKS = list(AXV_TASKS.keys())

# =========================================================
# LOAD DATA
# =========================================================
csv_files = sorted(glob.glob(os.path.join(IN_DIR, "*.csv")))
if not csv_files:
    raise RuntimeError(f"No CSV files found in {IN_DIR}")

dfs = []
for f in csv_files:
    try:
        dfs.append(pd.read_csv(f))
    except Exception as e:
        print(f"⚠️ Skipping {f}: {e}")
if not dfs:
    raise RuntimeError("No readable CSV files found.")

df = pd.concat(dfs, ignore_index=True)
print(f"🔎 Loaded {len(df):,} beats from {len(dfs)} files")

# =========================================================
# CHECK LEVEL-2 COLUMNS
# =========================================================
print("\n🔎 Level-2 ECG supervision")
for task in TASKS:
    for col in (f"ecg_{task}_label", f"ecg_{task}_confidence"):
        if col in df.columns:
            print(f"   {col:28s} {df[col].notna().sum():,}/{len(df):,}")
        else:
            print(f"   ⚠️ Missing: {col}")

# =========================================================
# TRAIN LABEL MODEL PER TASK
# =========================================================
outputs = df.copy(deep=True)

for task, lf_cols in AXV_TASKS.items():
    print("\n=================================================")
    print(f" TASK: {task}")
    print("=================================================")

    missing = [c for c in lf_cols if c not in df.columns]
    if missing:
        print(f"⚠️ Missing LF columns: {missing}")
        continue

    L = df[lf_cols].values.astype(int)
    summary = LFAnalysis(L).lf_summary()
    summary.index = lf_cols
    print(summary)

    # beats with at least one vote
    mask = (L != ABSTAIN).any(axis=1)
    L_train = L[mask]
    n = len(L_train)
    if n < MIN_LABELED_BEATS:
        print(f"⚠️ Too few labeled beats ({n}) — skipping")
        continue

    usable = L_train != ABSTAIN
    pos_rate = (L_train == 1).sum() / usable.sum()
    pos_frac = (L_train == 1).any(axis=1).mean()
    neg_frac = (L_train == 0).any(axis=1).mean()
    print("🧠 Training LabelModel")
    print(f"   labeled beats: {n:,}")
    print(f"   positive frac: {pos_frac:.3f}")
    print(f"   negative frac: {neg_frac:.3f}")

    if not (MIN_POS_FRAC < pos_frac < MAX_POS_FRAC):
        print("⚠️ Degenerate supervision — skipping")
        continue

    lm = LabelModel(cardinality=CARDINALITY, verbose=False)
    lm.fit(L_train, n_epochs=N_EPOCHS, class_balance=[1 - pos_rate, pos_rate],
           lr=LR, seed=SEED, log_freq=200)

    probs = lm.predict_proba(L)
    outputs[f"p_{task}"] = probs[:, 1]
    outputs[f"p_not_{task}"] = probs[:, 0]

    # agreement of the beat-level LabelModel with the Level-2 ECG label (labelled ECGs only)
    lvl2 = df[f"ecg_{task}_label"].to_numpy()
    sel = lvl2 >= 0
    if sel.any():
        agree = ((probs[sel, 1] >= 0.5).astype(int) == lvl2[sel]).mean()
        print(f"   agreement LabelModel (p >= 0.5) vs Level-2 label: {agree:.3f} on {sel.sum():,} beats")

# =========================================================
# FILL MISSING PROBABILITY COLUMNS
# =========================================================
for task in TASKS:
    for col in (f"p_{task}", f"p_not_{task}"):
        if col not in outputs.columns:
            outputs[col] = np.nan

# =========================================================
# LEVEL-2 TRAINING TARGETS (kept separate from p_*)
# =========================================================
#   p_*:   Snorkel LabelModel beat-level probability
#   ecg_*: ECG-level weak supervision from the Level-2 aggregation
for task in TASKS:
    for col in (f"ecg_{task}_label", f"ecg_{task}_confidence"):
        if col not in outputs.columns:
            outputs[col] = np.nan

# beat training targets = aliases of the ECG-level targets (as in the QRS family)
for task in TASKS:
    outputs[f"beat_weak_{task}"] = outputs[f"ecg_{task}_label"]
    outputs[f"beat_weak_{task}_confidence"] = outputs[f"ecg_{task}_confidence"]

# =========================================================
# SAVE
# =========================================================
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
outputs.to_csv(OUT_CSV, index=False)
print("\n✅ Saved probabilistic beat + Level-2 ECG labels")
print(f"   → {OUT_CSV}")

print("\n📊 Final output columns:")
for task in TASKS:
    for col in (f"p_{task}", f"p_not_{task}", f"ecg_{task}_label", f"ecg_{task}_confidence",
                f"beat_weak_{task}", f"beat_weak_{task}_confidence"):
        if col in outputs.columns:
            print(f"   ✓ {col}")