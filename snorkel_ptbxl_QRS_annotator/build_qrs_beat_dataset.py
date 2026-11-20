# =========================================================
# snorkel_ptbxl_QRS_annotator/build_qrs_beat_dataset.py
# =========================================================

import os
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================
PTBXL_ROOT = "./ptbxl"
PTBXL_DB   = "./ptbxl/ptbxl_database.csv"

PROB_FILE  = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_probabilities.csv"

OUT_SIGNAL = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_dataset.npy"
OUT_META   = "snorkel_ptbxl_QRS_annotator/outputs/qrs_beat_metadata.csv"

FS = 100
BEAT_LEN_SEC = 0.6
BEAT_LEN = int(BEAT_LEN_SEC * FS)
HALF = BEAT_LEN // 2

# =========================================================
# THRESHOLDS (CRITICAL)
# =========================================================
TH = {
    "wide": (0.6, 0.2),
    "rbbb": (0.5, 0.2),
    "lbbb": (0.4, 0.2),
}

# =========================================================
# LOAD METADATA
# =========================================================
meta = pd.read_csv(PTBXL_DB)

record_to_path = {
    os.path.basename(row.filename_lr): row.filename_lr
    for _, row in meta.iterrows()
}

record_to_fold = {
    os.path.basename(row.filename_lr): int(row.strat_fold)
    for _, row in meta.iterrows()
}

df = pd.read_csv(PROB_FILE)

print(len(df))
print("p_wide unique:", df.p_wide.dropna().value_counts())
print("p_rbbb unique:", df.p_rbbb.dropna().value_counts())
print("p_lbbb unique:", df.p_lbbb.dropna().value_counts())

print("\n=== LEVEL-2 SUPERVISION CHECK ===")

for label_col, conf_col in [
    ("beat_weak_wide", "beat_weak_wide_confidence"),
    ("beat_weak_rbbb", "beat_weak_rbbb_confidence"),
    ("beat_weak_lbbb", "beat_weak_lbbb_confidence"),
]:

    print(f"\n{label_col}")
    print(df[label_col].value_counts(dropna=False).sort_index())

    print(f"\n{conf_col}")
    print(df[conf_col].describe())
signals = []
beats = []
beat_id = 0

print("🚀 Building QRS beat-level dataset (WITH NARROW)")

# =========================================================
# HELPERS
# =========================================================
def prob_to_label(p, th_pos, th_neg):
    if np.isnan(p):
        return -1
    if p >= th_pos:
        return 1
    if p <= th_neg:
        return 0
    return -1

# =========================================================
# LEVEL-2 LABEL + CONFIDENCE -> TEACHER PROBABILITY
# =========================================================

def label_conf_to_teacher(label, confidence):
    """
    Convert Level-2 weak label + confidence into a
    probability-like teacher signal.

    label:
        1  = positive
        0  = negative
       -1  = uncertain

    confidence:
        strength of the Level-2 weak label

    Returns:
        positive label   -> confidence
        negative label   -> 1 - confidence
        uncertain        -> 0.5
    """

    if pd.isna(label) or pd.isna(confidence):
        return 0.5

    label = int(label)
    confidence = float(confidence)

    if label == 1:
        return confidence

    elif label == 0:
        return 1.0 - confidence

    else:
        return 0.5
    
# =========================================================
# MAIN LOOP
# =========================================================
for record, df_rec in tqdm(df.groupby("record")):

    if record not in record_to_path:
        continue

    try:
        wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, record_to_path[record]))
        ecg = wf.p_signal.T  # (12, T)
    except Exception as e:
        print(f"⚠️ Skipping {record}: {e}")
        continue

    strat_fold = record_to_fold.get(record, -1)

    for _, b in df_rec.iterrows():

        lead = int(b.lead)

        # =====================================================
        # PROBABILITIES
        # =====================================================
        # =====================================================
        # LEVEL-2 TEACHER → KEEP ORIGINAL p_* NAMES
        # =====================================================

        wide_label = int(b.beat_weak_wide)
        wide_conf  = float(b.beat_weak_wide_confidence)

        rbbb_label = int(b.beat_weak_rbbb)
        rbbb_conf  = float(b.beat_weak_rbbb_confidence)

        lbbb_label = int(b.beat_weak_lbbb)
        lbbb_conf  = float(b.beat_weak_lbbb_confidence)


        def label_conf_to_teacher(label, confidence):
            if label == 1:
                return confidence
            elif label == 0:
                return 1.0 - confidence
            else:
                return 0.5


        p_wide = label_conf_to_teacher(wide_label, wide_conf)
        p_rbbb = label_conf_to_teacher(rbbb_label, rbbb_conf)
        p_lbbb = label_conf_to_teacher(lbbb_label, lbbb_conf)

        # safe inputs
        p_wide_in = 0.0 if np.isnan(p_wide) else p_wide
        p_rbbb_in = 0.0 if np.isnan(p_rbbb) else p_rbbb
        p_lbbb_in = 0.0 if np.isnan(p_lbbb) else p_lbbb

        # =====================================================
        # BINARY LABELS
        # =====================================================
        is_wide = wide_label
        is_rbbb = rbbb_label
        is_lbbb = lbbb_label

                # =====================================================
        # NARROW LABEL
        # =====================================================
        # Narrow = confidently negative for all three
        # conduction-abnormality tasks.
        #
        # This is based on the Level-2 labels, not the old
        # p_* thresholds.

        if (
            wide_label == 0
            and rbbb_label == 0
            and lbbb_label == 0
        ):
            is_narrow = 1

        elif (
            wide_label == 1
            or rbbb_label == 1
            or lbbb_label == 1
        ):
            is_narrow = 0

        else:
            is_narrow = -1

        # Probability-like narrow teacher
        p_narrow = 1.0 - np.nanmean(
            [p_wide, p_rbbb, p_lbbb]
        )

        # ---------------------------------------------
        # Beat window
        # ---------------------------------------------
        q_on  = int(b.q_on)
        q_off = int(b.q_off)

        center = int(b.detected_r_sample)
        start  = center - HALF
        end    = center + HALF

        if start < 0 or end > ecg.shape[1]:
            continue

        snippet = ecg[lead, start:end].astype(np.float32)

        baseline = np.median(snippet)
        scale = np.median(np.abs(snippet - baseline)) + 1e-6
        snippet = (snippet - baseline) / scale

        # ---------------------------------------------
        # MODEL INPUT (UNCHANGED: 4 × T)
        # ---------------------------------------------
        beat_tensor = np.zeros((4, BEAT_LEN), dtype=np.float32)

        beat_tensor[0] = snippet
        
        qrs_start = int(np.clip(q_on  - start, 0, BEAT_LEN))
        qrs_end   = int(np.clip(q_off - start, 0, BEAT_LEN))
        

        beat_tensor[1, qrs_start:qrs_end] = p_wide_in
        beat_tensor[2, qrs_start:qrs_end] = p_rbbb_in
        beat_tensor[3, qrs_start:qrs_end] = p_lbbb_in

        signals.append(beat_tensor)

        beats.append({
            "beat_id": beat_id,
            "record": record,
            "strat_fold": strat_fold,
            "lead": lead,
            "beat_idx": int(b.beat_idx),

            "q_on": q_on,
            "q_off": q_off,
            "center_sample": center,
            "beat_start_sample": start,
            "beat_end_sample": end,

            # probabilities
            "p_wide": p_wide,
            "p_rbbb": p_rbbb,
            "p_lbbb": p_lbbb,
            "p_narrow": p_narrow,

            # binary labels
            "is_wide": is_wide,
            "is_rbbb": is_rbbb,
            "is_lbbb": is_lbbb,
            "is_narrow": is_narrow,

            # features
            "dur_ms": float(b.dur_ms),
            "peak_count": int(b.peak_count),
            "amp_range": float(b.amp_range),
            "segmentation_r_sample": int(b.segmentation_r_sample),
            "detected_r_sample": int(b.detected_r_sample),
        })

        beat_id += 1

# =========================================================
# SAVE
# =========================================================
signals = np.stack(signals)
beat_df = pd.DataFrame(beats).reset_index(drop=True)

os.makedirs(os.path.dirname(OUT_SIGNAL), exist_ok=True)

np.save(OUT_SIGNAL, signals)
beat_df.to_csv(OUT_META, index=False)

print("\n✅ Saved QRS beat dataset")
print("   Signals:", signals.shape)
print("   Beats:", len(beat_df))

# =========================================================
# STATS
# =========================================================
print("\n=== Label coverage ===")
for col in ["is_wide", "is_rbbb", "is_lbbb", "is_narrow"]:
    valid = beat_df[col] >= 0
    if valid.sum() > 0:
        print(
            f"{col}: "
            f"{valid.sum():,} labeled "
            f"(pos rate={beat_df.loc[valid, col].mean():.3f})"
        )
    else:
        print(f"{col}: no labels")
