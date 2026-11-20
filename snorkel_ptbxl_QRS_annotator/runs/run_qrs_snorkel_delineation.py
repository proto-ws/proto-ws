# snorkel_ptbxl_QRS_annotator/runs/run_qrs_snorkel_delineation.py
#
# LEVEL-2 WEAK SUPERVISION PIPELINE
#
# ECG
#   -> 12-lead beat extraction
#   -> beat-level Snorkel LFs
#   -> ECG-level evidence aggregation
#   -> ECG-level weak label/confidence
#   -> broadcast back to beat rows
#
# Existing beat-level LF columns are preserved.
# Existing beat-level CSV interface is preserved.
#
# New columns added:
#   ecg_wide_label
#   ecg_wide_confidence
#   ecg_rbbb_label
#   ecg_rbbb_confidence
#   ecg_lbbb_label
#   ecg_lbbb_confidence
#
# These ECG-level values are repeated for every beat belonging
# to the same ECG so downstream beat-based training remains intact.

import os
import sys
import inspect
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm
from snorkel.labeling import PandasLFApplier

import random

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# -------------------------------------------------
# PATH SETUP
# -------------------------------------------------

current_dir = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)

parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from annotators.qrs_from_delineation import (
    extract_qrs_beats,
    QRS_LFS,
    ABSTAIN,
)

# -------------------------------------------------
# CONFIG
# -------------------------------------------------

PTBXL_ROOT = "./ptbxl"
PTBXL_DB   = "./ptbxl/ptbxl_database.csv"

SEG_ROOT = (
    "./ptbxl_segmentations_8bit/"
    "ptbxl_segmentations_8it"
)

OUT_DIR = "snorkel_ptbxl_QRS_annotator/outputs/beat_level"

FS = 100

os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------
# LABEL CONSTANTS
# -------------------------------------------------

POS = 1
NEG = 0

# ECG-level labels
ECG_UNCERTAIN = -1
ECG_NEGATIVE = 0
ECG_POSITIVE = 1

# -------------------------------------------------
# LEAD DEFINITIONS
# -------------------------------------------------

LEAD_I  = 0
LEAD_V1 = 6
LEAD_V5 = 10
LEAD_V6 = 11

# -------------------------------------------------
# LF GROUPS
# -------------------------------------------------

WIDE_LFS = QRS_LFS["wide"]
RBBB_LFS = QRS_LFS["rbbb"]
LBBB_LFS = QRS_LFS["lbbb"]

# -------------------------------------------------
# HELPERS / AGGREGATION (fire-rate based)
# -------------------------------------------------

ALL_LEADS = list(range(12))
MIN_BEATS = 3
WIDE_GATE = False   # switch to True after width thresholds are re-picked

WIDE_POS = ["lf_wide_definite", "lf_wide_soft"]
WIDE_NEG = ["lf_narrow_definite", "lf_narrow_strict", "lf_very_narrow_clean"]


def vote_rate(df, leads, lf_names, target):
    """Fraction of beats in `leads` where at least one LF voted `target`.
    Denominator = all beats in those leads (abstains included)."""
    x = df[df["lead"].isin(leads)]
    if len(x) == 0:
        return 0.0, 0
    cols = [c for c in lf_names if c in x.columns]
    if not cols:
        return 0.0, len(x)
    fired = (x[cols].to_numpy() == target).any(axis=1)
    return float(fired.mean()), len(x)


def aggregate_wide(df):
    pos, n = vote_rate(df, ALL_LEADS, WIDE_POS, POS)
    neg, _ = vote_rate(df, ALL_LEADS, WIDE_NEG, NEG)
    margin = pos - neg

    if n < MIN_BEATS or (pos + neg) < 0.2:
        label, conf = ECG_UNCERTAIN, 0.0
    elif margin >= 0.20:
        label, conf = ECG_POSITIVE, 0.5 + 0.5 * margin
    elif margin <= -0.20:
        label, conf = ECG_NEGATIVE, 0.5 + 0.5 * abs(margin)
    else:
        label, conf = ECG_UNCERTAIN, 0.0

    return {"label": int(label), "confidence": float(conf),
            "pos_rate": pos, "neg_rate": neg, "n_beats": n}


def aggregate_rbbb(df):
    v1, n_v1 = vote_rate(df, [LEAD_V1],
                         ["lf_rbbb_v1_pattern", "lf_rbbb_v1_terminal_r"], POS)
    lat, _ = vote_rate(df, [LEAD_I, LEAD_V5, LEAD_V6], ["lf_rbbb_lateral_s"], POS)
    wide, _ = vote_rate(df, ALL_LEADS, WIDE_POS, POS)

    neg_narrow, _ = vote_rate(df, ALL_LEADS, ["lf_not_rbbb_narrow_clean"], NEG)
    neg_lbbb, _ = vote_rate(df, [LEAD_V6], ["lf_not_rbbb_lbbb_pattern"], NEG)
    neg = max(neg_narrow, neg_lbbb)

    score = 0.55 * v1 + 0.30 * lat + 0.15 * wide - 0.30 * neg

    if n_v1 < MIN_BEATS:
        label, conf = ECG_UNCERTAIN, 0.0
    elif v1 >= 0.25 and score >= 0.25:
        label, conf = ECG_POSITIVE, min(1.0, 0.5 + score)
    elif neg >= 0.50 and v1 < 0.10:
        label, conf = ECG_NEGATIVE, 0.5 + 0.5 * neg
    else:
        label, conf = ECG_UNCERTAIN, 0.0

    return {"label": int(label), "confidence": float(conf), "score": float(score),
            "v1_rate": v1, "lateral_rate": lat, "wide_rate": wide,
            "neg_rate": neg, "n_v1": n_v1}


def aggregate_lbbb(df):
    v1_qs, n_v1 = vote_rate(df, [LEAD_V1], ["lf_lbbb_v1_qs_strict"], POS)
    lat_smooth, n_lat = vote_rate(df, [LEAD_I, LEAD_V5, LEAD_V6],
                                  ["lf_lbbb_lateral_smooth"], POS)
    v6_mono, _ = vote_rate(df, [LEAD_V6], ["lf_lbbb_v6_monophasic_r"], POS)
    lat = max(lat_smooth, v6_mono)
    delayed, _ = vote_rate(df, [LEAD_V5, LEAD_V6],
                           ["lf_lbbb_delayed_rs_strict"], POS)
    wide, _ = vote_rate(df, ALL_LEADS, WIDE_POS, POS)

    neg_general, _ = vote_rate(df, ALL_LEADS,
                               ["lf_not_lbbb_narrow", "lf_not_lbbb_fragmented"], NEG)
    neg_v1, _ = vote_rate(df, [LEAD_V1],
                          ["lf_not_lbbb_v1_positive", "lf_not_lbbb_rbbb_pattern"], NEG)
    neg = max(neg_general, neg_v1)

    score = (0.35 * v1_qs + 0.30 * lat + 0.20 * delayed + 0.15 * wide
             - 0.30 * neg)

    gate_ok = (wide >= 0.25) if WIDE_GATE else True

    if n_v1 < MIN_BEATS and n_lat < MIN_BEATS:
        label, conf = ECG_UNCERTAIN, 0.0
    elif gate_ok and score >= 0.25 and (v1_qs >= 0.25 or lat >= 0.25):
        label, conf = ECG_POSITIVE, min(1.0, 0.5 + score)
    elif neg >= 0.50 and v1_qs < 0.10 and lat < 0.10:
        label, conf = ECG_NEGATIVE, 0.5 + 0.5 * neg
    else:
        label, conf = ECG_UNCERTAIN, 0.0

    return {"label": int(label), "confidence": float(conf), "score": float(score),
            "v1_qs_rate": v1_qs, "lateral_rate": lat, "delayed_rate": delayed,
            "wide_rate": wide, "neg_rate": neg, "n_v1": n_v1, "n_lat": n_lat}


def aggregate_ecg_evidence(df):
    return {"wide": aggregate_wide(df),
            "rbbb": aggregate_rbbb(df),
            "lbbb": aggregate_lbbb(df)}
    
# -------------------------------------------------
# ATTACH ECG LABELS TO BEATS
# -------------------------------------------------

def attach_ecg_labels(df, ecg_info):
    """
    Broadcast ECG-level weak labels/confidence to every
    beat row while preserving all existing columns.
    """

    for task in ["wide", "rbbb", "lbbb"]:

        info = ecg_info[task]

        df[f"ecg_{task}_label"] = info["label"]
        df[f"ecg_{task}_confidence"] = info["confidence"]

    return df


# -------------------------------------------------
# MAIN
# -------------------------------------------------

meta = pd.read_csv(PTBXL_DB)

record_to_index = {
    os.path.basename(row.filename_lr): int(row.ecg_id)
    for _, row in meta.iterrows()
}

print("🔍 Building Level-2 ECG/beat QRS LF matrices")


for _, row in tqdm(meta.iterrows(), total=len(meta)):

    record = os.path.basename(row.filename_lr)

    out_csv = os.path.join(
        OUT_DIR,
        f"{record}.csv"
    )

    rec_index = record_to_index.get(record)

    if rec_index is None:
        continue

    seg_path = os.path.join(
        SEG_ROOT,
        f"{rec_index}.npy"
    )

    if not os.path.exists(seg_path):
        continue

    try:

        wf = wfdb.rdrecord(
            os.path.join(
                PTBXL_ROOT,
                row.filename_lr
            )
        )

        ecg = wf.p_signal.T

        seg = (
            np.load(
                seg_path,
                allow_pickle=True
            ).astype(np.float32)
            / 255.0
        )

    except Exception as e:

        print(
            f"⚠️ Skipping {record}: {e}"
        )

        continue

    rows = []

    # -------------------------------------------------
    # EXTRACT BEATS FROM ALL 12 LEADS
    # -------------------------------------------------

    for lead in range(12):

        beats = extract_qrs_beats(
            ecg_signal=ecg[lead],
            delineation=seg[:, lead, :],
            fs=FS,
            lead=lead
        )

        amps = np.array([
            b["amp_range"]
            for b in beats
        ])

        if len(amps) > 0:
            median_qrs_amp = np.median(amps)
        else:
            median_qrs_amp = 0.1

        min_amp_range = max(
            0.05,
            0.15 * median_qrs_amp
        )

        for b in beats:

            b["min_amp_range"] = (
                min_amp_range
            )

            rows.append({
                "record": record,
                "lead": lead,
                **b,
            })

    if not rows:
        continue

    df = pd.DataFrame(rows)
    med_shift = df["alignment_shift"].abs().median()
    if med_shift > 5:
        print(f"⚠️ {record}: median |alignment_shift| = {med_shift:.0f} (misaligned?)")
        continue
    # ECG-level width: mean of the 3 widest per-lead median durations
    lead_stats = df.groupby("lead")["dur_ms"].agg(["median", "count"])
    lead_med = lead_stats.loc[lead_stats["count"] >= 3, "median"]
    ecg_width = lead_med.nlargest(3).mean() if len(lead_med) >= 6 else np.nan
    df["ecg_width_ms"] = ecg_width

    # -------------------------------------------------
    # APPLY EXISTING SNORKEL LFs
    # -------------------------------------------------

    for task, lfs in QRS_LFS.items():

        applier = PandasLFApplier(lfs)

        L = applier.apply(df)

        for i, lf in enumerate(lfs):

            # IMPORTANT:
            # Existing LF column names are preserved.
            df[lf.name] = L[:, i]

    # -------------------------------------------------
    # LEVEL-2 ECG AGGREGATION
    # -------------------------------------------------

    ecg_info = aggregate_ecg_evidence(df)

    # -------------------------------------------------
    # BROADCAST ECG-LEVEL LABELS TO EVERY BEAT
    # -------------------------------------------------

    df = attach_ecg_labels(
        df,
        ecg_info
    )

    # -------------------------------------------------
    # SANITY PRINT
    # -------------------------------------------------

    print(f"\n{record} | ECG LEVEL-2 SUMMARY")

    for task in ["wide", "rbbb", "lbbb"]:

        info = ecg_info[task]

        print(
            f"   {task:5s} "
            f"label={info['label']:2d} "
            f"confidence={info['confidence']:.3f}"
        )

    print(f"\n{record} | LF COVERAGE")

    for task, lfs in QRS_LFS.items():

        print(f"   [{task}]")

        for lf in lfs:

            coverage_value = (
                df[lf.name] != ABSTAIN
            ).mean()

            print(
                f"      "
                f"{lf.name:30s} "
                f"{coverage_value:.3f}"
            )

    # -------------------------------------------------
    # SAVE
    # -------------------------------------------------

    df.to_csv(
        out_csv,
        index=False
    )


print(
    "\n✅ Finished writing Level-2 "
    "beat-level LF matrices"
)

print(
    f"   → {OUT_DIR}"
)