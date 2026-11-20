# snorkel_ptbxl_AXV_annotator/runs/run_axv_snorkel_delineation.py
#
# LEVEL-2 WEAK SUPERVISION PIPELINE -- AXV family (Axis/Voltage)
# Same structure as snorkel_ptbxl_QRS_annotator/runs/run_qrs_snorkel_delineation.py:
#
# ECG
#   -> 12-lead beats (the same window in all leads, amplitudes in mV)
#   -> beat-level Snorkel LFs
#   -> ECG-level evidence aggregation (vote rates over the beats)
#   -> ECG-level weak label/confidence
#   -> broadcast back to beat rows
#
# Columns added per task (lad, rad, lvh_voltage, low_voltage, prwp):
#   ecg_<task>_label        1 positive | 0 negative | -1 uncertain
#   ecg_<task>_confidence
#
# Outputs
#   snorkel_ptbxl_AXV_annotator/outputs/beat_level/<record>.csv   one row per beat (as in the QRS family)
#   snorkel_ptbxl_AXV_annotator/outputs/axv_record_labels.csv      one row per ECG: labels, vote rates and
#                                                                   median measurements (read by check_axv_enrichment.py)
#
# Run from the project root, like the QRS runner:
#   python snorkel_ptbxl_AXV_annotator/runs/run_axv_snorkel_delineation.py --limit 200 --verbose   # quick look
#   python snorkel_ptbxl_AXV_annotator/runs/run_axv_snorkel_delineation.py                         # all records
import os
import sys
import inspect
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm
from snorkel.labeling import PandasLFApplier

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# -------------------------------------------------
# PATH SETUP
# -------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from annotators.axv_from_delineation import (   # noqa: E402
    extract_axv_beats,
    AXV_LFS,
    AXV_POS,
    AXV_NEG,
    ABSTAIN,
    POS,
    NEG,
)

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
PTBXL_ROOT = "./ptbxl"
PTBXL_DB = "./ptbxl/ptbxl_database.csv"
SEG_ROOT = "./ptbxl_segmentations_8bit/ptbxl_segmentations_8it"      # same folder as the QRS runner

OUT_DIR = "snorkel_ptbxl_AXV_annotator/outputs/beat_level"
OUT_RECORDS = "snorkel_ptbxl_AXV_annotator/outputs/axv_record_labels.csv"

FS = 100
TASKS = list(AXV_LFS.keys())

ECG_UNCERTAIN = -1
ECG_NEGATIVE = 0
ECG_POSITIVE = 1

# Level-2 rule, identical to aggregate_wide() of the QRS runner
MIN_BEATS = 3
MIN_EVIDENCE = 0.2
MIN_MARGIN = 0.20

# record-level medians written to axv_record_labels.csv
MED_COLS = ["axis_net_deg", "axis_area_deg", "sokolow_mv", "cornell_mv", "ravl_mv",
            "limb_pp_max", "prec_pp_max", "min_lead_pp", "n_dead_leads", "r_V1", "r_V2", "r_V3", "r_V4",
            "dur_ms", "rr_prev_ms", "morph_corr"]


# -------------------------------------------------
# LEVEL-2 AGGREGATION (fire-rate based, as in the QRS runner)
# -------------------------------------------------
def vote_rate(df, lf_names, target):
    """Fraction of beats where at least one of the LFs voted `target` (abstains in the denominator)."""
    if len(df) == 0:
        return 0.0
    cols = [c for c in lf_names if c in df.columns]
    if not cols:
        return 0.0
    return float((df[cols].to_numpy() == target).any(axis=1).mean())


def aggregate_task(df, task):
    pos = vote_rate(df, AXV_POS[task], POS)
    neg = vote_rate(df, AXV_NEG[task], NEG)
    margin = pos - neg
    n = len(df)
    if n < MIN_BEATS or (pos + neg) < MIN_EVIDENCE:
        label, conf = ECG_UNCERTAIN, 0.0
    elif margin >= MIN_MARGIN:
        label, conf = ECG_POSITIVE, 0.5 + 0.5 * margin
    elif margin <= -MIN_MARGIN:
        label, conf = ECG_NEGATIVE, 0.5 + 0.5 * abs(margin)
    else:
        label, conf = ECG_UNCERTAIN, 0.0
    return {"label": int(label), "confidence": float(conf),
            "pos_rate": pos, "neg_rate": neg, "n_beats": n}


def attach_ecg_labels(df, ecg_info):
    """Broadcast the ECG-level weak labels/confidence to every beat row."""
    for task in TASKS:
        df[f"ecg_{task}_label"] = ecg_info[task]["label"]
        df[f"ecg_{task}_confidence"] = ecg_info[task]["confidence"]
    return df


def empty_record_row(base):
    row = dict(base)
    for task in TASKS:
        row.update({f"ecg_{task}_label": ECG_UNCERTAIN, f"ecg_{task}_confidence": 0.0,
                    f"{task}_pos_rate": 0.0, f"{task}_neg_rate": 0.0})
    for c in MED_COLS:
        row[f"med_{c}"] = np.nan
    return row


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N records (quick test)")
    ap.add_argument("--verbose", action="store_true", help="print the per-record summary as in the QRS runner")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    meta = pd.read_csv(PTBXL_DB)
    if args.limit:
        meta = meta.head(args.limit)

    appliers = {task: PandasLFApplier(lfs) for task, lfs in AXV_LFS.items()}
    fired = defaultdict(int)          # LF name -> number of beats with a non-abstain vote
    n_beats_total = 0
    record_rows = []
    n_no_seg = n_no_beats = 0

    print("🔍 Building Level-2 ECG/beat AXV LF matrices")
    for _, row in tqdm(meta.iterrows(), total=len(meta)):
        record = os.path.basename(row.filename_lr)
        ecg_id = int(row.ecg_id)
        base = {"record": record, "ecg_id": ecg_id, "strat_fold": int(row.strat_fold),
                "sex": row.sex, "age": row.age, "n_detected": 0, "n_beats": 0, "n_dropped_morph": 0}

        seg_path = os.path.join(SEG_ROOT, f"{ecg_id}.npy")
        if not os.path.exists(seg_path):
            n_no_seg += 1
            record_rows.append(empty_record_row(base))
            continue
        try:
            wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, row.filename_lr))
            ecg = wf.p_signal.T.astype(np.float64)                         # (12, T) mV
            ecg = np.nan_to_num(ecg, nan=0.0)
            seg = np.load(seg_path, allow_pickle=True).astype(np.float32) / 255.0   # (T, 12, 24)
        except Exception as e:
            print(f"⚠️ Skipping {record}: {e}")
            record_rows.append(empty_record_row(base))
            continue

        beats, info = extract_axv_beats(ecg, seg, fs=FS)
        base.update(n_detected=info["n_detected"], n_dropped_morph=info["n_dropped_morph"])
        if not beats:
            n_no_beats += 1
            record_rows.append(empty_record_row(base))
            continue

        df = pd.DataFrame(beats)
        df.insert(0, "record", record)
        df["ecg_id"] = ecg_id
        df["sex"] = row.sex
        df["age"] = row.age

        # -------------------------------------------------
        # APPLY SNORKEL LFs
        # -------------------------------------------------
        for task, lfs in AXV_LFS.items():
            L = appliers[task].apply(df, progress_bar=False)
            for i, lf in enumerate(lfs):
                df[lf.name] = L[:, i]
                fired[lf.name] += int((L[:, i] != ABSTAIN).sum())
        n_beats_total += len(df)

        # -------------------------------------------------
        # LEVEL-2 ECG AGGREGATION + BROADCAST
        # -------------------------------------------------
        ecg_info = {task: aggregate_task(df, task) for task in TASKS}
        df = attach_ecg_labels(df, ecg_info)

        rec = dict(base, n_beats=len(df))
        for task in TASKS:
            rec[f"ecg_{task}_label"] = ecg_info[task]["label"]
            rec[f"ecg_{task}_confidence"] = ecg_info[task]["confidence"]
            rec[f"{task}_pos_rate"] = ecg_info[task]["pos_rate"]
            rec[f"{task}_neg_rate"] = ecg_info[task]["neg_rate"]
        for c in MED_COLS:
            rec[f"med_{c}"] = float(np.nanmedian(df[c])) if df[c].notna().any() else np.nan
        record_rows.append(rec)

        if args.verbose:
            print(f"\n{record} | {len(df)} beats ({info['n_dropped_morph']} dropped by morphology)")
            for task in TASKS:
                inf = ecg_info[task]
                print(f"   {task:12s} label={inf['label']:2d} confidence={inf['confidence']:.3f} "
                      f"pos_rate={inf['pos_rate']:.2f} neg_rate={inf['neg_rate']:.2f}")

        df.to_csv(os.path.join(OUT_DIR, f"{record}.csv"), index=False)

    rec_df = pd.DataFrame(record_rows)
    os.makedirs(os.path.dirname(OUT_RECORDS), exist_ok=True)
    rec_df.to_csv(OUT_RECORDS, index=False)

    # -------------------------------------------------
    # SUMMARY
    # -------------------------------------------------
    print(f"\n✅ {len(rec_df)} records | without segmentation file: {n_no_seg} | without usable beats: {n_no_beats}")
    print(f"   beats used: {n_beats_total:,}  (median per record {rec_df.loc[rec_df.n_beats > 0, 'n_beats'].median():.0f})")
    print("\nECG-level labels (1 = positive, 0 = negative, -1 = uncertain)")
    for task in TASKS:
        vc = rec_df[f"ecg_{task}_label"].value_counts().reindex([1, 0, -1], fill_value=0)
        print(f"   {task:12s} pos {vc[1]:6d}  neg {vc[0]:6d}  uncertain {vc[-1]:6d}")
    print("\nLF coverage (fraction of beats with a vote)")
    for task, lfs in AXV_LFS.items():
        print(f"   [{task}]")
        for lf in lfs:
            print(f"      {lf.name:30s} {fired[lf.name] / max(1, n_beats_total):.3f}")
    print(f"\n   → {OUT_DIR}\n   → {OUT_RECORDS}")


if __name__ == "__main__":
    main()