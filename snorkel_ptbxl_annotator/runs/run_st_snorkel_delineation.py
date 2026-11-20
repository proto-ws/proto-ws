import os
import sys
import inspect
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm
from snorkel.labeling import PandasLFApplier

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from annotators.st_from_delineation import (
    extract_st_beats,
    compute_consistency,
    ST_LFS,
    FS
)

# =========================================================
# CONFIG
# =========================================================
PTBXL_ROOT = "./ptbxl"
PTBXL_DB   = "./ptbxl/ptbxl_database.csv"
SEG_ROOT   = "./ptbxl_segmentations_8bit/ptbxl_segmentations_8it"
OUT_DIR    = "snorkel_ptbxl_annotator/outputs/beat_level"

MIN_CONSECUTIVE_BEATS = 2
GUIDELINE_ST_ELEVATION = 0.10  # 0.1 mV standard threshold
GUIDELINE_ST_DEPRESSION = -0.10

os.makedirs(OUT_DIR, exist_ok=True)

meta = pd.read_csv(PTBXL_DB)
record_to_index = {os.path.basename(r.filename_lr): int(r.ecg_id) for _, r in meta.iterrows()}

print("🚀 Building BEAT-level ST dataset (hybrid guideline-aware)...")

for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Records"):

    record = os.path.basename(row.filename_lr)
    seg_path = os.path.join(SEG_ROOT, f"{record_to_index[record]}.npy")
    if not os.path.exists(seg_path):
        continue
    if os.path.exists(os.path.join(OUT_DIR, f"{record}.csv")):
        print(f"⚠️  Output for {record} already exists, skipping...")
        continue

    wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, row.filename_lr))
    ecg = wf.p_signal.T  # already in mV in PTB-XL
    seg = np.load(seg_path, allow_pickle=True).astype(np.float32) / 255.0

    all_beats = []

    # =========================================================
    # PER LEAD
    # =========================================================
    for lead in range(12):

        beat_list = extract_st_beats(ecg=ecg[lead], delineation=seg[:, lead, :], lead=lead)

        if not beat_list:
            continue

        # Sort by true beat order
        beat_list = sorted(beat_list, key=lambda x: x["beat_index"])

        # Compute temporal consistency allowing 1 dropped beat
        max_up_run = compute_consistency(
            beat_list,
            direction="up",
            min_consecutive=MIN_CONSECUTIVE_BEATS,
            max_allowed_gap=1
        )

        max_down_run = compute_consistency(
            beat_list,
            direction="down",
            min_consecutive=MIN_CONSECUTIVE_BEATS,
            max_allowed_gap=1
        )

        # Attach to every beat in this lead
        for beat in beat_list:
            beat["max_up_run"] = max_up_run
            beat["max_down_run"] = max_down_run


        # -----------------------------------------------------
        # Determine direction (absolute guideline-based)
        # -----------------------------------------------------
        for beat in beat_list:
            if beat["raw_median_st"] >= 0.05:
                beat["direction"] = "up"
            elif beat["raw_median_st"] <= -0.05:
                beat["direction"] = "down"
            else:
                beat["direction"] = "flat"



        all_beats.extend(beat_list)

    if not all_beats:
        continue

    df_beats = pd.DataFrame(all_beats)

    # =========================================================
    # Regional neighbor agreement
    # =========================================================
    def neighbor_count(row, direction, mv_threshold=0.10):

        base_mask = (
            (df_beats["region"] == row["region"]) &
            (df_beats["lead"] != row["lead"]) &
            (np.abs(df_beats["st_center_sample"] - row["st_center_sample"]) < int(0.2 * FS))
        )

        if direction == "up":
            return (base_mask & (df_beats["raw_median_st"] >= mv_threshold)).sum()

        if direction == "down":
            return (base_mask & (df_beats["raw_median_st"] <= -mv_threshold)).sum()

        return 0


    df_beats["neighbor_up_count"] = df_beats.apply(
        lambda r: neighbor_count(r, "up"), axis=1
    )

    df_beats["neighbor_down_count"] = df_beats.apply(
        lambda r: neighbor_count(r, "down"), axis=1
    )

    # =========================================================
    # Guideline qualification (absolute mV stage)
    # =========================================================
    df_beats["guideline_up"] = (
        (df_beats["raw_median_st"] >= GUIDELINE_ST_ELEVATION) &
        (df_beats["max_up_run"] >= MIN_CONSECUTIVE_BEATS)
    )

    df_beats["guideline_down"] = (
        (df_beats["raw_median_st"] <= GUIDELINE_ST_DEPRESSION) &
        (df_beats["max_down_run"] >= MIN_CONSECUTIVE_BEATS)
    )

    # =========================================================
    # Apply Labeling Functions (stability + region logic)
    # =========================================================
    L = PandasLFApplier(ST_LFS).apply(df_beats)

    for i, lf in enumerate(ST_LFS):
        df_beats[lf.name] = L[:, i]

    df_beats["record"] = record

    df_beats.to_csv(os.path.join(OUT_DIR, f"{record}.csv"), index=False)

print("\n✅ Hybrid guideline-aware beat-level dataset built successfully!")
