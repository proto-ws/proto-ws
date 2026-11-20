# run_pr_av_from_delineation_multiscale.py

import os
import sys
import inspect
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm
from snorkel.labeling import PandasLFApplier
import json

# =========================================================
# PATH SETUP
# =========================================================

current_dir = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from annotators.pr_av_from_delineation import (
    extract_pr_beats,
    extract_temporal_pr_features,
    extract_centers_dynamic,
    PR_AV_LFS,
    FS,

    # delineation channels
    P_ON,
    P_OFF,
)
import annotators.pr_av_from_delineation as PRAV
print("config:", "DROP_MODE =", PRAV.DROP_MODE, "| REQUIRE_PAUSE =", PRAV.REQUIRE_PAUSE,
      "| ENERGY_DROP_PCT =", PRAV.ENERGY_DROP_PCT)
# =========================================================
# CONFIG
# =========================================================

PTBXL_ROOT = "./ptbxl"
PTBXL_DB = "./ptbxl/ptbxl_database.csv"
SEG_ROOT = "./ptbxl_segmentations_8bit/ptbxl_segmentations_8it"

OUT_ROOT = "snorkel_ptbxl_PR_AV_annotator/outputs"

OUT_BEAT = os.path.join(OUT_ROOT, "beat_level")

OUT_SEQUENCE = os.path.join(OUT_ROOT, "sequence_level")

WINDOW_SIZE = 5
MIN_BEATS_SEQUENCE = 3

os.makedirs(OUT_BEAT, exist_ok=True)
os.makedirs(OUT_SEQUENCE, exist_ok=True)

meta = pd.read_csv(PTBXL_DB)

record_to_index = {
    os.path.basename(r.filename_lr): int(r.ecg_id)
    for _, r in meta.iterrows()
}

print("🚀 Building MULTI-SCALE PR / AV dataset...")

# =========================================================
# MAIN LOOP
# =========================================================

for _, row in tqdm(meta.iterrows(), total=len(meta), desc="Records"):

    record = os.path.basename(row.filename_lr)
    seg_path = os.path.join(SEG_ROOT, f"{record_to_index[record]}.npy")

    if not os.path.exists(seg_path):
        continue

    wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, row.filename_lr))
    ecg = wf.p_signal.T
    seg = np.load(seg_path, allow_pickle=True).astype(np.float32) / 255.0

    beat_rows = []
    sequence_rows = []

    # =====================================================
    # PER LEAD
    # =====================================================

    for lead in range(12):

        beats = extract_pr_beats(
            ecg=ecg[lead],
            delineation=seg[:, lead, :],
            fs=FS,
            lead=lead,
        )
        
        # =====================================================
        # 🟢 BEAT-LEVEL DATA (NEW)
        # =====================================================

        # precompute RR intervals (using valid R peaks only)
        r_samples = [b["r_sample"] for b in beats if b["r_sample"] is not None]
        r_samples = np.array(r_samples)

        rr_intervals = np.diff(r_samples) if len(r_samples) > 1 else np.array([])

        for i, b in enumerate(beats):

            if b["r_sample"] is None:
                continue

            # -------------------------------
            # PR
            # -------------------------------
            pr = b["pr_interval_ms"]

            # -------------------------------
            # RR (local)
            # -------------------------------
            rr_prev = np.nan
            rr_next = np.nan

            if b["r_sample"] in r_samples:
                idx = np.where(r_samples == b["r_sample"])[0][0]

                if idx > 0:
                    rr_prev = r_samples[idx] - r_samples[idx - 1]

                if idx < len(r_samples) - 1:
                    rr_next = r_samples[idx + 1] - r_samples[idx]

            # -------------------------------
            # LOCAL PR TREND (ΔPR)
            # -------------------------------
            prev_pr = np.nan
            next_pr = np.nan

            # look backward
            for j in range(i - 1, -1, -1):
                if beats[j]["is_conducted"] and np.isfinite(beats[j]["pr_interval_ms"]):
                    prev_pr = beats[j]["pr_interval_ms"]
                    break

            # look forward
            for j in range(i + 1, len(beats)):
                if beats[j]["is_conducted"] and np.isfinite(beats[j]["pr_interval_ms"]):
                    next_pr = beats[j]["pr_interval_ms"]
                    break

            delta_pr_prev = pr - prev_pr if np.isfinite(prev_pr) else np.nan
            delta_pr_next = next_pr - pr if np.isfinite(next_pr) else np.nan

            # -------------------------------
            # FLAGS
            # -------------------------------
            long_pr = int(np.isfinite(pr) and pr > 200)
            short_pr = int(np.isfinite(pr) and pr < 120)

            beat_rows.append({
                "record": record,
                "lead": lead,
                "r_sample": int(b["r_sample"]),

                "pr_interval_ms": pr,
                "rr_prev": rr_prev,
                "rr_next": rr_next,

                "delta_pr_prev": delta_pr_prev,
                "delta_pr_next": delta_pr_next,

                "long_pr": long_pr,
                "short_pr": short_pr,

                "is_conducted": int(b["is_conducted"]),
                "is_dropped": int(b["is_dropped"]),
            })

        if len(beats) < MIN_BEATS_SEQUENCE:
            continue

        # -------------------------------------------------
        # 🔵 Beat-Level
        # -------------------------------------------------       

        seq_feat = extract_temporal_pr_features(beats, fs=FS)

        if seq_feat is not None:

            # -----------------------------------
            # STORE ALL BEATS (FULL TRACE)
            # -----------------------------------
            beats_serializable = []

            for b in beats:
                beats_serializable.append({
                    "beat_index": b["beat_index"],
                    "r_sample": b["r_sample"],
                    "p_on": b["p_on_sample"],
                    "qrs_on": b["qrs_on_sample"],
                    "pr": b["pr_interval_ms"],
                    "is_conducted": b["is_conducted"],
                    "is_dropped": b["is_dropped"],
                })

            sequence_rows.append({
                "record": record,
                "lead": lead,

                # 🔴 NEW
                "beats": beats_serializable,

                "n_beats": seq_feat["n_beats"],
                "n_conducted": seq_feat["n_conducted"],
                "conduction_ratio": seq_feat["conduction_ratio"],

                "pr_mean_ms": seq_feat["pr_mean_ms"],
                "pr_std_ms": seq_feat["pr_std_ms"],

                "delta_pr_mean": seq_feat["delta_pr_mean"],
                "delta_pr_std": seq_feat["delta_pr_std"],

                "n_progressive_pairs": seq_feat["n_progressive_pairs"],
                "max_progressive_run": seq_feat["max_progressive_run"],

                "has_drop": seq_feat["has_drop"],
                "stable_pr_before_drop": seq_feat["stable_pr_before_drop"],

                "long_pr_fraction": seq_feat["long_pr_fraction"],
                "short_pr_fraction": seq_feat["short_pr_fraction"],
                "causal_segments": seq_feat["causal"],
                "n_dropped": seq_feat["n_dropped"],
                "pp_std_ms": seq_feat["pp_std_ms"],
                "pp_mean_ms": seq_feat["pp_mean_ms"],
            })
    # =====================================================
    # APPLY LFs PER SCALE
    # =====================================================
    if beat_rows:

        df_beat = pd.DataFrame(beat_rows)

        df_beat.to_csv(
            os.path.join(OUT_BEAT, f"{record}.csv"),
            index=False
        )
    if sequence_rows:

        df_seq = pd.DataFrame(sequence_rows)
        df_seq["beats"] = df_seq["beats"].apply(json.dumps)

        applier = PandasLFApplier(PR_AV_LFS["sequence_head"])
        L = applier.apply(df_seq, progress_bar=False)

        # =====================================================
        # STORE INDIVIDUAL LF OUTPUTS
        # =====================================================

        for i, lf in enumerate(PR_AV_LFS["sequence_head"]):
            df_seq[lf.name] = L[:, i]


        df_seq.to_csv(
            os.path.join(OUT_SEQUENCE, f"{record}.csv"),
            index=False,
        )

print("\n✅ Multi-scale PR / AV dataset built successfully!")
