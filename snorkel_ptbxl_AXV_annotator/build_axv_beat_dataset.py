# =========================================================
# snorkel_ptbxl_AXV_annotator/build_axv_beat_dataset.py
# =========================================================
# AXV beat dataset (Axis/Voltage) -- same role as snorkel_ptbxl_QRS_annotator/build_qrs_beat_dataset.py
#
# Differences to the QRS beat dataset:
#   - one beat = the same 0.6 s window in ALL 12 leads (centred on the beat's reference sample)
#   - amplitudes stay in mV: per lead only the window median is subtracted (as in the QRS family),
#     there is NO per-beat scaling -- otherwise axis/voltage information would be removed
#   - the 5 mask channels are constant over the window (record-level predicates, as in the PR/AV family)
#
# MODEL INPUT (17 x 60):
#   0..11   ECG leads I ... V6 (mV, baseline-free)
#   12..16  teacher probabilities lad, rad, lvh_voltage, low_voltage, prwp
#           (Level-2 label + confidence -> positive: conf, negative: 1 - conf, uncertain: 0.5)
#   modes for the embedder:  full = [0:17]   no_mask = [0:12]   mask_only = [12:17]
#
# All folds are written (strat_fold in the metadata); the embedder selects folds 1-8 itself.
#
# Run from the project root:
#   python snorkel_ptbxl_AXV_annotator/build_axv_beat_dataset.py
import os
import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================
PTBXL_ROOT = "./ptbxl"
PTBXL_DB = "./ptbxl/ptbxl_database.csv"

PROB_FILE = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_probabilities.csv"
OUT_SIGNAL = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_dataset.npy"
OUT_META = "snorkel_ptbxl_AXV_annotator/outputs/axv_beat_metadata.csv"

FS = 100
BEAT_LEN_SEC = 0.6
BEAT_LEN = int(BEAT_LEN_SEC * FS)
HALF = BEAT_LEN // 2
AMP_SCALE_MV = 1.0          # fixed scale for ALL beats (1 mV -> 1.0); never per beat
N_LEADS = 12

TASKS = ["lad", "rad", "lvh_voltage", "low_voltage", "prwp"]
N_CH = N_LEADS + len(TASKS)

META_KEEP = ["q_on", "q_off", "dur_ms", "rr_prev_ms", "morph_corr", "axis_net_deg", "axis_area_deg",
             "sokolow_mv", "cornell_mv", "ravl_mv", "limb_pp_max", "prec_pp_max", "r_V1", "r_V2", "r_V3", "r_V4"]


# =========================================================
# LEVEL-2 LABEL + CONFIDENCE -> TEACHER PROBABILITY (as in the QRS family)
# =========================================================
def label_conf_to_teacher(label, confidence):
    if pd.isna(label) or pd.isna(confidence):
        return 0.5
    label = int(label)
    if label == 1:
        return float(confidence)
    if label == 0:
        return 1.0 - float(confidence)
    return 0.5


def main():
    meta = pd.read_csv(PTBXL_DB)
    record_to_path = {os.path.basename(r.filename_lr): r.filename_lr for _, r in meta.iterrows()}
    record_to_fold = {os.path.basename(r.filename_lr): int(r.strat_fold) for _, r in meta.iterrows()}
    record_to_patient = {os.path.basename(r.filename_lr): r.patient_id for _, r in meta.iterrows()}

    df = pd.read_csv(PROB_FILE)
    print(f"{len(df):,} beats in {PROB_FILE}")

    print("\n=== LEVEL-2 SUPERVISION CHECK ===")
    for task in TASKS:
        print(f"\nbeat_weak_{task}")
        print(df[f"beat_weak_{task}"].value_counts(dropna=False).sort_index().to_string())

    # beats whose window fits into the record (PTB-XL records100: 1000 samples; ICBEB: n_samples per record)
    n_samples = meta["n_samples"] if "n_samples" in meta else pd.Series(1000, index=meta.index)
    record_to_len = dict(zip(meta.filename_lr.map(os.path.basename), n_samples.astype(int)))
    ok = (df.ref_sample - HALF >= 0) & df.record.isin(record_to_path)
    ok &= df.ref_sample + HALF <= df.record.map(record_to_len)
    df = df[ok].reset_index(drop=True)
    n = len(df)
    print(f"\n{n:,} beats with a full {BEAT_LEN_SEC:.1f} s window")

    # write straight into a memory-mapped .npy (about 1 GB; avoids holding a list of arrays in RAM)
    os.makedirs(os.path.dirname(OUT_SIGNAL), exist_ok=True)
    signals = np.lib.format.open_memmap(OUT_SIGNAL, mode="w+", dtype=np.float32, shape=(n, N_CH, BEAT_LEN))

    rows = []
    beat_id = 0
    n_skip_rec = 0
    print("🚀 Building AXV beat-level dataset (12 leads, mV)")
    for record, df_rec in tqdm(df.groupby("record", sort=False)):
        try:
            wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, record_to_path[record]))
            ecg = np.nan_to_num(wf.p_signal.T.astype(np.float32))          # (12, T) mV
        except Exception as e:
            print(f"⚠️ Skipping {record}: {e}")
            n_skip_rec += 1
            continue
        fold = record_to_fold.get(record, -1)

        for _, b in df_rec.iterrows():
            center = int(b.ref_sample)
            start, end = center - HALF, center + HALF
            if end > ecg.shape[1]:
                continue
            snippet = ecg[:, start:end]
            snippet = (snippet - np.median(snippet, axis=1, keepdims=True)) / AMP_SCALE_MV

            beat = np.empty((N_CH, BEAT_LEN), dtype=np.float32)
            beat[:N_LEADS] = snippet
            row = {"beat_id": beat_id, "record": record, "ecg_id": int(b.ecg_id),
                   "patient_id": record_to_patient.get(record), "strat_fold": fold,
                   "beat_idx": int(b.beat_idx), "center_sample": center,
                   "beat_start_sample": start, "beat_end_sample": end}
            for k, task in enumerate(TASKS):
                lab = b[f"beat_weak_{task}"]
                p = label_conf_to_teacher(lab, b[f"beat_weak_{task}_confidence"])
                beat[N_LEADS + k] = p                                         # constant over the window
                row[f"p_{task}"] = p                                          # teacher (Level-2), as in QRS
                row[f"is_{task}"] = -1 if pd.isna(lab) else int(lab)          # 1 / 0 / -1 uncertain
                row[f"lm_p_{task}"] = b.get(f"p_{task}", np.nan)              # LabelModel, for reference
            labs = [row[f"is_{t}"] for t in TASKS]
            # normal AXV = confidently negative for all five predicates (cf. "narrow" in the QRS family)
            row["is_axv_normal"] = 1 if all(v == 0 for v in labs) else (0 if any(v == 1 for v in labs) else -1)
            for c in META_KEEP:
                row[c] = b[c]

            signals[beat_id] = beat
            rows.append(row)
            beat_id += 1

    signals.flush()
    beat_df = pd.DataFrame(rows)
    if beat_id < n:
        # some records could not be read: rewrite the array without the unused tail
        trimmed = np.array(signals[:beat_id])
        del signals
        np.save(OUT_SIGNAL, trimmed)
        print(f"⚠️ {n - beat_id} beats not written ({n_skip_rec} unreadable records); array trimmed")
    beat_df.to_csv(OUT_META, index=False)

    print("\n✅ Saved AXV beat dataset")
    print(f"   Signals: ({beat_id}, {N_CH}, {BEAT_LEN})  -> {OUT_SIGNAL}")
    print(f"   Beats:   {len(beat_df):,}  -> {OUT_META}")

    # =====================================================
    # STATS
    # =====================================================
    print("\n=== Label coverage (beats) ===")
    for col in [f"is_{t}" for t in TASKS] + ["is_axv_normal"]:
        valid = beat_df[col] >= 0
        if valid.any():
            print(f"{col:18s} {valid.sum():,} labeled (pos rate={beat_df.loc[valid, col].mean():.3f})")
        else:
            print(f"{col:18s} no labels")
    tr = beat_df.strat_fold.between(1, 8)
    print(f"\ntraining beats (folds 1-8): {tr.sum():,} | records: {beat_df.loc[tr, 'record'].nunique():,}")
    amp = np.abs(np.asarray(np.load(OUT_SIGNAL, mmap_mode="r")[:2000, :N_LEADS])).max(axis=2)
    print(f"sanity: per-lead max |amplitude| in the first 2000 beats: median {np.median(amp):.2f} mV, "
          f"q99 {np.quantile(amp, 0.99):.2f} mV  (should look like mV, not like unit-scaled values)")


if __name__ == "__main__":
    main()