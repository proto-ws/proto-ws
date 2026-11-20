# snorkel_ptbxl_PR_AV_annotator/build_pr_rhythm_dataset.py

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

PROB_FILE = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/prob_labels_sequence.csv"
)

OUT_SIGNAL = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_dataset.npy"
)

OUT_META = (
    "snorkel_ptbxl_PR_AV_annotator/"
    "outputs/pr_rhythm_metadata.csv"
)

FS = 100

SIGNAL_LEN = 1000

# probability threshold for positive class
POS_THRESHOLD = 0.2

# minimum confidence for keeping sample
MIN_ANY_PROB = 0.00


CLASS_NAMES = [

    "NORMAL",

    "FIRST_DEG_AVB",

    "WENCKEBACH",

    "MOBITZ_II",

    "HIGH_GRADE_BLOCK",

    "SHORT_PR",
]


# =========================================================
# LOAD
# =========================================================

meta = pd.read_csv(PTBXL_DB)

df_prob = pd.read_csv(PROB_FILE)
PROB_COLS = [
    "prob_normal",
    "prob_first_deg_avb",
    "prob_wenckebach",
    "prob_mobitz_ii",
    "prob_high_grade_block",
    "prob_short_pr",
]

for col in PROB_COLS:
    print(f"\n===== {col} =====")
    print(df_prob[col].describe())

    print("\nQuantiles:")
    print(
        df_prob[col].quantile([
            0.00,
            0.01,
            0.05,
            0.10,
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99,
            1.00,
        ])
    )

print("Loaded PTB-XL metadata:", meta.shape)

print("Loaded probabilistic labels:", df_prob.shape)


# =========================================================
# STORAGE
# =========================================================

signals = []

dataset_rows = []

sample_id = 0


# =========================================================
# MAIN LOOP
# =========================================================

print("\n🚀 Building PR/AV rhythm dataset...\n")


for _, row_meta in tqdm(
    meta.iterrows(),
    total=len(meta)
):

    record = os.path.basename(
        row_meta.filename_lr
    )

    # -----------------------------------------------------
    # MATCH LABELS
    # -----------------------------------------------------

    df_rec = df_prob[
        df_prob.record == record
    ]

    has_weak_label = not df_rec.empty

    if not has_weak_label:
        print(f"⚠️  No probabilistic labels for record: {record}")

    # -----------------------------------------------------
    # LOAD ECG
    # -----------------------------------------------------

    try:

        wf = wfdb.rdrecord(
            os.path.join(
                PTBXL_ROOT,
                row_meta.filename_lr
            )
        )

        ecg = wf.p_signal.T.astype(np.float32)

    except Exception:
        continue

    # -----------------------------------------------------
    # SANITY
    # -----------------------------------------------------

    if ecg.shape[1] < SIGNAL_LEN:
        continue

    # =====================================================
    # PER LEAD
    # =====================================================

    for lead in range(12):

        if has_weak_label:
            df_lead = df_rec[
                df_rec.lead == lead
            ]

            if df_lead.empty:
                has_lead_label = False
            else:
                row_prob = df_lead.iloc[0]
                # no LF fired -> uniform probabilities -> treat as unknown, not as negative
                has_lead_label = bool(
                    row_prob[PROB_COLS].astype(float).max() >= POS_THRESHOLD
                )
        else:
            has_lead_label = False

        # =================================================
        # PROBABILITIES
        # =================================================

        if has_lead_label:

            probs = {

                "NORMAL":
                    float(row_prob.prob_normal),

                "FIRST_DEG_AVB":
                    float(row_prob.prob_first_deg_avb),

                "WENCKEBACH":
                    float(row_prob.prob_wenckebach),

                "MOBITZ_II":
                    float(row_prob.prob_mobitz_ii),

                "HIGH_GRADE_BLOCK":
                    float(row_prob.prob_high_grade_block),

                "SHORT_PR":
                    float(row_prob.prob_short_pr),
            }

            max_prob = max(probs.values())

            # optional filter (kept as-is)
            if max_prob < MIN_ANY_PROB:
                continue

            y = {
                cls: int(prob >= POS_THRESHOLD)
                for cls, prob in probs.items()
            }

            abnormal_sum = (
                y["FIRST_DEG_AVB"]
                + y["WENCKEBACH"]
                + y["MOBITZ_II"]
                + y["HIGH_GRADE_BLOCK"]
                + y["SHORT_PR"]
            )

            if abnormal_sum > 0:
                y["NORMAL"] = 0

            dominant_label = max(
                probs,
                key=probs.get
            )

        else:
            # UNKNOWN LABEL CASE

            probs = {
                "NORMAL": 0.0,
                "FIRST_DEG_AVB": 0.0,
                "WENCKEBACH": 0.0,
                "MOBITZ_II": 0.0,
                "HIGH_GRADE_BLOCK": 0.0,
                "SHORT_PR": 0.0,
            }

            y = {
                "NORMAL": -1,
                "FIRST_DEG_AVB": -1,
                "WENCKEBACH": -1,
                "MOBITZ_II": -1,
                "HIGH_GRADE_BLOCK": -1,
                "SHORT_PR": -1,
            }

            max_prob = np.nan
            dominant_label = "UNKNOWN"

        # =================================================
        # EXTRACT SIGNAL
        # =================================================

        signal = ecg[
            lead,
            :SIGNAL_LEN
        ].copy()

        # =================================================
        # ROBUST NORMALIZATION
        # =================================================

        baseline = np.median(signal)

        mad = (
            np.median(
                np.abs(signal - baseline)
            ) + 1e-6
        )

        signal = (
            signal - baseline
        ) / mad
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        # =================================================
        # SAVE SIGNAL
        # =================================================

        T = len(signal)

        mask_normal = np.full(
            T,
            probs["NORMAL"],
            dtype=np.float32
        )

        mask_first_deg = np.full(
            T,
            probs["FIRST_DEG_AVB"],
            dtype=np.float32
        )

        mask_wenckebach = np.full(
            T,
            probs["WENCKEBACH"],
            dtype=np.float32
        )

        mask_mobitz = np.full(
            T,
            probs["MOBITZ_II"],
            dtype=np.float32
        )

        mask_high_grade = np.full(
            T,
            probs["HIGH_GRADE_BLOCK"],
            dtype=np.float32
        )

        mask_short_pr = np.full(
            T,
            probs["SHORT_PR"],
            dtype=np.float32
        )

        multi_channel = np.stack([
            signal.astype(np.float32),
            mask_normal,
            mask_first_deg,
            mask_wenckebach,
            mask_mobitz,
            mask_high_grade,
            mask_short_pr,
        ])
        multi_channel = np.nan_to_num(
            multi_channel,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        signals.append(multi_channel)

        # =================================================
        # SAVE META
        # =================================================

        dataset_rows.append({

            "sample_id":
                sample_id,

            "record":
                record,

            "lead":
                lead,

            "patient_id":
                row_meta.patient_id,

            "strat_fold":
                row_meta.strat_fold,

            # ---------------------------------------------
            # binary labels
            # ---------------------------------------------

            "y_normal":
                y["NORMAL"],

            "y_first_deg_avb":
                y["FIRST_DEG_AVB"],

            "y_wenckebach":
                y["WENCKEBACH"],

            "y_mobitz_ii":
                y["MOBITZ_II"],

            "y_high_grade_block":
                y["HIGH_GRADE_BLOCK"],

            "y_short_pr":
                y["SHORT_PR"],

            # ---------------------------------------------
            # probabilities
            # ---------------------------------------------

            "prob_normal":
                probs["NORMAL"],

            "prob_first_deg_avb":
                probs["FIRST_DEG_AVB"],

            "prob_wenckebach":
                probs["WENCKEBACH"],

            "prob_mobitz_ii":
                probs["MOBITZ_II"],

            "prob_high_grade_block":
                probs["HIGH_GRADE_BLOCK"],

            "prob_short_pr":
                probs["SHORT_PR"],

            # ---------------------------------------------
            # metadata
            # ---------------------------------------------

            "dominant_label":
                dominant_label,

            "max_prob":
                max_prob,
        })

        sample_id += 1


# =========================================================
# FINALIZE
# =========================================================

if len(signals) == 0:

    raise RuntimeError(
        "No valid samples collected."
    )

signals = np.stack(signals)

meta_df = pd.DataFrame(dataset_rows)


# =========================================================
# SAVE
# =========================================================

np.save(
    OUT_SIGNAL,
    signals
)

meta_df.to_csv(
    OUT_META,
    index=False
)


# =========================================================
# STATS
# =========================================================

print("\n✅ Dataset saved")

print("Signals shape:", signals.shape)

print("Metadata shape:", meta_df.shape)

print("\n=== Multi-Label Distribution ===\n")

for cls in CLASS_NAMES:

    col = "y_" + cls.lower()

    pos = (meta_df[col] == 1).sum()
    neg = (meta_df[col] == 0).sum()
    unk = (meta_df[col] == -1).sum()

    print(f"\n{cls}")
    print(f"  positive : {pos:,}")
    print(f"  negative : {neg:,}")
    print(f"  unknown  : {unk:,}")

print("\nSaved files:")

print("  ", OUT_SIGNAL)

print("  ", OUT_META)