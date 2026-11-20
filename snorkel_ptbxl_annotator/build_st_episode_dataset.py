import os
import numpy as np
import pandas as pd
import wfdb
import ast
from tqdm import tqdm
from collections import defaultdict

# =========================================================
# CONFIG
# =========================================================
PTBXL_ROOT = "./ptbxl"
PTBXL_DB   = "./ptbxl/ptbxl_database.csv"
SCP_META   = "./ptbxl/scp_statements.csv"

PROB_FILE  = "snorkel_ptbxl_annotator/outputs/st_probabilistic_labels_delineation.csv"

OUT_SIGNAL = "snorkel_ptbxl_annotator/outputs/st_episode_dataset.npy"
OUT_META   = "snorkel_ptbxl_annotator/outputs/st_episode_metadata.csv"

FS = 100
EPISODE_LEN_SEC = 1.50
EPISODE_LEN = int(EPISODE_LEN_SEC * FS)

STRIDE_SAMPLES = int(0.5 * FS)   # 50
MIN_CONF = 0.65       # ← softer than classifier logic

MIN_CONSECUTIVE_BEATS = 2

# =========================================================
# LOAD DATA
# =========================================================
meta = pd.read_csv(PTBXL_DB)
df_prob = pd.read_csv(PROB_FILE)
scp_df = pd.read_csv(SCP_META)
print(df_prob.p_none.unique(), df_prob.p_st_up.unique(), df_prob.p_st_down.unique())
print(df_prob[df_prob.p_none > 0.35][["p_none", "p_st_up", "p_st_down", "record", "lead"]].head(30))

scp_mapping = (
    scp_df.set_index("Unnamed: 0")["diagnostic_class"]
    .dropna()
    .to_dict()
)

signals = []
episodes = []
episode_id = 0
def get_superclass(row):
    try:
        codes = ast.literal_eval(row["scp_codes"])
        for c in codes:
            if c in scp_mapping:
                return scp_mapping[c]
    except Exception:
        pass
    return "NORM"

meta["diagnostic_super"] = meta.apply(get_superclass, axis=1)

print("🚀 Building prototype-learning episodes")
for _, row_meta in tqdm(meta.iterrows(), total=len(meta)):

    record = os.path.basename(row_meta.filename_lr)

    df_rec = df_prob[df_prob.record == record]
    if df_rec.empty:
        continue

    try:
        wf = wfdb.rdrecord(os.path.join(PTBXL_ROOT, row_meta.filename_lr))
        ecg = wf.p_signal.T   # (12, T)
    except Exception:
        continue

    # =====================================================
    # PER LEAD
    # =====================================================
    for lead in range(12):

        beats = (
            df_rec[df_rec.lead == lead]
            .sort_values("st_center_sample")
        )

        if beats.empty:
            continue

        centers = beats.st_center_sample.values
        starts  = beats.st_start_sample.values
        ends    = beats.st_end_sample.values

        half = EPISODE_LEN // 2

        # =================================================
        # Create episode per beat center
        # =================================================
        for i in range(len(beats)):

            center = int(centers[i])

            start = center - half
            end   = center + half

            if start < 0:
                start, end = 0, EPISODE_LEN

            if end > ecg.shape[1]:
                end = ecg.shape[1]
                start = end - EPISODE_LEN

            snippet = ecg[lead, start:end].astype(np.float32)

            # =============================================
            # Robust normalization
            # =============================================
            baseline = np.median(snippet[: int(0.2 * EPISODE_LEN)])
            mad = np.median(np.abs(snippet - baseline)) + 1e-6
            snippet = (snippet - baseline) / mad

            # =============================================
            # Aggregate probabilities inside episode
            # =============================================
            inside = beats[
                (beats.st_center_sample >= start) &
                (beats.st_center_sample <= end)
            ]

            if inside.empty:
                continue

            p_up   = inside.p_st_up.mean()
            p_down = inside.p_st_down.mean()
            p_none = inside.p_none.mean()

            max_prob = max(p_up, p_down, p_none)
            label_idx = np.argmax([p_none, p_down, p_up])
            label = ["none", "down", "up"][label_idx]

            # Confidence filter
            if label != "none" and max_prob < MIN_CONF:
                continue
            elif label == "none" and max_prob < 0.4:
                continue

            # =============================================
            # Optional: enforce persistence at episode level
            # =============================================
            if label == "up":
                if beats.iloc[i].max_up_run < MIN_CONSECUTIVE_BEATS:
                    continue

            if label == "down":
                if beats.iloc[i].max_down_run < MIN_CONSECUTIVE_BEATS:
                    continue

            signals.append(snippet)
            local_st_start = starts[i] - start
            local_st_end   = ends[i]   - start

            local_st_start = max(0, local_st_start)
            local_st_end   = min(EPISODE_LEN, local_st_end)

            episodes.append({
                "episode_id": episode_id,
                "record": record,
                "lead": lead,
                "center_sample": center,
                "episode_start": start,
                "episode_end": end,

                "episode_st_start_sample": local_st_start,
                "episode_st_end_sample": local_st_end,

                "p_up": p_up,
                "p_down": p_down,
                "p_none": p_none,

                "label": label,
                "diagnostic_super": row_meta.diagnostic_super,

                "patient_id": row_meta.patient_id,
                "strat_fold": row_meta.strat_fold,
            })

            episode_id += 1

signals = np.stack(signals)

pd.DataFrame(episodes).to_csv(OUT_META, index=False)
np.save(OUT_SIGNAL, signals)

print("✅ Dataset saved:", signals.shape)
episode_df = pd.DataFrame(episodes)

print("\n=== ST Dataset stats ===")

total = len(episode_df)

for cls in ["up", "down", "none"]:
    n = (episode_df["label"] == cls).sum()
    frac = n / total if total > 0 else 0.0

    print(f"{cls}: {n:,} ({frac:.3f})")
