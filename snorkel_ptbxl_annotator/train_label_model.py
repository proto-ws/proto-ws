import os, sys
import inspect
import numpy as np
import pandas as pd
from tqdm import tqdm
from snorkel.labeling.model import LabelModel
from snorkel.labeling import LFAnalysis

current_dir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from annotators.st_from_delineation import ST_LFS


# =========================================================
# CONFIG ─ aligned with your current pipeline
# =========================================================
EPISODE_DIR = "snorkel_ptbxl_annotator/outputs/beat_level"
PTBXL_DB    = "./ptbxl/ptbxl_database.csv"
TRAIN_FOLDS = list(range(1, 9))   # the Label Model is fitted on the training folds 1-8 only
OUT_FILE    = "snorkel_ptbxl_annotator/outputs/st_probabilistic_labels_delineation.csv"
MODEL_SAVE  = "snorkel_ptbxl_annotator/outputs/label_model_delineation_v2.pkl"

ABSTAIN    = -1
NONE       = 0
ST_DOWN    = 1
ST_UP      = 2

LABEL_MAPPING = {
    NONE:     "none",
    ST_DOWN:  "st_down",
    ST_UP:    "st_up"
}

# =========================================================
# LOAD ALL EPISODE FILES
# =========================================================
dfs = []

print("Loading episode CSVs...")
for fn in tqdm(sorted(os.listdir(EPISODE_DIR))):
    if not fn.endswith(".csv"):
        continue
    path = os.path.join(EPISODE_DIR, fn)
    try:
        df_part = pd.read_csv(path)
        dfs.append(df_part)
    except Exception as e:
        print(f"Warning: skipping {fn} ─ {e}")

if not dfs:
    raise RuntimeError("No episode CSVs found in directory")

df = pd.concat(dfs, ignore_index=True)
print(f"Total episodes loaded: {len(df):,}")


# =========================================================
# Identify labeling function columns
# =========================================================
lf_cols = [c for c in df.columns if c.startswith("lf_")]
print(f"Found {len(lf_cols)} labeling functions: {lf_cols}")

expected_lfs = {
    "lf_stable_up",
    "lf_stable_down",
    "lf_guideline_up",
    "lf_guideline_down",
    "lf_regional_up",
    "lf_regional_down",
    "lf_none_flat",
    "lf_twave_inversion",
    "lf_st_down_slope",
    "lf_st_normalized",
}
missing = expected_lfs - set(lf_cols)
if missing:
    print(f"Warning: missing expected labeling functions: {missing}")

if not lf_cols:
    raise RuntimeError("No LF columns (lf_*) found in data")

L = (
    df[lf_cols]
    .replace({np.nan: ABSTAIN})
    .astype(int)
    .values
)

# =========================================================
# FOLD ASSIGNMENT: fit only on training folds
# =========================================================
meta = pd.read_csv(PTBXL_DB)
rec2fold = {os.path.basename(f): int(k) for f, k in zip(meta.filename_lr, meta.strat_fold)}
folds = df["record"].map(rec2fold)
if folds.isna().any():
    raise RuntimeError(f"{folds.isna().sum()} beats without fold assignment")
train_mask = folds.isin(TRAIN_FOLDS).values
L_fit = L[train_mask]
print(f"\nLabel Model fit on folds {TRAIN_FOLDS}: {len(L_fit):,} of {len(L):,} beats")

# =========================================================
# LF STATISTICS ─ using actual LF objects for correct names
# =========================================================
print("\nLabeling Functions Summary:")

try:
    from annotators.st_from_delineation import ST_LFS
    lf_analysis = LFAnalysis(L=L, lfs=ST_LFS)
    print(lf_analysis.lf_summary())
    
    print("\nAggregate statistics:")
    print(f"  Coverage (any LF votes):     {lf_analysis.label_coverage():.3%}")
    print(f"  Overlap fraction:            {lf_analysis.label_overlap():.3%}")
    print(f"  Conflict fraction:           {lf_analysis.label_conflict():.3%}")
    
except Exception as e:
    print(f"Error using LFAnalysis with LF objects: {e}")
    print("Falling back to basic per-LF coverage...\n")
    
    coverage_per_lf = (L != ABSTAIN).mean(axis=0)
    count_per_lf    = (L != ABSTAIN).sum(axis=0)
    
    fallback_df = pd.DataFrame({
        "LF_name": lf_cols,
        "Coverage": coverage_per_lf,
        "Non-abstain_votes": count_per_lf
    }).round(4)
    
    print(fallback_df)
    
    overall_coverage = (L != ABSTAIN).any(axis=1).mean()
    abstain_only = (L == ABSTAIN).all(axis=1).sum()
    print(f"\nOverall coverage: {overall_coverage:.3%}")
    print(f"Abstain-only rows: {abstain_only:,} ({abstain_only / len(L):.3% if len(L) > 0 else 0:.3%})")

# =========================================================
# TRAIN LABEL MODEL ─ FIXED: use supported optimizer "adam"
# =========================================================
print("\nTraining LabelModel (3 classes)...")
label_model = LabelModel(
    cardinality=3,
    verbose=True,
    device="cpu"           # change to "cuda" if GPU available
)

label_model.fit(
    L_train=L_fit,         # training folds only; the fitted model then labels every fold
    n_epochs=3000,         # generous given low overlap → helps convergence
    lr=0.001,
    l2=0.01,
    prec_init=0.50,        # reasonable starting guess (0.7–0.85 common)
    optimizer="adam",      # ← FIXED: supported value ("sgd", "adam", "adamax")
    log_freq=200,
    seed=12345,
)

# =========================================================
# PREDICT PROBABILITIES & HARD LABELS
# =========================================================
probs = label_model.predict_proba(L)
preds = np.argmax(probs, axis=1)
pred_labels = [LABEL_MAPPING.get(p, "abstain") for p in preds]

df_out = pd.DataFrame({

    # Identity
    "record":             df["record"],
    "beat_index":         df["beat_index"],
    "lead":               df["lead"],
    "region":             df.get("region", None),
    "strat_fold":         folds.values,

    # Probabilities
    "p_none":             probs[:, NONE],
    "p_st_down":          probs[:, ST_DOWN],
    "p_st_up":            probs[:, ST_UP],

    # Hard prediction
    "pred_label":         pred_labels,

    # Confidence flags
    "pred_none":          probs[:, NONE] >= 0.5,
    "pred_st_down":       probs[:, ST_DOWN] >= 0.5,
    "pred_st_up":         probs[:, ST_UP] >= 0.5,

    # Beat features
    "st_start_sample":    df["st_start_sample"],
    "st_end_sample":      df["st_end_sample"],
    "st_center_sample":   df["st_center_sample"],

    "z_up_ratio":         df["z_up_ratio"],
    "z_down_ratio":       df["z_down_ratio"],
    "z_strength":         df["z_strength"],

    "neighbor_up_count":   df.get("neighbor_up_count", 0.0),
    "neighbor_down_count": df.get("neighbor_down_count", 0.0),

    "detected_r_sample": df["detected_r_sample"],
    "pr_start_sample": df["pr_start_sample"],
    "pr_end_sample": df["pr_end_sample"],
    
    "max_up_run": df["max_up_run"],
    "max_down_run": df["max_down_run"] ,
    # 👇 NEW FEATURES HERE
    "t_amp": df["t_amp"],
    "st_slope": df["st_slope"],
    "qrs_amp": df["qrs_amp"],
    "st_norm": df["st_norm"],
    "raw_median_st": df["raw_median_st"]
})


# =========================================================
# DIAGNOSTICS
# =========================================================
print("\nProbability distribution summary:")
print(df_out[["p_none", "p_st_down", "p_st_up"]].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]))

print("\nHard label distribution:")
print(pd.Series(pred_labels).value_counts(normalize=True))

print("\nEstimated LF accuracies (from LabelModel):")
#accuracies = label_model.get_accuracies()
#for name, acc in zip(lf_cols, accuracies):
 #   print(f"  {name:<22} : {acc:.3f}")

# =========================================================
# SAVE RESULTS & MODEL
# =========================================================
os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
df_out.to_csv(OUT_FILE, index=False)
label_model.save(MODEL_SAVE)

print(f"\n✅ Saved probabilistic labels to: {OUT_FILE}")
print(f"    Saved trained model to:     {MODEL_SAVE}")
print(f"    Output dataframe shape:     {df_out.shape}")