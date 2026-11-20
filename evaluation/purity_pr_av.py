# ============================================================
# PR/AV SEMANTIC NEIGHBORHOOD PURITY  -  all modes in one run
# Record-level deduplication, three ways of handling unknown neighbours
#
# For every MODE in MODES (full | no_mask | mask_only):
#   brute-force cosine retrieval against that mode's vector store with
#   record-level dedup. Queries are prepared exactly like the store in
#   build_pr_av_vector_store.py: NaN cleaning, MODE channel slicing, the
#   mask_only empty-mask filter, one clean forward pass (QUERY_AUGMENT = False).
#   QUERY_AUGMENT = True restores the averaged augmented views of
#   evaluate_pr_av_retrieval.py.
#
# Weak-label purity is reported three ways (unknown = weak label -1):
#
#   label_purity          unknown neighbour is ignored      (as before)
#   label_purity_strict   unknown neighbour counts as wrong   -> lower bound
#   label_purity_lenient  unknown neighbour counts as right   -> upper bound
#
# Each variant has its own chance level (what a random neighbour would
# score under the same rule); enrichment = purity / chance.
#
# Also reports: neighbour label coverage, lead purity,
# SCP-diagnosis-group purity, lift, and a side-by-side comparison of
# the modes at the end.
# ============================================================

import os
import sys
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from collections import defaultdict
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================

MODES = ["full", "noweak", "mask_only"]

# weights / store tag -> input channels and model setup ("noweak": ECG only like no_mask, trained without weak labels)
ARCH = {"noweak": "no_mask"}
arch = lambda mode: ARCH.get(mode, mode)
SEED = 0                                   # fixes the augmentation -> reproducible neighbours

# project root: $PROTO_ROOT, or the repository root (parent folder of evaluation/)
PROJECT_ROOT = os.environ.get("PROTO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


def root_path(relative):
    return os.path.join(PROJECT_ROOT, relative)


SIGNAL_FILE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/outputs/pr_rhythm_dataset.npy"
)
META_FILE = root_path(
    "snorkel_ptbxl_PR_AV_annotator/outputs/pr_rhythm_metadata.csv"
)
OUT_DIR = root_path("snorkel_ptbxl_PR_AV_annotator/outputs/purity")
os.makedirs(OUT_DIR, exist_ok=True)


def vector_store_dir(mode):
    return root_path(f"snorkel_ptbxl_PR_AV_annotator/outputs/vector_store/{mode}")


def model_file(mode):
    return root_path(
        f"snorkel_ptbxl_PR_AV_annotator/outputs/embeddings/"
        f"pr_av_rhythm_embedder_{mode}.pt"
    )


EMBED_DIM = 128
K_VALUES = [5, 10]
N_AUG = 5
QUERY_AUGMENT = False     # False = queries embedded like the store (clean, one pass)
TRAIN_FOLDS = set(range(1, 9))
QUERY_FOLDS = {10}        # fold 9 selects the checkpoint during training -> keep it out
                          # ({9, 10} = same queries as the earlier runs)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PTBXL_DB = root_path("./ptbxl/ptbxl_database.csv")

PREDICATES = {
    "normal": "y_normal",
    "first_deg_avb": "y_first_deg_avb",
    "wenckebach": "y_wenckebach",
    "mobitz_ii": "y_mobitz_ii",
    "high_grade_block": "y_high_grade_block",
    "short_pr": "y_short_pr",
}
VALIDATED = {"normal", "first_deg_avb"}      # macro average only over these

K_MAX = max(K_VALUES)
SEARCH_POOL = 2000

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================================
# MODEL IMPORT
# ============================================================

from snorkel_ptbxl_PR_AV_annotator.models.pr_av_rhythm_embedder import (
    PRAVRhythmEncoder
)

# ============================================================
# SHARED DATA (loaded once for all modes)
# ============================================================

print("=" * 70)
print("Loading PR/AV purity evaluation data")
print("=" * 70)

signals = np.load(SIGNAL_FILE, mmap_mode="r")
full_meta = pd.read_csv(META_FILE)

print("\nSignals:", signals.shape)
print("Full metadata:", full_meta.shape)

assert len(full_meta) == len(signals), (
    f"Full metadata ({len(full_meta)}) != signals ({len(signals)})"
)
required_full = ["record", "strat_fold", "lead"] + list(PREDICATES.values())
for c in required_full:
    assert c in full_meta.columns, f"Missing required column in full metadata: {c}"

# ------------------------------------------------------------
# SCP diagnosis groups
# ------------------------------------------------------------

def scp_group(codes):
    k = set(codes)
    for g in ("3AVB", "2AVB", "1AVB", "WPW", "AFIB"):
        if g in k:
            return g
    return "NORM" if ("NORM" in k and k <= {"NORM", "SR"}) else np.nan

_db = pd.read_csv(PTBXL_DB)
_db["record"] = _db["filename_lr"].apply(os.path.basename)
SCP_GROUP = dict(zip(_db["record"], _db["scp_codes"].apply(lambda s: scp_group(ast.literal_eval(s)))))
full_meta["scp_group"] = full_meta["record"].map(SCP_GROUP)
print("\nscp_group counts (full):", full_meta["scp_group"].value_counts().to_dict())

full_records = full_meta["record"].to_numpy()
full_leads = full_meta["lead"].to_numpy()
full_y = {n: full_meta[c].to_numpy() for n, c in PREDICATES.items()}
full_grp = full_meta["scp_group"].to_numpy()

# ------------------------------------------------------------
# Query segments (same for every mode)
# ------------------------------------------------------------

assert not (QUERY_FOLDS & TRAIN_FOLDS), "query folds overlap the training folds"
test_mask = full_meta["strat_fold"].isin(QUERY_FOLDS)
test_indices = np.flatnonzero(test_mask.to_numpy())
test_records = set(full_records[test_indices])

print("\nTotal PR/AV segments:", len(full_meta))
print("Test queries:", len(test_indices))
print("Test records:", len(test_records))

# ============================================================
# PER-MODE HELPERS
# ============================================================

def load_store(mode):
    """Vector-store metadata (with y_* and scp_group) + normalized embeddings."""
    d = vector_store_dir(mode)
    train_meta = pd.read_csv(os.path.join(d, "pr_av_metadata.csv"))
    train_embeddings = np.load(os.path.join(d, "pr_av_embeddings.npy")).astype(np.float32)

    print("Train metadata:", train_meta.shape)
    print("Train embeddings:", train_embeddings.shape)
    assert len(train_meta) == len(train_embeddings), (
        f"Train metadata ({len(train_meta)}) != train embeddings ({len(train_embeddings)})"
    )

    # the vector-store metadata may not carry the y_* columns -> take them from the full metadata
    missing = [c for c in PREDICATES.values() if c not in train_meta.columns]
    if missing:
        n_before = len(train_meta)
        train_meta = train_meta.merge(
            full_meta[["record", "lead"] + missing], on=["record", "lead"], how="left"
        )
        assert len(train_meta) == n_before, "record/lead is not unique in the full metadata"
    for c in ["record", "lead"] + list(PREDICATES.values()):
        assert c in train_meta.columns and train_meta[c].notna().all(), f"bad column in train metadata: {c}"

    assert not (test_records & set(train_meta["record"])), "test-fold records found in the vector store"

    train_meta["scp_group"] = train_meta["record"].map(SCP_GROUP)

    norms = np.linalg.norm(train_embeddings, axis=1, keepdims=True)
    return train_meta, train_embeddings / np.maximum(norms, 1e-12)


def load_model(mode):
    model = PRAVRhythmEncoder(
        embed_dim=EMBED_DIM,
        proj_dim=EMBED_DIM,
        mode=arch(mode)
    ).to(DEVICE)
    model.load_state_dict(torch.load(model_file(mode), map_location=DEVICE))
    model.eval()
    return model


def augment(batch, mode):
    """Identical to evaluate_pr_av_retrieval.py (only used if QUERY_AUGMENT)."""

    mode = arch(mode)

    batch = batch.clone()

    for i in range(batch.size(0)):

        shift = torch.randint(-10, 11, (1,)).item()

        if mode == "no_mask":

            ecg = batch[i]
            scale = np.random.uniform(0.9, 1.1)
            ecg = ecg * scale
            noise_std = 0.01 * ecg.std()
            ecg = ecg + noise_std * torch.randn_like(ecg)
            ecg = torch.roll(ecg, shift, dims=-1)
            batch[i] = ecg

        elif mode == "mask_only":

            masks = batch[i]
            masks = torch.roll(masks, shift, dims=-1)
            batch[i] = masks

        else:

            ecg = batch[i, 0:1]
            masks = batch[i, 1:]
            scale = np.random.uniform(0.9, 1.1)
            ecg = ecg * scale
            noise_std = 0.01 * ecg.std()
            ecg = ecg + noise_std * torch.randn_like(ecg)
            ecg = torch.roll(ecg, shift, dims=-1)
            masks = torch.roll(masks, shift, dims=-1)
            batch[i, 0:1] = ecg
            batch[i, 1:] = masks

    return batch


def embed_query(model, x, lead, mode, n=N_AUG):
    """x: already mode-sliced numpy array, shape (C, T).
    QUERY_AUGMENT = False: one clean pass, exactly how build_pr_av_vector_store.py
    embeds the store. True: average of n augmented views (old behaviour)."""
    
    mode = arch(mode)

    x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    lead_tensor = torch.tensor([lead], device=DEVICE)

    if not QUERY_AUGMENT:
        with torch.no_grad():
            z, _ = model(x_tensor.to(DEVICE), lead_tensor)
        return F.normalize(z, dim=1).cpu().numpy()[0]

    zs = []
    for _ in range(n):
        xa = augment(x_tensor.clone(), mode).to(DEVICE)
        with torch.no_grad():
            z, _ = model(xa, lead_tensor)
            zs.append(F.normalize(z, dim=1))

    z_mean = F.normalize(torch.stack(zs).mean(0), dim=1)
    return z_mean.cpu().numpy()[0]


def build_query_input(idx, mode):
    """NaN cleaning + mode-dependent channel slicing, identical to
    build_pr_av_vector_store.py and the training script."""
    mode = arch(mode)
    x = np.nan_to_num(signals[idx], nan=0.0, posinf=0.0, neginf=0.0)
    if mode == "no_mask":
        x = x[:1]
    elif mode == "mask_only":
        x = x[1:]
    return x


def retrieve_unique_records(sims, train_codes, query_code, k):
    sims = sims.copy()
    sims[train_codes == query_code] = -np.inf          # never the query's own record
    pool = np.argpartition(-sims, SEARCH_POOL)[:SEARCH_POOL]
    pool = pool[np.argsort(-sims[pool])]
    selected, seen = [], set()
    for idx in pool:
        if not np.isfinite(sims[idx]):
            break
        code = train_codes[idx]
        if code in seen:
            continue
        seen.add(code)
        selected.append(idx)
        if len(selected) == k:
            break
    return np.asarray(selected, dtype=int)


def ratio(a, n):
    return a / n if n > 0 else np.nan


def new_stats():
    s = {"N": 0}
    for k in K_VALUES:
        for m in ("agree", "n", "unk", "tot",
                  "lead_agree", "lead_n", "grp_agree", "grp_n"):
            s[f"{m}_{k}"] = 0
    return s

# ============================================================
# ONE MODE
# ============================================================

def evaluate_mode(mode):

    print("\n" + "#" * 70)
    print(f"# MODE: {mode}")
    print("#" * 70)

    # reproducible per mode, independent of which modes ran before
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    train_meta, train_embeddings_norm = load_store(mode)

    print("\nLoading model:", model_file(mode))
    model = load_model(mode)
    print("Model loaded on:", DEVICE)

    train_codes, uniques = pd.factorize(train_meta["record"])
    code_of = {r: i for i, r in enumerate(uniques)}
    train_leads = train_meta["lead"].to_numpy()
    train_y = {n: train_meta[c].to_numpy() for n, c in PREDICATES.items()}
    train_grp = train_meta["scp_group"].to_numpy()

    print("\n" + "=" * 70)
    print("WEAK LABEL COVERAGE (pos / neg / unknown)")
    print("=" * 70)
    for name, col in PREDICATES.items():
        q = full_meta.loc[test_indices, col].value_counts().reindex([1, 0, -1], fill_value=0)
        s = train_meta[col].value_counts().reindex([1, 0, -1], fill_value=0)
        print(f"{name:18s} test {q[1]:>7,} / {q[0]:>7,} / {q[-1]:>7,} | "
              f"store {s[1]:>7,} / {s[0]:>7,} / {s[-1]:>7,}")

    # --------------------------------------------------------
    # chance levels (what a random store neighbour would score)
    #   conditional (label_purity):  base_rate
    #   strict:                      base_rate * known_rate
    #   lenient:                     base_rate * known_rate + (1 - known_rate)
    # --------------------------------------------------------
    base_rate, known_rate = {}, {}
    for name in PREDICATES:
        v = train_y[name]
        known = np.isin(v, (0, 1))
        known_rate[name] = float(known.mean())
        v = v[known]
        base_rate[name] = {1: float(np.mean(v == 1)) if len(v) else np.nan,
                           0: float(np.mean(v == 0)) if len(v) else np.nan}

    def chance_levels(name, c):
        b, q = base_rate[name][c], known_rate[name]
        return {"conditional": b, "strict": b * q, "lenient": b * q + (1 - q)}

    # --------------------------------------------------------
    # main retrieval loop
    #   agree  neighbours with the query's label
    #   n      labelled neighbours        (denominator of label_purity)
    #   unk    unknown neighbours
    #   tot    all neighbours = N * k     (denominator of strict / lenient)
    # --------------------------------------------------------
    class_stats = defaultdict(new_stats)
    query_rows = []
    nn_query_idx = []
    nn_neighbors = []

    print("\n" + "=" * 70)
    print(f"RUNNING PR/AV SEMANTIC NEIGHBORHOOD PURITY (mode = {mode}, seed = {SEED}, "
          f"query folds = {sorted(QUERY_FOLDS)}, query augment = {QUERY_AUGMENT})")
    print("=" * 70)

    for query_idx in tqdm(test_indices, desc=f"PR/AV queries [{mode}]"):

        q_rec = full_records[query_idx]
        q_lead = int(full_leads[query_idx])
        q_grp = full_grp[query_idx]
        q_y = {n: int(full_y[n][query_idx]) for n in PREDICATES}

        # unknown for every predicate -> nothing to evaluate (skip before embedding)
        if not any(v in (0, 1) for v in q_y.values()):
            continue

        x = build_query_input(query_idx, mode)

        # same filter as build_pr_av_vector_store.py: mask_only drops segments without masks
        if mode == "mask_only" and not x.sum() > 0:
            continue

        qemb = embed_query(model, x, q_lead, mode)
        qemb = qemb / max(np.linalg.norm(qemb), 1e-12)

        sims = train_embeddings_norm @ qemb
        nn = retrieve_unique_records(sims, train_codes, code_of.get(q_rec, -1), K_MAX)
        if len(nn) < K_MAX:
            continue

        nn_query_idx.append(int(query_idx))
        nn_neighbors.append(nn)

        row = {"query_idx": int(query_idx), "record": q_rec, "lead": q_lead, "scp_group": q_grp}

        for name, c in q_y.items():
            if c in (0, 1):
                class_stats[(name, c)]["N"] += 1
                row[f"{name}_query"] = c

        for k in K_VALUES:
            nk = nn[:k]

            # lead purity
            lead_agree = int(np.sum(train_leads[nk] == q_lead))
            row[f"lead_purity@{k}"] = lead_agree / k

            # SCP-group purity (neighbours with unknown group are excluded)
            grp_agree, grp_n, grp_ok = 0, 0, False
            if isinstance(q_grp, str):
                gv = train_grp[nk]
                gvalid = np.array([isinstance(g, str) for g in gv])
                grp_n = int(gvalid.sum())
                if grp_n > 0:
                    grp_agree = int(np.sum(gv[gvalid] == q_grp))
                    grp_ok = True
            row[f"group_purity@{k}"] = grp_agree / grp_n if grp_ok else np.nan

            for name, c in q_y.items():
                if c not in (0, 1):
                    continue
                st = class_stats[(name, c)]
                st[f"lead_agree_{k}"] += lead_agree
                st[f"lead_n_{k}"] += k
                if grp_ok:
                    st[f"grp_agree_{k}"] += grp_agree
                    st[f"grp_n_{k}"] += grp_n

                vals = train_y[name][nk]
                valid = np.isin(vals, (0, 1))
                a = int(np.sum(vals == c))           # c is 0/1, so -1 never matches
                n_valid = int(valid.sum())
                n_unk = k - n_valid

                st[f"agree_{k}"] += a
                st[f"n_{k}"] += n_valid
                st[f"unk_{k}"] += n_unk
                st[f"tot_{k}"] += k

                row[f"{name}_purity@{k}"] = a / n_valid if n_valid > 0 else np.nan
                row[f"{name}_purity_strict@{k}"] = a / k
                row[f"{name}_purity_lenient@{k}"] = (a + n_unk) / k

        query_rows.append(row)

    query_df = pd.DataFrame(query_rows)
    print("\nEvaluated queries:", len(query_df))

    # save neighbours right away: the expensive part is done
    nn_path = os.path.join(OUT_DIR, f"pr_av_neighbors_{mode}.npz")
    np.savez(nn_path,
             query_idx=np.asarray(nn_query_idx, dtype=np.int64),
             neighbors=np.stack(nn_neighbors).astype(np.int64))
    print("Saved neighbours:", nn_path)

    # free the GPU before the next mode
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # per-class summary (predicate x class 0/1)
    # --------------------------------------------------------
    class_rows = []
    for (name, c), st in sorted(class_stats.items()):
        ch = chance_levels(name, c)
        r = {"predicate": name, "class": c, "N": st["N"],
             "base_rate": ch["conditional"],
             "known_rate": known_rate[name],
             "chance_strict": ch["strict"],
             "chance_lenient": ch["lenient"]}
        for k in K_VALUES:
            p = ratio(st[f"agree_{k}"], st[f"n_{k}"])
            p_strict = ratio(st[f"agree_{k}"], st[f"tot_{k}"])
            p_lenient = ratio(st[f"agree_{k}"] + st[f"unk_{k}"], st[f"tot_{k}"])

            r[f"label_purity@{k}"] = p
            r[f"lift@{k}"] = p - ch["conditional"]
            r[f"enrichment@{k}"] = ratio(p, ch["conditional"])
            r[f"label_purity_strict@{k}"] = p_strict
            r[f"enrichment_strict@{k}"] = ratio(p_strict, ch["strict"])
            r[f"label_purity_lenient@{k}"] = p_lenient
            r[f"enrichment_lenient@{k}"] = ratio(p_lenient, ch["lenient"])
            r[f"neighbour_coverage@{k}"] = ratio(st[f"n_{k}"], st[f"tot_{k}"])
            r[f"lead_purity@{k}"] = ratio(st[f"lead_agree_{k}"], st[f"lead_n_{k}"])
            r[f"group_purity@{k}"] = ratio(st[f"grp_agree_{k}"], st[f"grp_n_{k}"])
        class_rows.append(r)
    per_class_df = pd.DataFrame(class_rows)

    # --------------------------------------------------------
    # overall per predicate (with chance level)
    # --------------------------------------------------------
    overall_rows = []
    for name in PREDICATES:
        items = [(c, class_stats[(name, c)]) for c in (0, 1) if (name, c) in class_stats]
        if not items:
            continue
        N = sum(s["N"] for _, s in items)

        def weighted_chance(kind):
            return sum(s["N"] * chance_levels(name, c)[kind] for c, s in items) / N

        r = {"predicate": name, "N": N,
             "chance": weighted_chance("conditional"),
             "chance_strict": weighted_chance("strict"),
             "chance_lenient": weighted_chance("lenient")}
        for k in K_VALUES:
            agree = sum(s[f"agree_{k}"] for _, s in items)
            n = sum(s[f"n_{k}"] for _, s in items)
            unk = sum(s[f"unk_{k}"] for _, s in items)
            tot = sum(s[f"tot_{k}"] for _, s in items)

            r[f"label_purity@{k}"] = ratio(agree, n)
            r[f"lift@{k}"] = r[f"label_purity@{k}"] - r["chance"]
            r[f"label_purity_strict@{k}"] = ratio(agree, tot)
            r[f"label_purity_lenient@{k}"] = ratio(agree + unk, tot)
            r[f"neighbour_coverage@{k}"] = ratio(n, tot)
            r[f"lead_purity@{k}"] = ratio(sum(s[f"lead_agree_{k}"] for _, s in items),
                                          sum(s[f"lead_n_{k}"] for _, s in items))
        overall_rows.append(r)
    overall_df = pd.DataFrame(overall_rows)

    # --------------------------------------------------------
    # macro average (validated predicates only)
    # --------------------------------------------------------
    macro_metrics = ("label_purity", "lift", "enrichment",
                     "label_purity_strict", "enrichment_strict",
                     "label_purity_lenient", "enrichment_lenient",
                     "neighbour_coverage", "lead_purity", "group_purity")

    macro_rows = []
    sub = per_class_df[per_class_df["predicate"].isin(VALIDATED)]
    for k in K_VALUES:
        for metric in macro_metrics:
            v = sub[f"{metric}@{k}"].dropna()
            macro_rows.append({"metric": metric, "k": k,
                               "macro_average": v.mean() if len(v) else np.nan,
                               "N_groups": len(v)})
    macro_df = pd.DataFrame(macro_rows)

        # --------------------------------------------------------
    # purity by actual diagnosis (scp_codes, independent of the weak labels)
    #   chance = store_segments / store_total
    #          = expected group purity if the neighbours were random store segments
    # --------------------------------------------------------
    gq = query_df.dropna(subset=["scp_group"])
    group_df = gq.groupby("scp_group")[[f"group_purity@{k}" for k in K_VALUES]].mean()
    group_df.insert(0, "N_queries", gq.groupby("scp_group").size())
    group_df.insert(0, "N_records", gq.groupby("scp_group")["record"].nunique())

    store_g = train_meta.dropna(subset=["scp_group"])          # store segments with a known group
    group_df["store_records"] = (store_g.groupby("scp_group")["record"].nunique()
                                 .reindex(group_df.index).astype("Int64"))
    group_df["store_segments"] = (store_g.groupby("scp_group").size()
                                  .reindex(group_df.index).astype("Int64"))
    group_df["store_total"] = len(store_g)
    group_df["chance"] = group_df["store_segments"].astype(float) / len(store_g)
    for k in K_VALUES:
        group_df[f"enrichment@{k}"] = group_df[f"group_purity@{k}"] / group_df["chance"]
    return {
        "query_level": query_df,
        "per_class": per_class_df,
        "overall": overall_df,
        "macro": macro_df,
        "by_group": group_df.reset_index(),
    }

# ============================================================
# PRINT + SAVE ONE MODE
# ============================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)
fmt = lambda x: f"{x:.4f}"


def report(mode, outputs):

    per_class_df = outputs["per_class"]

    main_cols = ["predicate", "class", "N", "base_rate"] + [
        f"{m}@{k}" for k in K_VALUES
        for m in ("label_purity", "lift", "enrichment", "lead_purity", "group_purity")
    ]
    print("\n" + "=" * 70 + f"\nPR/AV PURITY BY PREDICATE / CLASS  [{mode}]\n" + "=" * 70)
    print(per_class_df[main_cols].to_string(index=False, float_format=fmt))

    for k in K_VALUES:
        unk_cols = ["predicate", "class", "N", "known_rate",
                    f"neighbour_coverage@{k}",
                    f"label_purity@{k}", f"label_purity_strict@{k}", f"label_purity_lenient@{k}",
                    "base_rate", "chance_strict", "chance_lenient",
                    f"enrichment@{k}", f"enrichment_strict@{k}", f"enrichment_lenient@{k}"]
        print("\n" + "=" * 70 + f"\nUNKNOWN HANDLING  (k = {k})  [{mode}]  "
              "label_purity = ignored | strict = wrong | lenient = correct\n" + "=" * 70)
        print(per_class_df[unk_cols].to_string(index=False, float_format=fmt))

    print("\n" + "=" * 70 + f"\nPR/AV OVERALL BY PREDICATE  [{mode}] (chance = random-neighbour purity)\n" + "=" * 70)
    print(outputs["overall"].to_string(index=False, float_format=fmt))
    print(f"\n{'=' * 70}\nPR/AV MACRO AVERAGE over {sorted(VALIDATED)}  [{mode}]\n{'=' * 70}")
    print(outputs["macro"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nPURITY BY SCP DIAGNOSIS GROUP  [{mode}]\n" + "=" * 70)
    print(outputs["by_group"].to_string(index=False, float_format=fmt))

    print("\n" + "=" * 70 + f"\nSAVED  [{mode}]\n" + "=" * 70)
    for tag, d in outputs.items():
        path = os.path.join(OUT_DIR, f"pr_av_purity_record_deduplicated_{tag}_{mode}.csv")
        d.to_csv(path, index=False)
        print(path)

# ============================================================
# RUN ALL MODES
# ============================================================

all_per_class = []
all_by_group = []

for mode in MODES:

    if not os.path.exists(model_file(mode)) or not os.path.isdir(vector_store_dir(mode)):
        print(f"\n[skip] {mode}: model or vector store not found")
        continue

    outputs = evaluate_mode(mode)
    report(mode, outputs)

    all_per_class.append(outputs["per_class"].assign(mode=mode))
    all_by_group.append(outputs["by_group"].assign(mode=mode))

# ============================================================
# SIDE-BY-SIDE COMPARISON OF THE MODES
# ============================================================

if all_per_class:

    cmp = pd.concat(all_per_class, ignore_index=True)
    done = [m for m in MODES if m in set(cmp["mode"])]

    for k in K_VALUES:
        print("\n" + "=" * 70 + f"\nMODE COMPARISON @{k}  (weak = label_purity, "
              "enr = enrichment over chance, lead = lead_purity, grp = SCP-group purity)\n" + "=" * 70)
        wide = cmp.pivot_table(
            index=["predicate", "class"], columns="mode",
            values=["N", f"label_purity@{k}", f"enrichment@{k}",
                    f"lead_purity@{k}", f"group_purity@{k}"],
        )
        wide = wide.rename(columns={f"label_purity@{k}": "weak", f"enrichment@{k}": "enr",
                                    f"lead_purity@{k}": "lead", f"group_purity@{k}": "grp"},
                           level=0)
        wide = wide.reindex(columns=pd.MultiIndex.from_product(
            [["N", "weak", "enr", "lead", "grp"], done]))
        print(wide.to_string(float_format=fmt))

    grp_cmp = pd.concat(all_by_group, ignore_index=True)
    for k in K_VALUES:
        print("\n" + "=" * 70 + f"\nMODE COMPARISON: PURITY BY SCP DIAGNOSIS GROUP @{k}\n" + "=" * 70)
        g = grp_cmp.pivot(index="scp_group", columns="mode",
                          values=["N_records", f"group_purity@{k}", "chance", f"enrichment@{k}"])
        g = g.rename(columns={"N_records": "N_rec", f"group_purity@{k}": "grp",
                              f"enrichment@{k}": "enr"}, level=0)
        g = g.reindex(columns=pd.MultiIndex.from_product([["N_rec", "grp", "chance", "enr"], done]))
        for m in done:
            g[("N_rec", m)] = g[("N_rec", m)].astype("Int64")
        print(g.to_string(float_format=fmt))

    cmp_path = os.path.join(OUT_DIR, "pr_av_purity_mode_comparison.csv")
    cmp.to_csv(cmp_path, index=False)
    grp_path = os.path.join(OUT_DIR, "pr_av_purity_mode_comparison_by_group.csv")
    grp_cmp.to_csv(grp_path, index=False)
    print("\nSaved:", cmp_path)
    print("Saved:", grp_path)

print("\nDone.")
