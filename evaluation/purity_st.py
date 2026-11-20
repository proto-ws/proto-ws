# ============================================================
# ST SEMANTIC NEIGHBORHOOD PURITY  -  all modes, GPU retrieval
# Record-level deduplication, same metrics as the PR/AV and QRS scripts
#
# Everything follows train_st_embedder_multilead.py:
#   - input: channel 0 = raw ECG episode, channels 1-3 = p_up / p_down / p_none
#     over [episode_st_start_sample, episode_st_end_sample)
#   - mode slicing: full = 4 channels, no_mask = ECG only, mask_only = 3 masks
#   - model: MultiLeadSTEmbedder(EMBED_DIM, mode=mode), first output z
#   - weights: outputs/embeddings/st_embedder_multilead_{mode}.pt
#
# The model class is models.st_embedder.MultiLeadSTEmbedder.
#
# For every mode, the store (train folds 1-8, known labels) and the queries
# (fold 10, known labels) are embedded clean on the GPU; neighbours come from
# a GPU similarity + top-k, the query's own record is excluded and at most
# ONE neighbour per training record is kept.
#
# ST labels are MUTUALLY EXCLUSIVE (up / down / none): purity per class,
# neighbour-label confusion, lead purity, SCP-group purity, chance levels,
# enrichment, and a mode comparison at the end.
# ============================================================

import os
import sys
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================
MODES = ["full", "noweak", "mask_only"]

# weights / store tag -> input channels and model setup ("noweak": ECG only like no_mask, trained without weak labels)
ARCH = {"noweak": "no_mask"}
arch = lambda mode: ARCH.get(mode, mode)

# project root: $PROTO_ROOT, or the repository root (parent folder of evaluation/)
PROJECT_ROOT = os.environ.get("PROTO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def root_path(relative):
    return os.path.join(PROJECT_ROOT, relative)


ST_DIR = "snorkel_ptbxl_annotator"
SIGNAL_FILE = root_path(f"{ST_DIR}/outputs/st_episode_dataset.npy")
META_FILE = root_path(f"{ST_DIR}/outputs/st_episode_metadata.csv")
PTBXL_DB = root_path("ptbxl/ptbxl_database.csv")
OUT_DIR = root_path(f"{ST_DIR}/outputs/purity")


def model_file(mode):
    return root_path(f"{ST_DIR}/outputs/embeddings/st_embedder_multilead_{mode}.pt")


EMBED_DIM = 128
LABELS = ["up", "down", "none"]          # known ST labels (as in training)

K_VALUES = [5, 10]
K_MAX = max(K_VALUES)
SEARCH_POOL = 500                        # candidates per query before the record dedup
EMBED_BATCH = 2048                       # episodes per forward pass
QUERY_BATCH = 256                        # queries per similarity block (QUERY_BATCH x store on GPU)

TRAIN_FOLDS = set(range(1, 9))
QUERY_FOLDS = {10}                       # same as PR/AV and QRS

SAVE_QUERY_LEVEL = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# SCP groups relevant for ST, checked in this order (first match wins);
# NORM = record with only NORM / SR. Edit freely.
ST_SCP_GROUPS = [
    ("STE", {"STE_"}),
    ("STD", {"STD_"}),
    ("INJ", {"INJAS", "INJAL", "INJIN", "INJLA", "INJIL"}),
    ("ISC", {"ISC_", "ISCAL", "ISCAN", "ISCAS", "ISCIL", "ISCIN", "ISCLA"}),
    ("MI",  {"AMI", "ASMI", "ALMI", "IMI", "ILMI", "IPLMI", "IPMI", "LMI", "PMI"}),
]

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ============================================================
# HELPERS
# ============================================================

def _ratio(a, n):
    return a / n if n > 0 else np.nan


def get_model_class():
    """The ST embedder class of train_st_embedder_multilead.py."""
    sys.path.insert(0, root_path(ST_DIR))
    from models.st_embedder import MultiLeadSTEmbedder
    print("Model class imported: models.st_embedder.MultiLeadSTEmbedder")
    return MultiLeadSTEmbedder


def scp_group_map():
    if not os.path.exists(PTBXL_DB):
        print(f"[warn] {PTBXL_DB} not found -> SCP-group purity is skipped")
        return {}

    def group(codes):
        k = set(codes)
        for name, group_codes in ST_SCP_GROUPS:
            if k & group_codes:
                return name
        return "NORM" if ("NORM" in k and k <= {"NORM", "SR"}) else np.nan

    db = pd.read_csv(PTBXL_DB)
    db["record"] = db["filename_lr"].apply(os.path.basename)
    return dict(zip(db["record"], db["scp_codes"].apply(lambda s: group(ast.literal_eval(s)))))

# ============================================================
# SHARED DATA (loaded once for all modes)
# ============================================================

def load_shared():
    print("=" * 70)
    print("Loading ST data")
    print("=" * 70)

    raw = np.load(SIGNAL_FILE, mmap_mode="r")
    meta = pd.read_csv(META_FILE)
    print("Signals:", raw.shape)
    print("Metadata:", meta.shape)
    assert len(meta) == len(raw), f"meta ({len(meta)}) != signals ({len(raw)})"

    T = raw.shape[-1]
    lab_code = {c: i for i, c in enumerate(LABELS)}
    labels = meta["label"].map(lab_code).fillna(-1).astype(np.int16).to_numpy()

    scp = scp_group_map()
    group_names = [g for g, _ in ST_SCP_GROUPS] + ["NORM"]
    scp_series = meta["record"].map(scp)
    grp = scp_series.map({g: i for i, g in enumerate(group_names)}).fillna(-1).astype(np.int16).to_numpy()

    folds = meta["strat_fold"].to_numpy()
    sh = {
        "raw": raw, "meta": meta, "T": T,
        "records": meta["record"].to_numpy(),
        "leads": meta["lead"].to_numpy().astype(np.int64),
        "labels": labels,
        "scp": scp_series.to_numpy(),
        "grp": grp,
        "p": np.stack([np.nan_to_num(meta[c].to_numpy(dtype=float))
                       for c in ("p_up", "p_down", "p_none")], axis=1).astype(np.float32),
        "st_start": np.clip(np.nan_to_num(meta["episode_st_start_sample"].to_numpy(dtype=float)), 0, T).astype(np.int64),
        "st_end": np.clip(np.nan_to_num(meta["episode_st_end_sample"].to_numpy(dtype=float)), 0, T).astype(np.int64),
        "store_idx": np.flatnonzero(np.isin(folds, list(TRAIN_FOLDS)) & (labels >= 0)),
        "query_idx": np.flatnonzero(np.isin(folds, list(QUERY_FOLDS)) & (labels >= 0)),
    }
    assert not (set(sh["records"][sh["store_idx"]]) & set(sh["records"][sh["query_idx"]])), \
        "query records found in the store"

    print("Store episodes (train folds, known label):", len(sh["store_idx"]))
    print("Query episodes (fold 10, known label):    ", len(sh["query_idx"]))
    print("Query records:", len(set(sh["records"][sh["query_idx"]])))
    return sh


def build_inputs(sh, idx, mode):
    """Same as build_signals() in train_st_embedder_multilead.py, then mode slicing."""
    mode = arch(mode)
    T = sh["T"]
    ecg = np.nan_to_num(np.asarray(sh["raw"][idx], dtype=np.float32)).reshape(len(idx), T)
    t = np.arange(T)[None, :]
    region = ((t >= sh["st_start"][idx, None]) & (t < sh["st_end"][idx, None])).astype(np.float32)
    p = sh["p"][idx]
    x = np.stack([ecg, region * p[:, 0:1], region * p[:, 1:2], region * p[:, 2:3]], axis=1)
    if mode == "no_mask":
        return x[:, :1]
    if mode == "mask_only":
        return x[:, 1:]
    return x


@torch.no_grad()
def embed(model, sh, idx, mode):
    """L2-normalized shared embeddings z of the given episodes, kept on the GPU."""
    out = []
    for s in range(0, len(idx), EMBED_BATCH):
        b = idx[s:s + EMBED_BATCH]
        xb = torch.tensor(build_inputs(sh, b, mode), dtype=torch.float32).to(DEVICE)
        lb = torch.tensor(sh["leads"][b], dtype=torch.long).to(DEVICE)
        res = model(xb, lb)
        z = res[0] if isinstance(res, (tuple, list)) else res
        out.append(F.normalize(z, dim=1))
    return torch.cat(out, dim=0)

# ============================================================
# ONE MODE
# ============================================================

def evaluate_mode(sh, mode, ModelClass):

    print("\n" + "#" * 70)
    print(f"# MODE: {mode}")
    print("#" * 70)
    torch.manual_seed(0)

    model = ModelClass(EMBED_DIM, mode=arch(mode)).to(DEVICE)
    model.load_state_dict(torch.load(model_file(mode), map_location=DEVICE))
    model.eval()
    print("Model:", model_file(mode))

    S, Qidx = sh["store_idx"], sh["query_idx"]

    print("Embedding store ...")
    store_t = embed(model, sh, S, mode)                              # [n_store, D] on GPU
    print("Embedding queries ...")
    query_t = embed(model, sh, Qidx, mode)

    store_codes, uniques = pd.factorize(sh["records"][S])
    code_of = {r: i for i, r in enumerate(uniques)}
    store_lab, store_leads, store_grp = sh["labels"][S], sh["leads"][S], sh["grp"][S]

    base_rate = {c: float(np.mean(store_lab == i)) for i, c in enumerate(LABELS)}

    print("\nST LABEL DISTRIBUTION   query | store")
    for i, c in enumerate(LABELS):
        print(f"{c:>6s}  query {int(np.sum(sh['labels'][Qidx] == i)):>8,}   "
              f"store {int(np.sum(store_lab == i)):>9,}  (base rate {base_rate[c]:.4f})")

    # --------------------------------------------------------
    # GPU similarity + top-k, record dedup on the CPU
    # --------------------------------------------------------
    pool = min(SEARCH_POOL, len(S) - 1)
    q_keep, nn_list = [], []
    n_short = 0

    with torch.no_grad():
        for s in range(0, len(Qidx), QUERY_BATCH):
            sims = query_t[s:s + QUERY_BATCH] @ store_t.T
            cand = torch.topk(sims, pool, dim=1).indices.cpu().numpy()   # sorted by similarity
            for row, qi in enumerate(Qidx[s:s + QUERY_BATCH]):
                c_rows = cand[row]
                codes = store_codes[c_rows]
                keep = codes != code_of.get(sh["records"][qi], -1)        # never the query's record
                c_rows, codes = c_rows[keep], codes[keep]
                _, first = np.unique(codes, return_index=True)            # one neighbour per record
                first.sort()
                nn = c_rows[first[:K_MAX]]
                if len(nn) < K_MAX:
                    n_short += 1
                    continue
                q_keep.append(qi)
                nn_list.append(nn)

    del model, store_t, query_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    Q = np.asarray(q_keep, dtype=np.int64)
    NN = np.stack(nn_list).astype(np.int64)                         # rows into the store arrays
    print(f"\nEvaluated queries: {len(Q):,}")
    print(f"Skipped (fewer than {K_MAX} distinct records in {pool} candidates): {n_short:,}")
    np.savez(os.path.join(OUT_DIR, f"st_neighbors_{mode}.npz"),
             query_idx=Q, neighbors_meta_idx=S[NN])                 # neighbours as metadata rows

    # --------------------------------------------------------
    # metrics (vectorized)
    # --------------------------------------------------------
    qy, ny = sh["labels"][Q], store_lab[NN]
    q_leads, nn_leads = sh["leads"][Q], store_leads[NN]
    q_grp, nn_grp = sh["grp"][Q], store_grp[NN]

    per_query = {"query_idx": Q, "record": sh["records"][Q], "lead": q_leads,
                 "weak_label": np.asarray(LABELS, dtype=object)[qy], "scp_group": sh["scp"][Q]}
    agree, lead_agree, grp_agree, grp_n = {}, {}, {}, {}
    for k in K_VALUES:
        agree[k] = (ny[:, :k] == qy[:, None]).sum(1)
        lead_agree[k] = (nn_leads[:, :k] == q_leads[:, None]).sum(1)
        g_valid = (nn_grp[:, :k] >= 0) & (q_grp[:, None] >= 0)
        grp_agree[k] = ((nn_grp[:, :k] == q_grp[:, None]) & g_valid).sum(1)
        grp_n[k] = g_valid.sum(1)
        per_query[f"label_purity@{k}"] = agree[k] / k
        per_query[f"lead_purity@{k}"] = lead_agree[k] / k
        per_query[f"group_purity@{k}"] = np.where(grp_n[k] > 0, grp_agree[k] / np.maximum(grp_n[k], 1), np.nan)

    class_rows = []
    for i, c in enumerate(LABELS):
        m = qy == i
        if not m.any():
            continue
        r = {"class": c, "N": int(m.sum()), "base_rate": base_rate[c]}
        for k in K_VALUES:
            tot = k * int(m.sum())
            p = _ratio(agree[k][m].sum(), tot)
            r[f"label_purity@{k}"] = p
            r[f"lift@{k}"] = p - base_rate[c]
            r[f"enrichment@{k}"] = _ratio(p, base_rate[c])
            r[f"lead_purity@{k}"] = _ratio(lead_agree[k][m].sum(), tot)
            r[f"group_purity@{k}"] = _ratio(grp_agree[k][m].sum(), grp_n[k][m].sum())
        class_rows.append(r)
    per_class_df = pd.DataFrame(class_rows)

    overall_rows = []
    chance = sum(np.sum(qy == i) * base_rate[c] for i, c in enumerate(LABELS)) / len(Q)
    for k in K_VALUES:
        tot = k * len(Q)
        p = _ratio(agree[k].sum(), tot)
        overall_rows.append({"k": k, "N": len(Q), "chance": chance, "label_purity": p,
                             "lift": p - chance,
                             "lead_purity": _ratio(lead_agree[k].sum(), tot),
                             "group_purity": _ratio(grp_agree[k].sum(), grp_n[k].sum())})
    overall_df = pd.DataFrame(overall_rows)

    macro_rows = []
    for k in K_VALUES:
        for metric in ("label_purity", "lift", "enrichment", "lead_purity", "group_purity"):
            v = per_class_df[f"{metric}@{k}"].dropna()
            macro_rows.append({"metric": metric, "k": k,
                               "macro_average": v.mean() if len(v) else np.nan, "N_groups": len(v)})
    macro_df = pd.DataFrame(macro_rows)

    conf_rows = []
    for i, c in enumerate(LABELS):
        m = qy == i
        if not m.any():
            continue
        row = {"query_class": c, "N": int(m.sum())}
        for j, c2 in enumerate(LABELS):
            row[f"nbr_{c2}"] = float(np.mean(ny[m, :5] == j))
        conf_rows.append(row)
    confusion_df = pd.DataFrame(conf_rows)

    query_df = pd.DataFrame(per_query)
    gq = query_df.dropna(subset=["scp_group"])
    if len(gq):
        group_df = gq.groupby("scp_group")[[f"group_purity@{k}" for k in K_VALUES]].mean()
        group_df["N_queries"] = gq.groupby("scp_group").size()
        group_df["N_records"] = gq.groupby("scp_group")["record"].nunique()
        group_df["chance"] = pd.Series(sh["scp"][S]).dropna().value_counts(normalize=True).reindex(group_df.index)
        group_df = group_df.reset_index()
    else:
        group_df = pd.DataFrame(columns=["scp_group"])

    return {"query_level": query_df, "per_class": per_class_df, "overall": overall_df,
            "macro": macro_df, "confusion": confusion_df, "by_group": group_df}

# ============================================================
# PRINT + SAVE
# ============================================================

fmt = lambda x: f"{x:.4f}"


def report(mode, outputs):
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)

    cols = ["class", "N", "base_rate"] + [
        f"{m}@{k}" for k in K_VALUES for m in ("label_purity", "enrichment", "lead_purity", "group_purity")]
    print("\n" + "=" * 70 + f"\nST PURITY BY CLASS  [{mode}]\n" + "=" * 70)
    print(outputs["per_class"][cols].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nNEIGHBOUR LABEL CONFUSION @5  [{mode}]  (row = query class)\n" + "=" * 70)
    print(outputs["confusion"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nST OVERALL  [{mode}]\n" + "=" * 70)
    print(outputs["overall"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nST MACRO AVERAGE (over classes)  [{mode}]\n" + "=" * 70)
    print(outputs["macro"].to_string(index=False, float_format=fmt))
    print("\n" + "=" * 70 + f"\nPURITY BY SCP DIAGNOSIS GROUP  [{mode}]\n" + "=" * 70)
    print(outputs["by_group"].to_string(index=False, float_format=fmt))

    print("\n" + "=" * 70 + f"\nSAVED  [{mode}]\n" + "=" * 70)
    for tag, d in outputs.items():
        if tag == "query_level" and not SAVE_QUERY_LEVEL:
            continue
        path = os.path.join(OUT_DIR, f"st_purity_record_deduplicated_{tag}_{mode}.csv")
        d.to_csv(path, index=False)
        print(path)


def compare(all_outputs):
    done = [m for m in MODES if m in all_outputs]
    cmp = pd.concat([all_outputs[m]["per_class"].assign(mode=m) for m in done], ignore_index=True)

    for k in K_VALUES:
        print("\n" + "=" * 70 + f"\nMODE COMPARISON @{k}  (weak = label_purity, enr = enrichment, "
              "lead = lead_purity, grp = SCP-group purity)\n" + "=" * 70)
        wide = cmp.pivot_table(index="class", columns="mode",
                               values=["N", f"label_purity@{k}", f"enrichment@{k}",
                                       f"lead_purity@{k}", f"group_purity@{k}"])
        wide = wide.rename(columns={f"label_purity@{k}": "weak", f"enrichment@{k}": "enr",
                                    f"lead_purity@{k}": "lead", f"group_purity@{k}": "grp"}, level=0)
        wide = wide.reindex(columns=pd.MultiIndex.from_product([["N", "weak", "enr", "lead", "grp"], done]))
        print(wide.to_string(float_format=fmt))

    print("\n" + "=" * 70 + "\nMODE COMPARISON: NEIGHBOUR LABEL CONFUSION @5\n" + "=" * 70)
    conf = pd.concat([all_outputs[m]["confusion"].assign(mode=m) for m in done], ignore_index=True)
    print(conf.set_index(["query_class", "mode"]).sort_index().to_string(float_format=fmt))

    grp = pd.concat([all_outputs[m]["by_group"].assign(mode=m) for m in done
                     if len(all_outputs[m]["by_group"])], ignore_index=True)
    if len(grp):
        print("\n" + "=" * 70 + "\nMODE COMPARISON: PURITY BY SCP DIAGNOSIS GROUP @5\n" + "=" * 70)
        g = grp.pivot_table(index="scp_group", columns="mode", values="group_purity@5")
        g = g.reindex(columns=[m for m in done if m in g.columns])
        g["N_records"] = grp.groupby("scp_group")["N_records"].max()
        g["chance"] = grp.groupby("scp_group")["chance"].first()
        print(g.to_string(float_format=fmt))
        grp.to_csv(os.path.join(OUT_DIR, "st_purity_mode_comparison_by_group.csv"), index=False)

    cmp.to_csv(os.path.join(OUT_DIR, "st_purity_mode_comparison.csv"), index=False)
    print("\nSaved:", os.path.join(OUT_DIR, "st_purity_mode_comparison.csv"))

# ============================================================
# RUN
# ============================================================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ModelClass = get_model_class()
    sh = load_shared()

    all_outputs = {}
    for mode in MODES:
        if not os.path.exists(model_file(mode)):
            print(f"\n[skip] {mode}: {model_file(mode)} not found")
            continue
        all_outputs[mode] = evaluate_mode(sh, mode, ModelClass)
        report(mode, all_outputs[mode])

    if all_outputs:
        compare(all_outputs)
    print("\nDone.")
    return all_outputs


st_outputs = main()
