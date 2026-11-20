"""
ablation_common.py
==================
Shared code for the architectural ablation.  train_ablation.py and eval_ablation.py import
EVERYTHING (data loading, model, recipe) from here, so training and testing can never drift apart.

Put this file next to your existing scripts (snorkel_ptbxl_annotator/downstream_classification/),
because it imports `models.prototype_layer` (PrototypeLayer, AttentionPooling) from there.

TASK (PTB-XL label set, as in the benchmark of Strodthoff et al.): every script that imports this module accepts
    --task all      71 statements (default; "71" is accepted too)   -> outputs/ablation/            (as before)
    --task diag     44 diagnostic statements                         -> outputs/ablation_diag/
    --task form     19 form statements                               -> outputs/ablation_form/
    --task rhythm   12 rhythm statements                             -> outputs/ablation_rhythm/
    --task subdiag  23 diagnostic subclasses (scp_statements.csv)    -> outputs/ablation_subdiag/
    --task targets  the 33 target statements of the four families     -> outputs/ablation_targets/
                    (TARGET_STATEMENTS); unlike the other tasks it KEEPS every record with a label of the 71
                    statements (records without a target are its negatives), so the test set and the negatives of
                    each statement are exactly those of --task all and its per-statement AUROCs compare 1:1
(or the environment variable PTBXL_TASK). Records without a label of the task are dropped (benchmark protocol).
Prototypes: the 71-statement bank of each family/mode, restricted to the task's statements; for subdiag the
prototypes of a subclass's member statements become that subclass's prototypes (load_prototypes).
With --task all every name, list, folder and file is exactly as before.
"""
import os, sys, ast, json, hashlib, random
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Sampler
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models.prototype_layer import PrototypeLayer, AttentionPooling   # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# TASK  (read from the command line at import time, so NUM_CLASSES etc. are right in every importing script)
# =========================================================
TASKS = ["all", "diag", "form", "rhythm", "subdiag", "targets", "super5"]   # super5: the 5 superclasses with THIS
#   model (as the end-to-end --task super); "super" stays the separate superclass model (ablation_common_super)
_TASK_ALIAS = {"71": "all", "super": "all"}          # summarize_ablation.py --task 71 / super


def _task_from_argv(argv):
    for i, a in enumerate(argv):
        if a == "--task" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--task="):
            return a.split("=", 1)[1]
    return None


TASK = _task_from_argv(sys.argv[1:]) or os.environ.get("PTBXL_TASK", "all")
TASK = _TASK_ALIAS.get(TASK, TASK)
assert TASK in TASKS, f"unknown --task {TASK!r}; choose from {TASKS}"

# =========================================================
# PATHS  (all absolute, independent of the working directory)
# =========================================================
ROOT = Path(os.environ.get("PROTO_ROOT", "/path/to/project"))
ST_VEC    = ROOT / "snorkel_ptbxl_annotator/outputs/vector_store_multilead"
ST_DOWN   = ROOT / "snorkel_ptbxl_annotator/outputs/downstream_classification"
QRS_VEC   = ROOT / "snorkel_ptbxl_QRS_annotator/outputs/vector_store"
QRS_DOWN  = ROOT / "snorkel_ptbxl_QRS_annotator/outputs/downstream_classification"
PRAV_VEC  = ROOT / "snorkel_ptbxl_PR_AV_annotator/outputs/vector_store"
PRAV_DOWN = ROOT / "snorkel_ptbxl_PR_AV_annotator/outputs/downstream_classification"
AXV_VEC   = ROOT / "snorkel_ptbxl_AXV_annotator/outputs/vector_store"
AXV_DOWN  = ROOT / "snorkel_ptbxl_AXV_annotator/outputs/downstream_classification"

# every ablation artefact lives under this folder, in  <variant>/<mode>/seed<seed>/
# (a separate tree: it can never overwrite your existing hierarchical_3head_*.pt files)
ABLATION_ROOT = ROOT / "snorkel_ptbxl_annotator/outputs" / ("ablation" if TASK == "all" else f"ablation_{TASK}")


def out_dir(variant, mode, seed, smoke=False):
    base = ABLATION_ROOT / ("_smoke" if smoke else "")
    return base / variant / mode / f"seed{seed}"


# =========================================================
# LABELS / CLASSES
# =========================================================
SUBCLASSES_71 = [
    'DIG','ILMI','ABQRS','NORM','LMI','HVOLT','ISCIN','SVTAC','STACH','LPFB','TRIGU','SARRH',
    'TAB_','QWAVE','ISCLA','STE_','ISCAS','EL','AFIB','ANEUR','CRBBB','LAFB','STD_','LVOLT',
    'PMI','RAO/RAE','AMI','NT_','ASMI','ISCAL','LPR','NST_','SBRAD','IPMI','SEHYP','INVT',
    'ISCIL','INJIL','ISCAN','LVH','LNGQT','ALMI','LAO/LAE','INJLA','SR','IPLMI','3AVB','WPW',
    'PSVT','IVCD','LOWT','INJAL','INJIN','PACE','SVARR','IMI','VCLVH','INJAS','NDT','PAC',
    'RVH','PVC','PRC(S)','ILBBB','ISC_','CLBBB','2AVB','BIGU','AFLT','IRBBB','1AVB'
]


# the target statements of each family (paper, Table tab:target_statements)
TARGET_STATEMENTS = {
    "qrs":  ["CRBBB", "IRBBB", "CLBBB", "ILBBB", "IVCD"],
    "st":   ["ISC_", "ISCAL", "ISCAS", "ISCIN", "ISCIL", "ISCLA", "ISCAN", "INJAS", "INJAL", "INJIL",
             "INJIN", "INJLA", "STD_", "STE_", "NST_", "DIG"],
    "prav": ["1AVB", "2AVB", "3AVB", "LPR", "WPW"],
    "axv":  ["LAFB", "LPFB", "RVH", "LVH", "VCLVH", "HVOLT", "LVOLT"],
}
KEEP_ALL_RECORDS = {"targets"}       # tasks evaluated on every record of --task all (not only on their positives)


def _task_classes(task):
    """(the task's classes, {71-statement -> its class in the task}); statements outside the task are absent."""
    if task == "all":
        return list(SUBCLASSES_71), {c: c for c in SUBCLASSES_71}
    if task == "targets":
        tg = {c for cs in TARGET_STATEMENTS.values() for c in cs}
        cls = [c for c in SUBCLASSES_71 if c in tg]
        assert len(cls) == len(tg) == 33, (len(cls), sorted(tg - set(cls)))
        return cls, {c: c for c in cls}
    scp = pd.read_csv(ROOT / "ptbxl/scp_statements.csv", index_col=0)
    if task == "super5":                         # same classes / order / mapping as e2e_common._enable_super_task
        of = {c: str(scp.loc[c, "diagnostic_class"]) for c in SUBCLASSES_71
              if c in scp.index and scp.loc[c, "diagnostic"] == 1 and isinstance(scp.loc[c, "diagnostic_class"], str)}
        return [s for s in ["NORM", "MI", "STTC", "CD", "HYP"] if s in set(of.values())], of
    if task in ("diag", "form", "rhythm"):
        col = {"diag": "diagnostic", "form": "form", "rhythm": "rhythm"}[task]
        cls = [c for c in SUBCLASSES_71 if c in scp.index and scp.loc[c, col] == 1]
        return cls, {c: c for c in cls}
    of = {c: str(scp.loc[c, "diagnostic_subclass"]) for c in SUBCLASSES_71                      # subdiag
          if c in scp.index and scp.loc[c, "diagnostic"] == 1 and isinstance(scp.loc[c, "diagnostic_subclass"], str)}
    return list(dict.fromkeys(of[c] for c in SUBCLASSES_71 if c in of)), of


SUBCLASSES, CLASS_OF = _task_classes(TASK)       # the model's output classes (= SUBCLASSES_71 for --task all)
NUM_CLASSES = len(SUBCLASSES)
SUPERCLASS_KEYS = ["MI", "STTC", "NORM", "CD", "HYP", "ALL"]

ST_RELEVANT = ["ISCIN","ISCIL","ISCAN","ISCAL","ISCAS","ISCLA","ISC_","INJIL","INJLA","INJIN",
               "INJAL","INJAS","STE_","STD_","NST_","NDT","AMI","IMI","ASMI","ALMI","LMI",
               "ILMI","IPMI","PMI","LVH","DIG"]
ST_IDX = [SUBCLASSES.index(c) for c in ST_RELEVANT if c in SUBCLASSES]


def statement_kinds():
    """{diagnostic / form / rhythm: columns of SUBCLASSES} -- statement groups WITHIN the 71 outputs (no aggregation);
    empty for the other tasks."""
    if TASK != "all":
        return {}
    scp = pd.read_csv(ROOT / "ptbxl/scp_statements.csv", index_col=0)
    return {k: [i for i, c in enumerate(SUBCLASSES) if c in scp.index and scp.loc[c, k] == 1]
            for k in ("diagnostic", "form", "rhythm")}


def task_banner():
    return f"task {TASK}: {NUM_CLASSES} classes -> {ABLATION_ROOT}"


def load_labels():
    ptbxl = pd.read_csv(ROOT / "ptbxl/ptbxl_database.csv")
    codes = ptbxl["scp_codes"].apply(ast.literal_eval)
    if TASK == "all":
        return {int(e): [int(c in x) for c in SUBCLASSES] for e, x in zip(ptbxl.ecg_id, codes)}
    label_map = {}
    for e, x in zip(ptbxl.ecg_id, codes):                 # a class is positive if one of its statements is
        have = {CLASS_OF[k] for k in x if k in CLASS_OF}
        label_map[int(e)] = [int(c in have) for c in SUBCLASSES]
    return label_map


# =========================================================
# FAMILIES
# =========================================================
FAMS = ["qrs", "st", "prav", "axv"]                       # canonical order (also the order of experts)
PRAV_GROUPS = ["normal", "first_deg_avb", "wenckebach", "mobitz_ii", "high_grade_block", "short_pr", "unknown"]
ST_GROUPS   = ["up", "down", "none", "uncertain"]
QRS_GROUPS  = ["RBBB", "LBBB", "NARROW", "uncertain"]
AXV_PRIORITY = [("LAD", "p_lad"), ("RAD", "p_rad"), ("LVH_V", "p_lvh_voltage"),
                ("LOW_V", "p_low_voltage"), ("PRWP", "p_prwp")]
AXV_GROUPS  = [g for g, _ in AXV_PRIORITY] + ["AXV_NORMAL", "uncertain"]
GROUPS = {"qrs": QRS_GROUPS, "st": ST_GROUPS, "prav": PRAV_GROUPS, "axv": AXV_GROUPS}
GROUP_MAP = {f: {g: i for i, g in enumerate(GROUPS[f])} for f in FAMS}

# mode "noweak" = NO weak label at any stage (embedder training, store, prototypes, model).
# ST and PR/AV have their own label-free embedder + store (<store>/noweak/): their no_mask embedders saw the weak
# labels through data selection (ST: up/down/none episodes only) and sampling (ST stratified, PR/AV weighted).
# The QRS and AXV no_mask embedders are already label-free (loss and sampling), so noweak uses their no_mask store.
NOWEAK_STORE = {"qrs": "no_mask", "st": "noweak", "prav": "noweak", "axv": "no_mask"}


def store_mode(fam, mode):
    """store folder of `mode` for one family (only noweak differs from the mode name)."""
    return NOWEAK_STORE[fam] if mode == "noweak" else mode


def family_paths(fam, mode, split):
    """(embedding file, metadata file) -- identical to the file names used in your training scripts.
    mode "noweak" -> the family's label-free store (NOWEAK_STORE)."""
    mode = store_mode(fam, mode)
    if fam == "qrs":
        if split == "train":
            d = QRS_VEC / mode;  return d / "qrs_embeddings.npy", d / "qrs_metadata.csv"
        d = QRS_DOWN / mode;     return d / f"{split}_qrs_embeddings.npy", d / f"{split}_qrs_metadata.csv"
    if fam == "st":
        if split == "train":
            d = ST_VEC / mode;   return d / "st_embeddings.npy", d / "st_metadata.csv"
        d = ST_DOWN / mode;      return d / f"{split}_embeddings.npy", d / f"{split}_metadata.csv"
    if fam == "prav":
        if split == "train":
            d = PRAV_VEC / mode; return d / "pr_av_embeddings.npy", d / "pr_av_metadata.csv"
        d = PRAV_DOWN / mode;    return d / f"{split}_pr_av_embeddings.npy", d / f"{split}_pr_av_metadata.csv"
    if fam == "axv":
        if split == "train":
            d = AXV_VEC / mode;  return d / "axv_embeddings.npy", d / "axv_metadata.csv"
        d = AXV_DOWN / mode;     return d / f"{split}_axv_embeddings.npy", d / f"{split}_axv_metadata.csv"
    raise ValueError(fam)


def proto_path(fam, mode):
    sfx = "_noweak" if mode == "noweak" else ""       # group-free prototypes (build_noweak_prototypes.py)
    mode = store_mode(fam, mode)                      # noweak -> the family's label-free store folder
    if fam == "qrs":  return QRS_VEC / mode / f"qrs_prototypes_hierarchical{sfx}.npz"
    if fam == "st":   return ST_VEC / mode / f"st_prototypes_hierarchical{sfx}.npz"
    if fam == "prav": return PRAV_VEC / mode / f"pr_av_prototypes_hierarchical{sfx}.npz"
    if fam == "axv":  return AXV_VEC / mode / f"axv_prototypes_hierarchical{sfx}.npz"
    raise ValueError(fam)

TASK_BANK_TASKS = {"subdiag", "super5"}      # classes = groups of statements -> a bank of their own (see below)


def task_bank_path(fam, mode):
    """the class-level bank of a TASK_BANK_TASKS task, built from the decoupled train store with the builder of the
    end-to-end banks (python prepare_e2e.py --decoupled_bank --task <task>, in shared_embedder_full_ecg/)."""
    return ABLATION_ROOT / "banks" / f"{fam}_{mode}.npz"


def load_prototypes(fam, mode, relabel_only=False):
    """The family's prototype bank for the current TASK: dict(prototypes, metadata json string).
    all: unchanged | diag/form/rhythm/targets: only the prototypes of the task's statements |
    subdiag / super5: the task's own class-level bank (task_bank_path), keyed by (class, superclass, group).
    relabel_only (and the old behaviour): the prototypes of each member statement, relabelled to its class; the
    end-to-end pipeline takes its budget per key from this (e2e_common.decoupled_budget)."""
    if TASK in TASK_BANK_TASKS and not relabel_only:
        p = task_bank_path(fam, mode)
        assert p.exists(), (f"no {TASK} bank {p}: build it first (in shared_embedder_full_ecg/: "
                            f"python prepare_e2e.py --decoupled_bank --task {TASK})")
        z = np.load(p, allow_pickle=True)
        m = z["metadata"]
        return dict(prototypes=z["prototypes"], metadata=str(m.item() if m.shape == () else m))
    z = np.load(proto_path(fam, mode), allow_pickle=True)
    protos, meta_s = z["prototypes"], z["metadata"].item()
    if TASK == "all":
        return dict(prototypes=protos, metadata=meta_s)
    keep, meta = [], []
    for i, m in enumerate(json.loads(meta_s)):
        c = CLASS_OF.get(m["subclass"])
        if c is not None:
            keep.append(i); meta.append(dict(m, subclass=c))
    assert keep, f"{fam}/{mode}: the bank has no prototype of a {TASK} class"
    return dict(prototypes=protos[keep], metadata=json.dumps(meta))


def assign_groups(fam, meta):
    """Same rules as in train_hierarchical_3head.py, vectorised."""
    if fam == "qrs":
        g = np.where(meta["p_rbbb"].values > 0.5, "RBBB",
            np.where(meta["p_lbbb"].values > 0.5, "LBBB",
            np.where(meta["p_narrow"].values > 0.5, "NARROW", "uncertain")))
        return g.astype(object)
    if fam == "st":
        lab = meta["label"].values
        g = np.full(len(meta), "uncertain", dtype=object)
        g[(lab == "up")   & (meta["p_up"].values   >= 0.5)] = "up"
        g[(lab == "down") & (meta["p_down"].values >= 0.5)] = "down"
        g[(lab == "none") & (meta["p_none"].values >= 0.5)] = "none"
        return g
    if fam == "prav":
        return meta["dominant_label"].str.lower().values.astype(object)
    if fam == "axv":
        g = np.where(meta["is_axv_normal"].values == 1, "AXV_NORMAL", "uncertain").astype(object)
        for name, col in reversed(AXV_PRIORITY):          # reversed -> the first predicate in the list wins
            g[meta[col].values > 0.5] = name
        return g
    raise ValueError(fam)


def check_fresh(fam, mode, split):
    """Guards against the bug we had: val/test embeddings produced by an OLDER encoder than the train store."""
    tr, _ = family_paths(fam, mode, "train")
    sp, _ = family_paths(fam, mode, split)
    if sp.stat().st_mtime < tr.stat().st_mtime - 60:
        raise RuntimeError(
            f"[{fam}/{mode}] {split} embeddings ({sp.name}) are OLDER than the train store ({tr.name}). "
            f"They were probably made by a different encoder. Regenerate them "
            f"(or pass --skip_fresh_check if you are sure).")


def load_family(fam, mode, split, with_emb):
    """Metadata is always loaded (needed for the common record set); embeddings only for active families."""
    emb_p, meta_p = family_paths(fam, mode, split)
    meta = pd.read_csv(meta_p)
    meta["ecg_id"] = meta["record"].astype(str).str.split("_").str[0].astype(int)
    meta["group"] = assign_groups(fam, meta)
    gid = pd.Series(meta["group"]).map(GROUP_MAP[fam]).fillna(-100).astype(np.int64).values
    emb = None
    if with_emb:
        arr = np.load(emb_p)
        assert len(arr) == len(meta), f"{fam}/{mode}/{split}: {len(arr)} embeddings vs {len(meta)} metadata rows"
        emb = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    return dict(emb=emb, meta=meta, groups=meta.groupby("ecg_id").indices, gid=gid, emb_path=str(emb_p))


def load_split(mode, split, active_fams, skip_fresh_check=False):
    data = {}
    for f in FAMS:
        with_emb = f in active_fams
        if with_emb and split != "train" and not skip_fresh_check:
            check_fresh(f, mode, split)
        data[f] = load_family(f, mode, split, with_emb)
    return data


def common_records(data, label_map):
    """Records present in ALL THREE families -> identical train/val/test sets for every variant."""
    s = set(label_map)
    for f in FAMS:
        s &= set(int(k) for k in data[f]["groups"].keys())
    return sorted(s)

SPLIT_FOLDS = {"train": set(range(1, 9)), "val": {9}, "test": {10}}


def fold_records(split):
    """Every PTB-XL record of the split's strat_folds, whether or not any family was extracted for it."""
    db = pd.read_csv(ROOT / "ptbxl/ptbxl_database.csv", usecols=["ecg_id", "strat_fold"])
    return set(db.loc[db.strat_fold.isin(SPLIT_FOLDS[split]), "ecg_id"].astype(int))


_REC71 = None


def _records_with_71_label():
    """ecg_ids with >= 1 of the 71 statements: the record set of --task all, used by the KEEP_ALL_RECORDS tasks."""
    global _REC71
    if _REC71 is None:
        db = pd.read_csv(ROOT / "ptbxl/ptbxl_database.csv", usecols=["ecg_id", "scp_codes"])
        s71 = set(SUBCLASSES_71)
        _REC71 = {int(e) for e, x in zip(db.ecg_id, db.scp_codes) if s71 & set(ast.literal_eval(x))}
    return _REC71


def select_records(data, label_map, split, fams, policy="all"):
    """
    policy "common": records present in ALL THREE families (the old behaviour).
    policy "all":    train    -> records with >= 1 label and >= 1 of the variant's families
                     val/test -> EVERY record of fold 9 / 10 with >= 1 label (PTB-XL benchmark protocol),
                                 identical for every variant
    A missing family enters exactly like a modality-dropped one (z = 0, mask False); a record without
    any of the variant's families gets the model's 'everything dropped' prediction.
    """
    if policy == "common":
        return common_records(data, label_map)
    assert policy == "all", f"unknown record policy {policy!r}"
    has = {f: set(int(k) for k in data[f]["groups"].keys()) for f in FAMS}
    fold = fold_records(split)
    for f in FAMS:
        leak = len(has[f] - fold)
        if leak:
            print(f"WARNING [{split}] {f}: {leak} records in the {f} files are NOT in folds {sorted(SPLIT_FOLDS[split])}")
    recs = fold & ({r for r in label_map if r in _records_with_71_label()} if TASK in KEEP_ALL_RECORDS
                   else {r for r, v in label_map.items() if sum(v) > 0})
    if split == "train":
        recs &= set().union(*(has[f] for f in fams))
    n = len(recs)
    cov = "  ".join(f"{f} {len(recs & has[f]) / n:.1%}" for f in FAMS)
    n_all = len(recs & has["qrs"] & has["st"] & has["prav"])
    n_none = len(recs - set().union(*(has[f] for f in fams)))
    print(f"[{split}] {n} records | with family: {cov} | all three: {n_all} | without any of {fams}: {n_none}")
    return sorted(recs)

def records_hash(records):
    return hashlib.md5(",".join(map(str, sorted(records))).encode()).hexdigest()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# DATA
# =========================================================
class FusedDataset(torch.utils.data.Dataset):
    def __init__(self, records, data, fams, label_map):
        self.records, self.data, self.fams, self.label_map = records, data, fams, label_map

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        item = {"y": torch.tensor(self.label_map[rec], dtype=torch.float32)}
        for f in self.fams:
            idx = self.data[f]["groups"].get(rec)
            if idx is None:                                   # family missing for this record -> 0 tokens
                item[f"z_{f}"] = torch.zeros(0, self.data[f]["emb"].shape[1])
                item[f"g_{f}"] = torch.zeros(0, dtype=torch.long)
                continue
            item[f"z_{f}"] = self.data[f]["emb"][idx]
            item[f"g_{f}"] = torch.from_numpy(self.data[f]["gid"][idx])
        return item


def collate_fn(batch, fams):
    out = {"y": torch.stack([b["y"] for b in batch])}
    B = len(batch)
    for f in fams:
        zs = [b[f"z_{f}"] for b in batch]
        gs = [b[f"g_{f}"] for b in batch]
        T = max(1, max(z.shape[0] for z in zs))       # >= 1 padding token even if no record has this family
        D = zs[0].shape[1]
        z_pad = torch.zeros(B, T, D)
        m_pad = torch.zeros(B, T, dtype=torch.bool)
        g_pad = torch.full((B, T), -100, dtype=torch.long)
        for i, (z, g) in enumerate(zip(zs, gs)):
            n = z.shape[0]
            z_pad[i, :n] = z; m_pad[i, :n] = True; g_pad[i, :n] = g
        out[f] = (z_pad, m_pad, g_pad)
    return out


class MultiLabelBalancedBatchSampler(Sampler):
    """Same sampler as in train_hierarchical_3head.py."""
    def __init__(self, records, label_map, batch_size, num_classes, samples_per_class=1):
        self.records, self.label_map = records, label_map
        self.batch_size, self.num_classes, self.samples_per_class = batch_size, num_classes, samples_per_class
        self.class_to_samples = {c: [] for c in range(num_classes)}
        for idx, rec in enumerate(records):
            for c in np.where(np.asarray(label_map[rec]) > 0)[0]:
                self.class_to_samples[c].append(idx)
        self.valid_classes = [c for c, v in self.class_to_samples.items() if len(v) > 0]
        self.num_batches = len(records) // batch_size

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            for c in np.random.permutation(self.valid_classes):
                cand = self.class_to_samples[c]
                k = min(self.samples_per_class, len(cand))
                batch.extend(np.random.choice(cand, size=k, replace=False).tolist())
            while len(batch) < self.batch_size:
                batch.append(np.random.randint(len(self.records)))
            np.random.shuffle(batch)
            yield batch[:self.batch_size]


def make_loader(records, data, fams, label_map, batch_size=None, batch_sampler=None):
    ds = FusedDataset(records, data, fams, label_map)
    col = partial(collate_fn, fams=fams)
    if batch_sampler is not None:
        return torch.utils.data.DataLoader(ds, batch_sampler=batch_sampler, collate_fn=col)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=col)


def prepare_inputs(batch, fams, device):
    """normalise, mask invalid tokens (group id < 0), move to device"""
    inputs, gids = {}, {}
    for f in fams:
        z, m, g = (t.to(device) for t in batch[f])
        z = F.normalize(z, dim=2)
        valid = g >= 0
        m = m & valid
        z = z * valid.unsqueeze(-1)
        inputs[f], gids[f] = (z, m), g
    return inputs, gids, batch["y"].to(device)


def modality_dropout(inputs, p):
    """Drops AT MOST ONE family per sample, chosen among the families the sample HAS, and only if it has
    >= 2 (a missing family is already 'dropped'; the last present one is never removed).
    With all families present this is the same distribution as before."""
    fams = list(inputs.keys())
    if len(fams) < 2 or p <= 0:
        return inputs
    present = torch.stack([inputs[f][1].any(dim=1) for f in fams], dim=1)          # (B, n_fams)
    B, dev = present.shape[0], present.device
    drop = (torch.rand(B, device=dev) < p) & (present.sum(dim=1) >= 2)
    which = torch.rand(B, len(fams), device=dev).masked_fill(~present, -1.0).argmax(dim=1)
    for k, f in enumerate(fams):
        sel = drop & (which == k)
        z, m = inputs[f]
        z[sel] = 0
        m[sel] = False
    return inputs

# =========================================================
# MODEL BLOCKS  (copied from train_hierarchical_3head.py)
# =========================================================
class FusionMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, NUM_CLASSES))
    def forward(self, x):
        return self.net(x)


class Head(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, out_dim))
    def forward(self, x):
        return self.net(x)


class Router(nn.Module):
    def __init__(self, embed_dim, n_experts):
        super().__init__()
        self.n_experts = n_experts
        self.net = nn.Sequential(nn.Linear(embed_dim, 128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, NUM_CLASSES * n_experts))
    def forward(self, x):
        w = self.net(x).view(x.size(0), NUM_CLASSES, self.n_experts)
        return F.softmax(w, dim=-1)


class EmbeddingAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pool = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(self, z, mask):
        scores = self.pool(z).squeeze(-1).masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=1)
        return (attn.unsqueeze(-1) * z).sum(dim=1), attn


class HierarchicalPrototype(nn.Module):
    def __init__(self, prototypes, metadata, groups, classifier="mlp"):
        super().__init__()
        self.proto = PrototypeLayer(prototypes)
        self.groups = groups
        self.temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.proto_gate = nn.Parameter(torch.ones(self.proto.prototypes.shape[0]))

        meta = json.loads(metadata)
        if {m["group"] for m in meta} == {"ALL"}:     # noweak prototypes: one group, no predicate
            groups = self.groups = ["ALL"]
        gm = {}
        for i, m in enumerate(meta):
            gm.setdefault((m["subclass"], m.get("superclass", "ALL"), m["group"]), []).append(i)
        self.group_map = {k: torch.tensor(v, dtype=torch.long) for k, v in gm.items()}
        self.max_group_dim = max(len(v) for v in self.group_map.values())

        self.attn = AttentionPooling(self.max_group_dim)
        self.attn_baseline = AttentionPooling(1)
        self.group_scale = nn.ParameterDict({g: nn.Parameter(torch.tensor(1.0)) for g in groups})

        # "mlp" = every existing model | "poslin" = non-negative linear read-out without the logsumexp term
        self.use_baseline = classifier != "poslin"
        self.classifiers = nn.ModuleDict()
        for subclass in SUBCLASSES:
            total_dim = sum(self.max_group_dim for g in groups for sup in SUPERCLASS_KEYS
                            if (subclass, sup, g) in self.group_map)
            if classifier == "poslin":
                self.classifiers[subclass] = PosLinear(total_dim)
            else:
                self.classifiers[subclass] = nn.Sequential(nn.Linear(total_dim, 32), nn.ReLU(),
                                                           nn.Dropout(0.2), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.zeros(NUM_CLASSES))

    def forward(self, z, mask):
        sim_raw = self.proto(z)
        temperature = 1.0 + 19.0 * torch.sigmoid(self.temperature_raw)
        sim = sim_raw * temperature
        sim = sim * torch.sigmoid(self.proto_gate)

        outputs = []
        for c_idx, subclass in enumerate(SUBCLASSES):
            group_features, baseline_features = [], []
            for group in self.groups:
                for sup in SUPERCLASS_KEYS:
                    key = (subclass, sup, group)
                    if key not in self.group_map:
                        continue
                    idx = self.group_map[key].to(z.device)
                    s = sim[:, :, idx]
                    if self.use_baseline:
                        baseline = torch.logsumexp(s, dim=2)           # real prototypes only
                    if s.shape[-1] < self.max_group_dim:
                        s = F.pad(s, (0, self.max_group_dim - s.shape[-1]))
                    if self.use_baseline:
                        bp, _ = self.attn_baseline(baseline.unsqueeze(-1), mask)
                        baseline_features.append(bp.squeeze(-1))
                    pooled, _ = self.attn(s, mask)
                    scale = torch.clamp(self.group_scale[group], min=0.01, max=10.0)
                    group_features.append(pooled * scale)
            if len(group_features) == 0:
                outputs.append(self.bias[c_idx].expand(z.shape[0]))
                continue
            x = torch.cat(group_features, dim=1)
            out = self.classifiers[subclass](x).squeeze(-1)
            if self.use_baseline:
                out = out + torch.stack(baseline_features, dim=1).sum(dim=1)
            outputs.append(out)
        return torch.stack(outputs, dim=1), sim_raw
    
class TokenMixer(nn.Module):
    """Cross-lead self-attention over the tokens of ONE family (pre-norm transformer block with residuals).
    The tokens carry the embedder's lead embedding, so attention can combine leads (e.g. polarity in I vs aVF).
    Used only on the pooling path (fusion / router); the prototype experts keep the original tokens."""
    def __init__(self, dim, n_heads=4, ff_mult=2, dropout=0.1):
        super().__init__()
        heads = n_heads if dim % n_heads == 0 else 1
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_mult * dim, dim))

    def forward(self, z, mask):
        kpm = (~mask).masked_fill(~mask.any(dim=1, keepdim=True), False)   # family absent -> keep finite, zeroed below
        h = self.ln1(z)
        a, _ = self.attn(h, h, h, key_padding_mask=kpm, need_weights=False)
        z = z + a
        z = z + self.ff(self.ln2(z))
        return z * mask.unsqueeze(-1)                                      # padding / dropped tokens stay exactly 0
# =========================================================
# VARIANTS  (the architectural ablation grid)
# =========================================================
def V(fams, proto=True, fusion=False, router=False, head="mlp", classifier="mlp"):
    cfg = dict(fams=list(fams), proto=proto, fusion=fusion, router=router)
    if head != "mlp":
        cfg["head"] = head
    if classifier != "mlp":
        cfg["classifier"] = classifier
    return cfg

ALL = ["qrs", "st", "prav"]
ALL4 = ["qrs", "st", "prav", "axv"]
VARIANTS = {
    # --- ONE family, prototype expert only (family-only model; nothing of the other families exists) ---
    "qrs":  V(["qrs"]),
    "st":   V(["st"]),
    "prav": V(["prav"]),
    # --- several families, prototype experts AVERAGED (no fusion expert, no router) ---
    "qrs_st_avg":   V(["qrs", "st"]),
    "qrs_prav_avg": V(["qrs", "prav"]),
    "st_prav_avg":  V(["st", "prav"]),
    "all_avg":      V(ALL),
    # --- + fusion expert + router  ("all_full" == your current 71-class model) ---
    "qrs_st_full":   V(["qrs", "st"],   fusion=True, router=True),
    "qrs_prav_full": V(["qrs", "prav"], fusion=True, router=True),
    "st_prav_full":  V(["st", "prav"],  fusion=True, router=True),
    "all_full":      V(ALL,             fusion=True, router=True),
    # --- component ablations on all three families ---
    "all_nofusion": V(ALL, fusion=False, router=True),     # 3 prototype experts + router
    "all_norouter": V(ALL, fusion=True,  router=False),    # 3 prototype experts + fusion, uniform average
    # --- no prototypes at all: attention pooling + fusion MLP on the embeddings ---
    "all_noproto":  V(ALL,     proto=False, fusion=True),
    "qrs_noproto":  V(["qrs"], proto=False, fusion=True),
    "st_noproto":   V(["st"],  proto=False, fusion=True),
    "prav_noproto": V(["prav"], proto=False, fusion=True),
    # --- option-3 probe: cross-lead self-attention over the tokens before attention pooling (pooling path only) ---
    "all_noproto_xattn":  dict(V(ALL,      proto=False, fusion=True), xattn=True),
    "qrs_noproto_xattn":  dict(V(["qrs"],  proto=False, fusion=True), xattn=True),
    "st_noproto_xattn":   dict(V(["st"],   proto=False, fusion=True), xattn=True),
    "prav_noproto_xattn": dict(V(["prav"], proto=False, fusion=True), xattn=True),
    # --- AXV family (Axis/Voltage): alone, and as the 4th family next to QRS / ST / PR/AV ---
    "axv":           V(["axv"]),
    "axv_noproto":   V(["axv"], proto=False, fusion=True),
    "all4_avg":      V(ALL4),
    "all4_full":     V(ALL4, fusion=True, router=True),
    "all4_norouter": V(ALL4, fusion=True, router=False),
    "all4_noproto":  V(ALL4, proto=False, fusion=True),
    "all_avg_nohead":   V(ALL,  head="none"),
    "all_avg_linhead":  V(ALL,  head="linear"),
    "all4_avg_nohead":  V(ALL4, head="none"),
    "all4_avg_linhead": V(ALL4, head="linear"),
    "all4_avg_linhead_poslin": V(ALL4, head="linear", classifier="poslin"),
        # --- main model + ProtoECGNet's prototype contrastive loss (Eq. 7, arXiv 2504.08713, lambda = 300 as there):
    #     prototypes of co-occurring statements are pulled together, of rarely co-occurring ones pushed apart
    #     (Jaccard co-occurrence of the TRAIN labels). Everything else = all4_avg_linhead. ---
    "all4_avg_linhead_cl":     dict(V(ALL4, head="linear"), proto_cl=300.0, cl_pairs="statement"),
    # --- same loss, co-occurrence counted only between prototypes of the SAME predicate group
    #     (different predicate groups are always pushed apart -> the predicate structure is kept) ---
    "all4_avg_linhead_clpred": dict(V(ALL4, head="linear"), proto_cl=300.0, cl_pairs="predicate"),
        # --- as _cl, with lambda scaled per bank so every prototype gets the pull it gets in ProtoECGNet's morphology
    #     branch (936 prototypes): lambda_f = 300 * (P_f / 936)^1.5 (the Eq. 7 pull per prototype ~ lambda / P^1.5) ---
    "all4_avg_linhead_clscaled": dict(V(ALL4, head="linear"), proto_cl=300.0, cl_pairs="statement", cl_scale="per_prototype"),
        # --- main model with a schedule matching its best epoch: 50 epochs (LR peak at 15, annealing to 50),
    #     EMA from epoch 15, prototype projection at epochs 20, 30, 40 ---
    "all4_avg_linhead_short": dict(V(ALL4, head="linear"), recipe=dict(epochs=50, projection_start=10)),
    # --- main model with ProtoECGNet-style grounding instead of the EMA update / soft projection: clustering 0.8 +
    #     separation 0.08 (ProtoPNet weights, proto_cluster_sep) and a hard push every 10 epochs from epoch 10 ---
    "all4_avg_linhead_pe": dict(V(ALL4, head="linear"), recipe=dict(use_ema=False, use_projection=False,
                                                                    clst=0.8, sep=0.08, push_every=10, push_start=10)),
    # --- its final stage: best.pt of _pe, final hard push, then 10 epochs of the classification stage with the
    #     prototypes frozen (last-layer step; same as train_e2e.py --project_from) ---
    "all4_avg_linhead_pe_proj": dict(V(ALL4, head="linear"), recipe=dict(use_ema=False, use_projection=False,
                                                                         final_push_from="all4_avg_linhead_pe")),
    # --- main model with the full schedule guaranteed: early-stopping patience only counts from epoch 60 on (EMA from
    #     epoch 45, first projection after epoch 60), so every run goes through the prototype-update phase;
    #     checkpoint = best val epoch of the whole run. Everything else = all4_avg_linhead ---
    "all4_avg_linhead_sched": dict(V(ALL4, head="linear"), recipe=dict(patience_start=60)),
    # --- _sched with the prototypes of the named predicate groups only: the groups without a predicate
    #     (qrs / st / axv uncertain, prav unknown) get no prototypes; their tokens are still matched ---
    "all4_avg_linhead_sched_named": dict(V(ALL4, head="linear"), recipe=dict(patience_start=60),
                                         exclude_groups=["uncertain", "unknown"]),
}

# =========================================================
# PROTOTYPE CONTRASTIVE LOSS  (ProtoECGNet, Eq. 7; variants *_cl, *_clpred)
# =========================================================
def jaccard_cooccurrence(Y):
    """(C, C) Jaccard index |a and b| / |a or b| of every pair of classes over the label matrix Y (records x classes)."""
    Y = np.asarray(Y, dtype=np.float64)
    inter = Y.T @ Y
    n = np.diag(inter)
    union = n[:, None] + n[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def prototype_pair_weights(proto_module, J, pairs="statement"):
    """(P, P) weights C_ij for one prototype bank: Jaccard co-occurrence of the two prototypes' statements
    (same statement -> 1). pairs="predicate": C_ij = 0 unless both prototypes belong to the same predicate group.
    NaN = pair not used (diagonal, prototypes without a class of the task)."""
    P = proto_module.proto.prototypes.shape[0]
    cls, grp = np.full(P, -1), np.full(P, "", dtype=object)
    for (sub, sup, g), idx in proto_module.group_map.items():
        i = np.asarray(idx.cpu().numpy() if hasattr(idx, "cpu") else idx, dtype=np.int64)
        cls[i] = SUBCLASSES.index(sub) if sub in SUBCLASSES else -1
        grp[i] = g
    c = np.clip(cls, 0, None)
    W = J[c][:, c].astype(np.float64)
    if pairs == "predicate":
        W = W * (grp[:, None] == grp[None, :])
    else:
        assert pairs == "statement", pairs
    W[cls < 0, :] = np.nan
    W[:, cls < 0] = np.nan
    np.fill_diagonal(W, np.nan)
    return torch.tensor(W, dtype=torch.float32)

def contrastive_matrix(W):
    """Eq. 7 rewritten: L = -(1/sqrt(P)) * sum_ij M_ij S_ij with M = C/sum(C) - (1-C)/sum(1-C) (0 on unused pairs).
    Computed ONCE per family, so a training step needs only one P x P x d matrix product."""
    ok = ~torch.isnan(W)
    C = torch.where(ok, W, torch.zeros_like(W))
    D = torch.where(ok, 1.0 - W, torch.zeros_like(W))
    return C / C.sum().clamp_min(1e-8) - D / D.sum().clamp_min(1e-8)


def prototype_contrastive_loss(prototypes, M):
    """ProtoECGNet Eq. 7 with the precomputed M (contrastive_matrix): -(1/sqrt(P)) * sum_ij M_ij cos(p_i, p_j)."""
    p = F.normalize(prototypes, dim=1)
    return -(p * (M @ p)).sum() / float(np.sqrt(prototypes.shape[0]))

def validate_cfg(cfg):
    assert len(cfg["fams"]) >= 1 and all(f in FAMS for f in cfg["fams"]), cfg
    k = (len(cfg["fams"]) if cfg["proto"] else 0) + (1 if cfg["fusion"] else 0)
    assert k >= 1, f"variant has no expert: {cfg}"
    assert not (cfg["router"] and k < 2), f"a router needs >= 2 experts: {cfg}"
    assert not cfg.get("xattn", False) or cfg["fusion"] or cfg["router"], f"xattn needs a pooling path: {cfg}"


def drop_groups(npz, groups):
    """the bank without the prototypes of the given predicate groups (variant key exclude_groups)"""
    meta = json.loads(npz["metadata"])
    keep = [i for i, m in enumerate(meta) if m["group"] not in groups]
    assert keep, f"exclude_groups {sorted(groups)} removes every prototype"
    return dict(prototypes=np.asarray(npz["prototypes"])[keep], metadata=json.dumps([meta[i] for i in keep]))


class AblationModel(nn.Module):
    """Contains ONLY the components of the chosen variant (nothing of removed families is instantiated)."""
    def __init__(self, cfg, proto_npz, emb_dims):
        super().__init__()
        validate_cfg(cfg)
        self.cfg = cfg
        self.fams = [f for f in FAMS if f in cfg["fams"]]
        self.use_proto, self.use_fusion = cfg["proto"], cfg["fusion"]
        self.expert_names = (self.fams if self.use_proto else []) + (["fus"] if self.use_fusion else [])
        K = len(self.expert_names)

        self.protos, self.heads, self.pools = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        if self.use_proto:
            excl = set(cfg.get("exclude_groups", []))
            for f in self.fams:
                npz = drop_groups(proto_npz[f], excl) if excl else proto_npz[f]
                self.protos[f] = HierarchicalPrototype(npz["prototypes"], npz["metadata"],
                                                       GROUPS[f], classifier=cfg.get("classifier", "mlp"))
                self.heads[f] = make_head(cfg.get("head", "mlp"), NUM_CLASSES)
        if self.use_fusion or cfg["router"]:
            for f in self.fams:
                self.pools[f] = EmbeddingAttentionPool(emb_dims[f])
        self.mixers = nn.ModuleDict()                     # empty for every existing variant -> old checkpoints load as before
        if cfg.get("xattn", False):
            for f in self.pools:
                self.mixers[f] = TokenMixer(emb_dims[f])
        fdim = sum(emb_dims[f] for f in self.fams)
        self.fusion = FusionMLP(fdim) if self.use_fusion else None
        self.router = Router(fdim, K) if cfg["router"] else None

    def forward(self, inputs):
        expert_logits, sims = {}, {}
        if self.use_proto:
            for f in self.fams:
                z, m = inputs[f]
                pl, sim = self.protos[f](z, m)
                expert_logits[f] = pl + self.heads[f](pl)
                sims[f] = sim
        h = None
        if len(self.pools) > 0:
                    h = None
        if len(self.pools) > 0:
            pooled = []
            for f in self.fams:
                z, m = inputs[f]
                if f in self.mixers:
                    z = self.mixers[f](z, m)              # the prototype experts above still saw the original tokens
                pooled.append(self.pools[f](z, m)[0])
            h = torch.cat(pooled, dim=1)
        if self.use_fusion:
            expert_logits["fus"] = self.fusion(h)
        experts = torch.stack([expert_logits[n] for n in self.expert_names], dim=-1)   # (B, C, K)
        if self.router is not None:
            w = self.router(h)
            logits = (experts * w).sum(dim=-1)
        else:
            w = None
            logits = experts.mean(dim=-1)      # K == 1 -> the single expert itself
        return logits, experts, w, sims
    
class NoHead(nn.Module):
    """expert = s_c * pl_c + b_c: per-statement scale and offset (calibration), NO class mixing.
    s_c = exp(log_s_c) > 0 keeps the expert monotone in the statement's own prototype score.
    b is set on the first training batch so every statement's logit starts centred (data-dependent init)."""
    def __init__(self, n):
        super().__init__()
        self.log_s = nn.Parameter(torch.zeros(n))
        self.b = nn.Parameter(torch.zeros(n))
        self.register_buffer("initialized", torch.tensor(False))
    def forward(self, x):                                  # AblationModel adds pl: pl + head(pl) = s*pl + b
        if self.training and not bool(self.initialized):
            with torch.no_grad():
                self.b.copy_(-x.mean(dim=0))
                self.initialized.fill_(True)
        return (torch.exp(self.log_s) - 1.0) * x + self.b

class PosLinear(nn.Module):
    """Read-out of ONE statement over its pooled prototype similarities with NON-NEGATIVE weights (softplus):
    the score only rises when the ECG looks MORE like one of the statement's prototypes, and every prototype's
    contribution is exactly weight x pooled similarity. The bias is set on the first training batch so the
    statement's logit starts centred (as in NoHead)."""
    def __init__(self, in_dim):
        super().__init__()
        w0 = 1.0 / max(in_dim, 1)
        self.raw = nn.Parameter(torch.full((in_dim,), float(np.log(np.expm1(w0)))))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("initialized", torch.tensor(False))

    def weight(self):
        return F.softplus(self.raw)

    def forward(self, x):                                  # (B, in_dim) -> (B, 1), like the MLP it replaces
        out = x @ self.weight().unsqueeze(1)
        if self.training and not bool(self.initialized):
            with torch.no_grad():
                self.bias.copy_(-out.mean().reshape(1))
                self.initialized.fill_(True)
        return out + self.bias

class LinearMix(NoHead):
    """expert = s_c * pl_c + b_c + sum_j M_cj pl_j: calibration + a sparse, readable class-to-class matrix."""
    def __init__(self, n):
        super().__init__(n)
        self.M = nn.Parameter(torch.zeros(n, n))
        self.register_buffer("offdiag", 1.0 - torch.eye(n))
    def matrix(self):
        return self.M * self.offdiag
    def forward(self, x):
        return super().forward(x) + x @ self.matrix().T
    def l1(self):
        return self.matrix().abs().sum()


def make_head(kind, n, mlp=None):
    if kind == "none":
        return NoHead(n)
    if kind == "linear":
        return LinearMix(n)
    return mlp(n, n) if mlp is not None else Head(n, n)

def count_params(model):
    return {name: sum(p.numel() for p in mod.parameters()) for name, mod in model.named_children()}


# =========================================================

# PROTOTYPE OPS  (EMA update + projection; same logic as your script, with the fixes we made)
# =========================================================
@torch.no_grad()
def group_prototype_update(proto_module, z, sim, labels, group_labels, fam, tok_mask, ema_momentum):
    prototypes = proto_module.proto.prototypes
    group_map = proto_module.group_map
    B, T, D = z.shape
    z_flat = z.reshape(-1, D)
    sim_flat = sim.reshape(-1, sim.shape[-1])
    labels_flat = labels.unsqueeze(1).repeat(1, T, 1).reshape(-1, labels.shape[1])
    group_flat = group_labels.reshape(-1)
    mask_flat = tok_mask.reshape(-1)
    gmap = GROUP_MAP[fam]

    for (subclass, superclass, group), proto_ids in group_map.items():
        proto_ids = proto_ids.to(z.device)
        proto_ids = proto_ids[(proto_ids >= 0) & (proto_ids < prototypes.shape[0])]
        if len(proto_ids) == 0:
            continue
        c_idx = SUBCLASSES.index(subclass)
        mask = (labels_flat[:, c_idx] == 1) & (group_flat >= 0) & mask_flat
        if group != "ALL":
            gi = gmap.get(group, None)
            if gi is not None:
                mask = mask & (group_flat == gi)
        idx = torch.where(mask)[0]
        if len(idx) < 3:
            continue
        z_sel = z_flat[idx]
        sim_sel = sim_flat[idx][:, proto_ids]
        assign = torch.softmax(sim_sel / 0.35, dim=1)
        conf = sim_sel.max(dim=1)[0]
        assign = assign * conf.unsqueeze(1)
        assign = assign / (assign.sum(dim=1, keepdim=True) + 1e-8)
        proto_update = assign.t() @ z_sel
        counts = assign.sum(dim=0).unsqueeze(1) + 1e-6
        proto_update = proto_update / counts
        prototypes[proto_ids] = F.normalize(ema_momentum * prototypes[proto_ids] + (1 - ema_momentum) * proto_update, dim=1)


def _proto_keys(pm, fam, device):
    """(class index, group id) of every prototype of one HierarchicalPrototype; group id -1 = group-free ("ALL")."""
    if getattr(pm, "_keys", None) is None:
        K = pm.proto.prototypes.shape[0]
        cls = torch.full((K,), -1, dtype=torch.long)
        gid = torch.full((K,), -1, dtype=torch.long)
        for (sub, _sup, grp), idx in pm.group_map.items():
            cls[idx] = SUBCLASSES.index(sub)
            gid[idx] = GROUP_MAP[fam].get(grp, -1) if grp != "ALL" else -1
        pm._keys = (cls, gid)
    return pm._keys[0].to(device), pm._keys[1].to(device)


def proto_cluster_sep(model, sims, inputs, y, gids=None):
    """ProtoECGNet-style grounding terms on the token-prototype cosines of one batch (sims[f]: (B, T, K)).
    clst: every prototype whose class occurs in the batch -> 1 - its highest cosine to a valid token of an ECG with
          that class (in the prototype's predicate group when the bank is grouped and gids are given), i.e. each
          prototype is pulled onto a real token of its class (and group).
    sep:  every ECG -> its highest cosine to a prototype of a class the ECG does not have (ProtoPNet separation).
    Means over prototypes / ECGs, then over the families with valid tokens. Returns (clst, sep)."""
    clst, sep, n = 0.0, 0.0, 0
    for f, s in sims.items():
        mask = inputs[f][1]                                                   # (B, T) valid tokens
        if f not in model.protos or not bool(mask.any()):
            continue
        cls, gid = _proto_keys(model.protos[f], f, s.device)
        ok_p = cls >= 0
        low = -4.0                                                            # below any cosine
        tok = mask.unsqueeze(-1)                                              # (B, T, 1)
        if gids is not None and bool((gid >= 0).any()):
            tok_g = tok & ((gid.view(1, 1, -1) < 0) | (gids[f].unsqueeze(-1) == gid.view(1, 1, -1)))
        else:
            tok_g = tok
        has = y[:, cls.clamp(min=0)] > 0                                       # (B, K) ECG has the prototype's class
        best_tok = s.masked_fill(~tok_g, low).amax(dim=1)                      # (B, K) best token of its group
        best = best_tok.masked_fill(~has, low).amax(dim=0)                     # (K,) best token of its class
        pull = ok_p & (best > low / 2)
        any_tok = s.masked_fill(~tok, low).amax(dim=1)                         # (B, K) best token of any group
        neg = any_tok.masked_fill(has | ~ok_p.view(1, -1), low).amax(dim=1)     # (B,) closest foreign prototype
        rec = mask.any(dim=1) & (neg > low / 2)
        if bool(pull.any()):
            clst = clst + (1.0 - best[pull]).mean()
        if bool(rec.any()):
            sep = sep + neg[rec].mean()
        n += 1
    if n == 0:
        z = y.new_zeros(())
        return z, z
    return clst / n, sep / n


def build_group_indices(meta, label_map, fam, all_group=False):
    """{(subclass, group): [row indices]} -- same semantics as before, without the slow per-row .iloc."""
    ids = meta["ecg_id"].values
    if "group" in meta.columns:                     # load_family sets it (assign_groups): the groups of the bank
        g = np.asarray(meta["group"].values, dtype=object)
    elif fam == "qrs":                              # raw QRS metadata: the old rule (no "uncertain" group)
        g = np.where(meta["p_rbbb"].values >= 0.5, "RBBB",
            np.where(meta["p_lbbb"].values >= 0.5, "LBBB",
            np.where(meta["p_narrow"].values >= 0.5, "NARROW", ""))).astype(object)
    else:
        g = np.asarray(meta["group"].values, dtype=object)
    valid = np.array([isinstance(x, str) and x != "" for x in g])
    if all_group:                                   # noweak: one pool per statement, every valid token
        valid = pd.Series(meta["group"]).map(GROUP_MAP[fam]).notna().values
        g = np.where(valid, "ALL", "").astype(object)    
    Y = np.zeros((len(ids), NUM_CLASSES), dtype=np.int8)
    for i, e in enumerate(ids):
        lab = label_map.get(int(e))
        if lab is not None:
            Y[i] = lab
    out = {}
    for c, sub in enumerate(SUBCLASSES):
        rows = np.where((Y[:, c] == 1) & valid)[0]
        if len(rows) == 0:
            continue
        for gname in np.unique(g[rows]):
            out[(sub, gname)] = rows[g[rows] == gname].tolist()
    return out


@torch.no_grad()
def project_prototypes(proto_module, all_embeddings, group_indices, hard=False):
    """soft (default): each prototype moves 20 % towards the mean of its 20 nearest tokens of its (subclass, group).
    hard: each prototype is REPLACED by its nearest token of its (subclass, group), distinct tokens within one key as
    long as there are enough (ProtoPNet / ProtoECGNet push). Returns {prototype: (row, cosine before)} for hard."""
    prototypes = proto_module.proto.prototypes
    out = {}
    for key, proto_ids in proto_module.group_map.items():
        proto_ids = proto_ids.to(prototypes.device)
        proto_ids = proto_ids[(proto_ids >= 0) & (proto_ids < prototypes.shape[0])]
        if len(proto_ids) == 0:
            continue
        sub, _sup, grp = key
        gkey = (sub, grp)
        if gkey not in group_indices or len(group_indices[gkey]) == 0:
            continue
        rows = torch.as_tensor(group_indices[gkey], device=all_embeddings.device)
        z = all_embeddings[rows]
        if hard:
            sims = F.normalize(prototypes[proto_ids], dim=1) @ z.T                      # (k, m)
            used = torch.zeros(len(rows), dtype=torch.bool, device=z.device)
            for i in sims.max(dim=1).values.argsort(descending=True).tolist():
                s = sims[i].masked_fill(used, -2.0) if not bool(used.all()) else sims[i]
                j = int(s.argmax())
                used[j] = True
                prototypes[proto_ids[i]] = z[j]
                out[int(proto_ids[i])] = (int(rows[j]), float(sims[i, j]))
            continue
        for k in proto_ids:
            sim = z @ prototypes[k]
            topk = torch.topk(sim, k=min(20, len(sim))).indices
            prototypes[k] = F.normalize(0.8 * prototypes[k] + 0.2 * z[topk].mean(dim=0), dim=0)
    return out


# =========================================================
# PREDICTION / METRICS
# =========================================================
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    fin, ys, ws = [], [], []
    ex = {n: [] for n in model.expert_names}
    for batch in loader:
        inputs, _, y = prepare_inputs(batch, model.fams, device)
        logits, experts, w, _ = model(inputs)
        fin.append(torch.sigmoid(logits).cpu().numpy())
        for k, n in enumerate(model.expert_names):
            ex[n].append(torch.sigmoid(experts[..., k]).cpu().numpy())
        ys.append(y.cpu().numpy())
        if w is not None:
            ws.append(w.cpu().numpy())
    return dict(final=np.vstack(fin), experts={n: np.vstack(v) for n, v in ex.items()},
                y=np.vstack(ys), w=np.concatenate(ws) if ws else None)


def macro_auc(labels, probs, idx=None):
    idx = range(labels.shape[1]) if idx is None else idx
    a = [roc_auc_score(labels[:, i], probs[:, i]) for i in idx if len(np.unique(labels[:, i])) > 1]
    return float(np.mean(a)) if a else float("nan")


def best_thresholds(labels, probs):
    thr = []
    for i in range(labels.shape[1]):
        y = labels[:, i] == 1
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.01, 0.9, 100):
            p = probs[:, i] > t
            tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
            f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thr.append(best_t)
    return np.array(thr)