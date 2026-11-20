"""
explain_ecg.py -- what did a trained ablation model use for ONE ECG?  (no retraining, any variant)

Put it next to ablation_common.py / ablation_common_super.py (downstream_classification/).

    # one test ECG: every statement the model predicts -> console table + figure + json
    python explain_ecg.py --variant all_full --mode full --seed 42 --ecg_id 12345
    # 3 test ECGs that carry CLBBB, or 3 random test ECGs with >= 1 predicted statement
    python explain_ecg.py --variant all_full --mode full --seed 42 --pick CLBBB --n 3
    python explain_ecg.py --variant all_full --mode full --seed 42 --n 3
    # the 5-superclass model
    python explain_ecg.py --task super --variant all_full --mode full --seed 42 --pick MI
    # is the explanation faithful?  prototype deletion test + coverage over test records
    python explain_ecg.py --variant all_full --mode full --seed 42 --deletion --n_del 200
    # prototype atlas for the physician rating: one PDF page per (statement, family) prototype
    python explain_ecg.py --variant all4_avg_linhead --mode full --seed 42 --atlas --same_group --hide_groups uncertain,unknown
    #   rating set: target pairs x 3 prototypes + 25 non-target reference pages + 15 blind wrong-label controls
    python explain_ecg.py ... --atlas --atlas_pairs targets --atlas_k 3 --atlas_nontarget 25 --atlas_controls 15
    # curation sheet for the cardiologists: the --curation_k most influential prototypes of every predicate group
    # with target statements (influence on the validation ECGs), one cross-out box per prototype
    python explain_ecg.py --variant all4_avg_linhead --mode full --seed 42 --split val --curation --curation_k 20 \
        --curation_k_fam st=40 --chunk 32
    #   the influence is cached: re-running with another K or layout only redraws (--curation_recompute: compute again)
    # GPUs busy -> run on the CPU
    CUDA_VISIBLE_DEVICES="" python explain_ecg.py ...

HOW ONE STATEMENT'S LOGIT IS DECOMPOSED  (exact up to the integration error, which is printed)

  logit_c = sum_k w_ck * e_kc                                     router weights (1/K without router)
  e_fc    = e_fc(absent) + sum_{token t, prototype p} A_f[t, p]   prototype expert of family f
  e_fus,c = e_fus,c(absent) + sum_{family, token t} B[t]          fusion expert: family + token only

  e(absent) = the expert's output when its evidence is absent. For a prototype expert that is the output
  at similarity 0 to every prototype, which is exactly its output when the family is dropped (modality
  dropout, seen in training); for the fusion expert it is the output with all families dropped.
  A, B = integrated gradients from that absent state to the actual input (midpoint rule, --steps).
  A is taken w.r.t. the token x prototype similarities, so it names the prototype AND the beat / lead.
  The router weights are held at their actual values (they depend on the embeddings, not on the
  similarities, so the prototype attributions are exact contributions to the final logit).

WHAT IS EXACT AND WHAT IS NOT
  * family / expert split: exact (it is how the model computes the logit)
  * prototype + token attributions: integrated gradients through the per-class MLPs and the Head; they
    add up to the expert's evidence (completeness error printed); --deletion tests them causally
  * the Head (pl + Head(pl)) mixes classes: evidence for CLBBB can come from LBBB prototypes;
    "own-statement share" = how much of the supporting evidence comes from the statement's own prototypes
  * the fusion expert has no prototypes: it is explained by family and token only
  * trained prototypes moved (gradient, EMA, projection): the nearest REAL training tokens are searched
    again in the train store with the TRAINED prototype vectors (cosine printed); "drift" = cosine between
    the trained prototype and its initial version in the *_prototypes_*.npz

SELF-CHECKS (the script stops if they fail)
  * the re-implemented expert forward (needed to expose similarities / attention) must reproduce the
    model's own expert logits -> a changed HierarchicalPrototype is detected, not silently mis-explained

OUTPUT (next to the checkpoint, in explanations/):
  ecg<id>.json                    every number printed, per statement (+ top-10 prototypes per family)
  ecg<id>_attr.npz                --save_attr: attribution of EVERY prototype / token, per statement + family
  ecg<id>_<statement>.png         12-lead ECG with the matching tokens shaded + one panel per prototype
                                  (this ECG's token vs the nearest real training token); .pdf with --fig_format pdf
  explain_deletion_<split>.csv    --deletion: one row per (ECG, statement, family, deletion)
  explain_coverage_<split>.csv    --deletion: one row per (ECG, statement): evidence shares, checks
  atlas/atlas_<split>_<pairs>.pdf         --atlas: one page per (statement, family) prototype, for the raters
  atlas/atlas_rating_<split>_<pairs>.csv  --atlas: empty rating sheet (item, statement, scores, comment)
  atlas/atlas_key_<split>_<pairs>.csv     --atlas: the key (selection, source segment, controls) -- not for raters
  curation/curation_<split>_k<K>[_st40].pdf   --curation: per predicate group, the K most influential prototypes
                                              (their real training segments), shuffled, a 1-5 rating (circle) and a
                                              "cannot judge" box per item = shown segment (prototypes on the same
                                              segment: one item);
                                              QRS: the beat in all 12 leads (token lead marked), PR/AV: the 10-s
                                              strip + one beat enlarged
  curation/curation_influence_<split>.npz     --curation: the influence of EVERY prototype (cache, reused)
  curation/curation_sheet_<split>_k<K>.csv    --curation: empty sheet for the raters, one row per item (item,
                                              finding, score 1-5, cannot_judge, comment)
  curation/curation_key_<split>_k<K>.csv      --curation: the key, one row per prototype (item, prototype id,
                                              influence, source segment, protos_on_item, control) -- not for
                                              raters; --curation_controls 0.1: + blind controls (proto -1);
                                              input of faithfulness_ablation.py --curation

CURATION INFLUENCE (--curation, a fixed rule, computed before anyone sees an image)
  For every predicate group with a priori target statements (CURATION_TARGETS = faithfulness_ablation.GROUP_TARGETS)
  and every --split ECG that carries one of them: the integrated-gradients contribution of each of the group's
  prototypes to that statement's FINAL logit (router weight x expert attribution, summed over the tokens); its
  positive part is summed over the ECGs. The read-outs are per-class MLPs, so this needs the integrated gradients
  (an exact weight x similarity split does not exist). --split val keeps the test ECGs for the before/after test.
"""
import argparse, ast, importlib, json, os, re, textwrap, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import ablation_common as AC        # paths, family files, group rules, VARIANTS (shared by both tasks)

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100
FAM_NAME = {"qrs": "QRS", "st": "ST", "prav": "PR/AV", "axv": "AXV", "fus": "fusion"}
FAM_COLOR = {"qrs": "#2a78d6", "st": "#eb6834", "prav": "#1baf7a", "axv": "#eda100"}
INK, INK2 = "#0b0b0b", "#52514e"
WARN = "#c0392b"                        # panel warnings: weak match / evidence cancelled within the family
WINDOW_COLS = [("beat_start_sample", "beat_end_sample"), ("episode_start", "episode_end"),
               ("start_sample", "end_sample")]
AXV_SHOW_LEADS = [0, 5, 6, 10]          # I, aVF, V1, V5 for 12-lead (AXV) tokens in the panels
# --overview: the embedder input of each family exactly as cut by e2e_common.SPEC (window length L in samples at
# 100 Hz, window start, mask channels = the weak labels q, and the part of the window where the masks hold q)
OV_SPEC = {
    "qrs":  dict(L=60, start="beat_start_sample", center="center_sample", span=("q_on", "q_off"), span_local=False,
                 nan=0.0, abstain=0.5, unit="one beat", where="on the QRS complex",
                 masks=[("p_wide", "wide QRS"), ("p_rbbb", "RBBB"), ("p_lbbb", "LBBB")]),
    "st":   dict(L=150, start="episode_start", center=None, span=("episode_st_start_sample", "episode_st_end_sample"),
                 span_local=True, nan=0.0, unit="episode", where="on the ST segments",
                 masks=[("p_up", "elevation"), ("p_down", "depression"), ("p_none", "no deviation")]),
    "prav": dict(L=1000, start=None, center=None, span=None, span_local=False, nan=0.0, unit="10 s strip",
                 where="on the whole strip",
                 masks=[("prob_normal", "normal"), ("prob_first_deg_avb", "1st-degree AVB"),
                        ("prob_wenckebach", "Wenckebach"), ("prob_mobitz_ii", "Mobitz II"),
                        ("prob_high_grade_block", "high-grade"), ("prob_short_pr", "short PR")]),
    "axv":  dict(L=60, start="beat_start_sample", center="center_sample", span=None, span_local=False, nan=0.5,
                 abstain=0.5, unit="one beat, 12 leads", where="on the whole beat",
                 masks=[("p_lad", "LAD"), ("p_rad", "RAD"), ("p_lvh_voltage", "LVH voltage"),
                        ("p_low_voltage", "low voltage"), ("p_prwp", "PRWP")]),
}
OV_GROUP = {"RBBB": "RBBB", "LBBB": "LBBB", "NARROW": "narrow QRS", "up": "ST elevation", "down": "ST depression",
            "none": "no ST deviation", "normal": "normal conduction", "first_deg_avb": "1st-degree AVB",
            "wenckebach": "Wenckebach", "mobitz_ii": "Mobitz II", "high_grade_block": "high-grade block",
            "short_pr": "short PR", "LAD": "LAD", "RAD": "RAD", "LVH_V": "LVH voltage", "LOW_V": "low voltage",
            "PRWP": "PRWP", "AXV_NORMAL": "normal axis"}
OV_AXV_LEADS = [0, 5]                   # I and aVF: the two leads that show the axis
OV_PRAV_SHOW_S = 3.0                    # PR/AV in stages 3 and 5: first seconds of the 10 s strip (square ECG paper)
OV_GROUP_MASK = {"RBBB": "p_rbbb", "LBBB": "p_lbbb", "NARROW": "p_wide", "up": "p_up", "down": "p_down", "none": "p_none",
                 "normal": "prob_normal", "first_deg_avb": "prob_first_deg_avb", "wenckebach": "prob_wenckebach",
                 "mobitz_ii": "prob_mobitz_ii", "high_grade_block": "prob_high_grade_block", "short_pr": "prob_short_pr",
                 "LAD": "p_lad", "RAD": "p_rad", "LVH_V": "p_lvh_voltage", "LOW_V": "p_low_voltage", "PRWP": "p_prwp"}


# --criteria: which labeling functions voted on a shown segment (this ECG and its nearest training segment).
# The votes are read from the run_* outputs of each family; QRS and AXV labels are set per record, so a segment
# can carry a label although none of the group's criteria fired on it.
LF_SRC = {"qrs": "snorkel_ptbxl_QRS_annotator/outputs/beat_level",
          "st": "snorkel_ptbxl_annotator/outputs/beat_level",
          "prav": "snorkel_ptbxl_PR_AV_annotator/outputs/sequence_level",
          "axv": "snorkel_ptbxl_AXV_annotator/outputs/beat_level"}
LF_GROUP = {"RBBB": ("rbbb",), "LBBB": ("lbbb",), "NARROW": ("wide", "narrow"),
            "up": ("up",), "down": ("down", "inversion"), "none": ("none", "normal_shape"),
            "normal": ("normal",), "first_deg_avb": ("first_degree",), "wenckebach": ("progressive",),
            "mobitz_ii": ("stable_pr_drop",), "high_grade_block": ("high_grade",), "short_pr": ("short_pr",),
            "LAD": ("lad",), "RAD": ("rad",), "LVH_V": ("lvh",), "LOW_V": ("low",), "PRWP": ("prwp",),
            "AXV_NORMAL": ("not_",)}
RECORD_LEVEL = {"qrs", "axv"}           # weak labels set per record and copied to its segments
_lf_cache = {}


def lf_votes(f, row):
    """{labeling function: number of votes} on the segment of a token row (abstains not counted), None if unknown"""
    rec = str(row.get("record", ""))
    if (f, rec) not in _lf_cache:
        p = AC.ROOT / LF_SRC[f] / f"{rec}.csv"
        _lf_cache[(f, rec)] = pd.read_csv(p) if p.exists() else None
    d = _lf_cache[(f, rec)]
    if d is None:
        return None
    if "lead" in d.columns and pd.notna(row.get("lead")):
        d = d[d["lead"] == int(row["lead"])]
    if f in ("qrs", "axv") and "beat_idx" in d.columns and pd.notna(row.get("beat_idx")):
        d = d[d["beat_idx"] == int(row["beat_idx"])]
    if f == "st" and "st_center_sample" in d.columns and pd.notna(row.get("episode_start")):
        d = d[(d["st_center_sample"] >= row["episode_start"]) & (d["st_center_sample"] < row["episode_end"])]
    fired = (d[[c for c in d.columns if c.startswith("lf_")]] != -1).sum(0)
    return {c[3:]: int(n) for c, n in fired.items() if n > 0}


def criteria_text(f, group, votes, n_max=2):
    """one short line: the criteria of the segment's group that fired on it (at most n_max names, +n for the rest)"""
    if votes is None:
        return "criteria: not available"
    keys = LF_GROUP.get(str(group))
    name = OV_GROUP.get(str(group), str(group))
    rel = {n.replace("seq_", ""): v for n, v in votes.items() if keys is None or any(k in n for k in keys)}
    if not rel:
        return f"no {name} criterion here" + (" (record label)" if f in RECORD_LEVEL else "")
    items = [n if v == 1 else f"{n} x{v}" for n, v in sorted(rel.items(), key=lambda kv: -kv[1])]
    more = f" +{len(items) - n_max}" if len(items) > n_max else ""
    return "criteria: " + ", ".join(items[:n_max]) + more


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def safe(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")


# =========================================================
# LOADING
# =========================================================
def task_module(task):
    if task == "super":
        C = importlib.import_module("ablation_common_super")
        return C, list(C.SUPERCLASSES)
    return AC, list(AC.SUBCLASSES)


def torch_load(path, dev):
    try:
        return torch.load(path, map_location=dev, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=dev)


class ProtoInfo:
    """Metadata of one family's prototypes + trained vectors + drift from the initial npz prototypes."""
    def __init__(self, meta, init, trained, task, classes):
        key = "superclass" if task == "super" else "subclass"
        self.task = task
        self.stmt = np.array([m[key] for m in meta], dtype=object)
        self.group = np.array([m["group"] for m in meta], dtype=object)
        self.sup = np.array([m.get("superclass", "ALL") for m in meta], dtype=object)
        cidx = {c: i for i, c in enumerate(classes)}
        self.stmt_idx = np.array([cidx.get(s, -1) for s in self.stmt])
        self.trained = l2n(trained)
        self.drift = ((self.trained * l2n(init)).sum(1) if init.shape == trained.shape
                      else np.full(len(trained), np.nan))

    def label(self, p):
        s = f"{self.stmt[p]}/{self.group[p]}"
        if self.task != "super" and self.sup[p] != "ALL":
            s += f"/{self.sup[p]}"
        return s


def load_model(C, args, classes, dev):
    odir = C.out_dir(args.variant, args.mode, args.seed, args.smoke)
    ck_path = odir / "best.pt"
    assert ck_path.exists(), f"no checkpoint at {ck_path} -- train this variant first"
    ck = torch_load(ck_path, dev)
    is_super = ck.get("task") == "superclass"
    assert is_super == (args.task == "super"), f"{ck_path}: task of the checkpoint != --task {args.task}"
    assert ck["variant"] == args.variant and ck["mode"] == args.mode and ck["seed"] == args.seed, \
        f"checkpoint metadata {ck['variant']}/{ck['mode']}/{ck['seed']} != requested"
    cfg = ck["cfg"]
    assert cfg == AC.VARIANTS[args.variant], "the stored architecture differs from VARIANTS in ablation_common.py"
    fams = [f for f in AC.FAMS if f in cfg["fams"]]
    proto_npz, metas, inits = {}, {}, {}
    if cfg["proto"]:
        for f in fams:
            pp = C.proto_path(f, args.mode)
            if args.task == "super" and "proto_md5" in ck:
                assert C.file_md5(pp) == ck["proto_md5"][f], f"{pp.name} was rebuilt after training -> retrain"
            z = np.load(pp, allow_pickle=True)
            proto_npz[f] = dict(prototypes=z["prototypes"], metadata=z["metadata"].item())
            metas[f] = json.loads(proto_npz[f]["metadata"])
            inits[f] = np.asarray(z["prototypes"], dtype=np.float32)
    model = C.AblationModel(cfg, proto_npz, ck["emb_dims"]).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pinfo = {}
    for f in model.protos:
        trained = model.protos[f].proto.prototypes.detach().float().cpu().numpy()
        assert len(metas[f]) == len(trained), f"{f}: {len(metas[f])} prototype metadata rows vs {len(trained)} prototypes"
        pinfo[f] = ProtoInfo(metas[f], inits[f], trained, args.task, classes)
    print(f"=== {args.task} | {args.variant} | {args.mode} | seed {args.seed} | experts {model.expert_names} | "
          f"ckpt epoch {ck['epoch']} (val {ck['best_val_auc']:.4f}) | device {dev}")
    for f, pi in pinfo.items():
        print(f"    {FAM_NAME[f]:6s} {len(pi.stmt):6d} prototypes | drift from the npz: median cos "
              f"{np.nanmedian(pi.drift):.3f} (5th pct {np.nanpercentile(pi.drift, 5):.3f})")
    return model, ck, odir, fams, pinfo


def get_thresholds(C, model, odir, args, label_map, fams, dev, n_cls):
    fz = odir / "test_probs.npz"
    if fz.exists():
        z = np.load(fz, allow_pickle=True)
        if "thresholds" in z.files and len(z["thresholds"]) == n_cls:
            return np.asarray(z["thresholds"], dtype=float), "F1-optimal on val (saved by the eval script)"
    print("computing F1 thresholds on val ...")
    dv = C.load_split(args.mode, "val", fams, args.skip_fresh_check)
    rv = C.select_records(dv, label_map, "val", fams, "all")
    P = C.predict(model, C.make_loader(rv, dv, fams, label_map, batch_size=64), dev)
    return C.best_thresholds(P["y"], P["final"]), "F1-optimal on val (computed now)"


def prep(C, batch, fams, dev, task):
    out = C.prepare_inputs(batch, fams, dev)
    return (out[0], out[1]) if task == "super" else (out[0], out[2])


def one_record(X, rec):
    loader = X.C.make_loader([rec], X.data, X.model.fams, X.label_map, batch_size=1)
    return prep(X.C, next(iter(loader)), X.model.fams, X.dev, X.task)


def expert_inputs(inputs, f, task):
    t = inputs[f]
    return t[0], t[1], (t[2] if task == "super" else None)


# =========================================================
# TOKENS, TRAIN STORE, RAW SIGNALS  (no torch)
# =========================================================
def token_info(row, n_samples=1000):
    def val(col):
        return row[col] if (col in row.index and pd.notna(row[col])) else None
    lead = val("lead")
    leads = [int(lead)] if lead is not None else list(range(12))
    win = None
    for a, b in WINDOW_COLS:
        if val(a) is not None and val(b) is not None:
            win = (int(val(a)), int(val(b)))
            break
    if val("beat_idx") is not None:
        where = f"beat {int(val('beat_idx'))}"
    elif win is not None:
        where = f"{win[0] / FS:.1f}-{win[1] / FS:.1f}s"
    else:
        where = "10s"
    g = val("group")
    lead_txt = LEADS[int(lead)] if lead is not None else "12-lead"
    return dict(label=f"{lead_txt} {where}" + (f" [{g}]" if g else ""), leads=leads,
                win=win if win is not None else (0, n_samples), group=str(g) if g else "",
                ecg_id=int(val("ecg_id")) if val("ecg_id") is not None else None)


def token_rows(data, f, rec):
    meta = data[f]["meta"]
    if "group" not in meta.columns:                     # superclass loader does not assign groups
        meta["group"] = AC.assign_groups(f, meta)
    idx = data[f]["groups"].get(rec)
    return None if idx is None else meta.iloc[idx]


class Store:
    """Train vector store of one family (the tokens the model was trained on), for nearest-token search."""
    def __init__(self, f, mode):
        emb_p, meta_p = AC.family_paths(f, mode, "train")
        self.meta = pd.read_csv(meta_p)
        self.meta["ecg_id"] = self.meta["record"].astype(str).str.split("_").str[0].astype(int)
        self.meta["group"] = AC.assign_groups(f, self.meta)
        self.valid = pd.Series(self.meta["group"]).map(AC.GROUP_MAP[f]).notna().values
        self.emb = np.load(emb_p, mmap_mode="r")
        assert len(self.emb) == len(self.meta), f"{f}: store embeddings vs metadata rows"

    def nearest(self, vecs, k, pool=64, chunk=65536, leads=None, groups=None, exclude=None):
        """Top-k most similar valid store tokens per vector, at most one token per record.
        leads:  optional list (one per vector) of a lead index -> only store tokens of that lead (None = any lead)
        groups: optional list (one per vector) of a predicate group -> only store tokens with that weak label
        exclude: optional list of groups -> never return store tokens with these weak labels"""
        n = len(vecs)
        lead_col = self.meta["lead"].values if (leads is not None and "lead" in self.meta.columns) else None
        group_col = self.meta["group"].astype(str).values if (groups is not None or exclude) else None
        top_s = np.full((n, 0), -np.inf, dtype=np.float32)
        top_i = np.zeros((n, 0), dtype=np.int64)
        for st in range(0, len(self.emb), chunk):
            E = l2n(np.asarray(self.emb[st:st + chunk], dtype=np.float32))
            s = vecs.astype(np.float32) @ E.T
            s[:, ~self.valid[st:st + len(E)]] = -np.inf
            if lead_col is not None:
                lc = lead_col[st:st + len(E)]
                for r, l in enumerate(leads):
                    if l is not None:
                        s[r, lc != l] = -np.inf
            if group_col is not None:
                gc = group_col[st:st + len(E)]
                if exclude:
                    s[:, np.isin(gc, exclude)] = -np.inf
                for r, g in enumerate(groups or []):
                    if g is not None:
                        s[r, gc != g] = -np.inf
            kk = min(pool, s.shape[1])
            part = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
            top_s = np.concatenate([top_s, np.take_along_axis(s, part, 1)], 1)
            top_i = np.concatenate([top_i, part + st], 1)
            if top_s.shape[1] > pool:
                keep = np.argpartition(-top_s, pool - 1, axis=1)[:, :pool]
                top_s, top_i = np.take_along_axis(top_s, keep, 1), np.take_along_axis(top_i, keep, 1)
        order = np.argsort(-top_s, axis=1)
        top_s, top_i = np.take_along_axis(top_s, order, 1), np.take_along_axis(top_i, order, 1)
        ids = self.meta["ecg_id"].values
        out = []
        for r in range(n):
            seen, lst = set(), []
            for s_, i_ in zip(top_s[r], top_i[r]):
                if not np.isfinite(s_):
                    break
                e = int(ids[i_])
                if e in seen:
                    continue
                seen.add(e)
                lst.append((int(i_), float(s_)))
                if len(lst) == k:
                    break
            out.append(lst)
        return out


class Signals:
    """Raw 100 Hz PTB-XL signals in mV (for the figures only): wfdb, else the end-to-end cache of records100
    (prepare_e2e.py: the same wfdb p_signal, one array)."""
    RAW_CACHE = AC.ROOT / "snorkel_ptbxl_annotator/outputs/shared_embedder_full_ecg/cache"

    def __init__(self):
        db = pd.read_csv(AC.ROOT / "ptbxl/ptbxl_database.csv", usecols=["ecg_id", "filename_lr"])
        self.path = dict(zip(db.ecg_id.astype(int), db.filename_lr))
        self.cache, self.raw = {}, None
        try:
            import wfdb
            self.wfdb = wfdb
        except ImportError:
            self.wfdb = None
            f, fi = self.RAW_CACHE / "ptbxl_records100.npy", self.RAW_CACHE / "ptbxl_records100_ecg_ids.npy"
            if f.exists() and fi.exists():
                self.raw = (np.load(f, mmap_mode="r"), {int(e): i for i, e in enumerate(np.load(fi))})
                print(f"wfdb not importable -> raw signals from {f}")
            else:
                print("WARNING: wfdb not importable and no signal cache -> no figures")

    def get(self, ecg_id):
        if self.wfdb is None:
            if self.raw is None or ecg_id not in self.raw[1]:
                return None
            if ecg_id not in self.cache:
                self.cache[ecg_id] = np.nan_to_num(np.asarray(self.raw[0][self.raw[1][ecg_id]], dtype=np.float32))
            return self.cache[ecg_id]
        if ecg_id not in self.path:
            return None
        if ecg_id not in self.cache:
            sig, _ = self.wfdb.rdsamp(str(AC.ROOT / "ptbxl" / self.path[ecg_id]))
            self.cache[ecg_id] = np.nan_to_num(sig.T.astype(np.float32))           # (12, T) in mV
        return self.cache[ecg_id]


# =========================================================
# PROTOTYPE EXPERT, RE-IMPLEMENTED FROM THE SIMILARITIES
# (same operations, same modules, same order as HierarchicalPrototype.forward + Head)
# =========================================================
def proto_sim(pm, z, task):
    """sim_raw = cosine similarities of the PrototypeLayer; sim = what the expert actually pools."""
    sim_raw = pm.proto(z)
    sim = sim_raw * (1.0 + 19.0 * torch.sigmoid(pm.temperature_raw))
    if task != "super":
        sim = sim * torch.sigmoid(pm.proto_gate)
    return sim_raw, sim


def expert_from_sim(pm, head, sim, mask, probs, task, classes, C):
    """Expert logits e = pl + Head(pl) computed from `sim` (B, T, P). Returns (e, pl)."""
    B = sim.shape[0]
    outs = []
    sups = [None] if task == "super" else C.SUPERCLASS_KEYS
    use_bl = task != "super" and getattr(pm, "use_baseline", True)     # the poslin read-out has no logsumexp term
    for c_idx, cname in enumerate(classes):
        feats, base = [], []
        for group in pm.groups:
            for sup in sups:
                key = (cname, group) if task == "super" else (cname, sup, group)
                if key not in pm.group_map:
                    continue
                s = sim[:, :, pm.group_map[key].to(sim.device)]
                if use_bl:
                    bl = torch.logsumexp(s, dim=2)                    # real prototypes only
                if s.shape[-1] < pm.max_group_dim:
                    s = F.pad(s, (0, pm.max_group_dim - s.shape[-1]))
                if use_bl:
                    bp, _ = pm.attn_baseline(bl.unsqueeze(-1), mask)
                    base.append(bp.squeeze(-1))
                pooled, _ = pm.attn(s, mask)
                if task == "super":
                    pooled = pooled * (0.5 + 0.5 * C._group_strength(group, probs, mask))
                pooled = pooled * torch.clamp(pm.group_scale[group], min=0.01, max=10.0)
                feats.append(pooled)
        if not feats:
            outs.append(pm.bias[c_idx].expand(B))
            continue
        out = pm.classifiers[cname](torch.cat(feats, dim=1)).squeeze(-1)
        if use_bl:
            out = out + torch.stack(base, dim=1).sum(dim=1)
        outs.append(out)
    pl = torch.stack(outs, dim=1)
    return pl + head(pl), pl


def ig_proto(X, pm, head, sim, m, p, targets):
    """Integrated gradients of the expert logits of `targets` from sim = 0 (family absent) to sim.
    Returns attr (n_targets, T, P) with attr[j].sum() ~= e(sim)[c_j] - e(0)[c_j], e(sim), e(0)."""
    steps, chunk = X.args.steps, X.args.chunk
    G = torch.zeros((len(targets),) + tuple(sim.shape[1:]), device=sim.device)
    alphas = (torch.arange(steps, device=sim.device, dtype=sim.dtype) + 0.5) / steps
    with torch.enable_grad():
        for a in alphas.split(chunk):
            n = len(a)
            s = (a.view(-1, 1, 1) * sim).detach().requires_grad_(True)            # (n, T, P)
            e, _ = expert_from_sim(pm, head, s, m.expand(n, -1),
                                   None if p is None else p.expand(n, -1, -1), X.task, X.classes, X.C)
            for j, c in enumerate(targets):
                g, = torch.autograd.grad(e[:, c].sum(), s, retain_graph=j < len(targets) - 1)
                G[j] += g.sum(0)
    attr = G / steps * sim[0]
    with torch.no_grad():
        e1, _ = expert_from_sim(pm, head, sim, m, p, X.task, X.classes, X.C)
        e0, _ = expert_from_sim(pm, head, torch.zeros_like(sim), m, p, X.task, X.classes, X.C)
    return attr, e1[0], e0[0]


def fusion_forward(model, zs, ms):
    pooled = []
    for f in model.fams:
        z, m = zs[f], ms[f]
        if f in model.mixers:
            z = model.mixers[f](z, m)
        pooled.append(model.pools[f](z, m)[0])
    return model.fusion(torch.cat(pooled, dim=1))


def ig_fusion(X, inputs, targets):
    """Integrated gradients of the fusion expert from 'all families dropped' (z = 0) to the tokens.
    Returns B {fam: (n_targets, T)} per-token attributions, e(z), e(0)."""
    model, steps, chunk = X.model, X.args.steps, X.args.chunk
    fams = model.fams
    z0 = {f: inputs[f][0] for f in fams}
    m0 = {f: inputs[f][1] for f in fams}
    dev = z0[fams[0]].device
    G = {f: torch.zeros((len(targets),) + tuple(z0[f].shape[1:]), device=dev) for f in fams}
    alphas = (torch.arange(steps, device=dev, dtype=torch.float32) + 0.5) / steps
    with torch.enable_grad():
        for a in alphas.split(chunk):
            n = len(a)
            zs = {f: (a.view(-1, 1, 1) * z0[f]).detach().requires_grad_(True) for f in fams}
            ms = {f: m0[f].expand(n, -1) for f in fams}
            e = fusion_forward(model, zs, ms)
            for j, c in enumerate(targets):
                gs = torch.autograd.grad(e[:, c].sum(), [zs[f] for f in fams],
                                         retain_graph=j < len(targets) - 1, allow_unused=True)
                for f, g in zip(fams, gs):
                    if g is not None:
                        G[f][j] += g.sum(0)
    B = {f: (G[f] / steps * z0[f][0]).sum(-1) for f in fams}
    with torch.no_grad():
        e1 = fusion_forward(model, z0, m0)[0]
        e0 = fusion_forward(model, {f: torch.zeros_like(z0[f]) for f in fams}, m0)[0]
    return B, e1, e0


@torch.no_grad()
def deletion_logits(X, pm, head, sim, m, p, variants, c):
    """Expert logit of class c with the similarities to each variant's prototypes set to 0 (all tokens)."""
    out = []
    for st in range(0, len(variants), X.args.chunk):
        vs = variants[st:st + X.args.chunk]
        n = len(vs)
        S = sim.expand(n, -1, -1).clone()
        for v, ids in enumerate(vs):
            S[v, :, torch.as_tensor(np.asarray(ids), dtype=torch.long, device=S.device)] = 0
        e, _ = expert_from_sim(pm, head, S, m.expand(n, -1), None if p is None else p.expand(n, -1, -1),
                               X.task, X.classes, X.C)
        out.append(e[:, c].float().cpu().numpy())
    return np.concatenate(out)


# =========================================================
# ONE ECG
# =========================================================
def run_record(X, rec, targets=None, must=(), only=None):
    """Forward + forward check + attributions for the target classes of one record (only: these families)."""
    model = X.model
    inputs, y = one_record(X, rec)
    with torch.no_grad():
        logits, experts, w, _ = model(inputs)
    L = logits[0].float().cpu().numpy()
    prob = sigmoid(L)
    yv = y[0].cpu().numpy()
    if targets is None:
        pos = np.flatnonzero(prob >= X.thr)
        targets = [int(t) for t in pos[np.argsort(-prob[pos])][:X.args.max_statements]] or [int(np.argmax(prob))]
        targets += [int(c) for c in must if int(c) not in targets]
    names = model.expert_names
    K = len(names)
    W = w[0].float().cpu().numpy() if w is not None else np.full((len(X.classes), K), 1.0 / K)
    E = experts[0].float().cpu().numpy()
    fam_out, max_diff, absent_diff = {}, 0.0, 0.0
    for k, f in enumerate(names):
        if f == "fus" or (only is not None and f not in only):
            continue
        pm, head = model.protos[f], model.heads[f]
        z, m, p = expert_inputs(inputs, f, X.task)
        with torch.no_grad():
            sim_raw, sim = proto_sim(pm, z, X.task)
            e_chk, pl = expert_from_sim(pm, head, sim, m, p, X.task, X.classes, X.C)
            z0, m0 = torch.zeros_like(z), torch.zeros_like(m)          # the family dropped, as in training
            pl_drop = pm(z0, m0, p) if X.task == "super" else pm(z0, m0)[0]
            e_drop = (pl_drop + head(pl_drop))[0]
        max_diff = max(max_diff, float((e_chk[0] - experts[0, :, k]).abs().max()))
        attr, e1, e0 = ig_proto(X, pm, head, sim, m, p, targets)
        absent_diff = max(absent_diff, float((e_drop - e0).abs().max()))
        fam_out[f] = dict(k=k, attr=attr.float().cpu().numpy(), e1=e1.float().cpu().numpy(),
                          e0=e0.float().cpu().numpy(), pl=pl[0].float().cpu().numpy(),
                          sim_raw=sim_raw[0].float().cpu().numpy())
    fus = None
    if "fus" in names:
        kf = names.index("fus")
        Bf, ef1, ef0 = ig_fusion(X, inputs, targets)
        max_diff = max(max_diff, float((ef1 - experts[0, :, kf]).abs().max()))
        fus = dict(k=kf, B={f: v.float().cpu().numpy() for f, v in Bf.items()},
                   e1=ef1.float().cpu().numpy(), e0=ef0.float().cpu().numpy())
    tol = 1e-3 * max(1.0, float(np.abs(E).max()))
    if max_diff > tol:
        raise RuntimeError(f"forward check failed: re-implemented expert logits differ from the model's by "
                           f"{max_diff:.2e} (> {tol:.1e}). HierarchicalPrototype / Head / fusion in your "
                           f"ablation_common differ from what this script re-implements -> send me the file.")
    return dict(rec=rec, targets=targets, L=L, prob=prob, yv=yv, W=W, E=E, fam_out=fam_out, fus=fus,
                max_diff=max_diff, absent_diff=absent_diff)


def top_tokens(vals, rows, n=3):
    order = np.argsort(-np.abs(vals))[:n]
    out = []
    for t in order:
        if abs(vals[t]) < 1e-6:
            continue
        lab = token_info(rows.iloc[t])["label"] if rows is not None and t < len(rows) else f"token {t}"
        out.append((lab, float(vals[t])))
    return out


def proto_item(X, f, p, val, fo, j, rows, tok_mask=None, token=None):
    a_tp = np.asarray(fo["attr"][j][:, p], dtype=float)
    score = np.sign(val) * a_tp if val != 0 else a_tp.copy()
    if tok_mask is not None and tok_mask.any():                     # matching token among the allowed tokens only
        score = np.where(tok_mask[:len(score)], score, -np.inf)
    t = int(np.argmax(score)) if token is None else int(token)    # token given: segment-first panels
    ti = (token_info(rows.iloc[t]) if rows is not None and t < len(rows)
          else dict(label="?", leads=list(range(12)), win=(0, 1000), group=""))
    pi = X.pinfo[f]
    crit = (criteria_text(f, ti["group"], lf_votes(f, rows.iloc[t]))
            if getattr(X.args, "criteria", False) and rows is not None and t < len(rows) else None)
    return dict(fam=f, proto=int(p), contrib=float(val), proto_label=pi.label(p), statement=str(pi.stmt[p]),
                group=str(pi.group[p]), drift=float(pi.drift[p]), token=t, token_label=ti["label"],
                token_group=ti["group"], cos=float(fo["sim_raw"][t, p]), q_leads=ti["leads"], q_win=ti["win"],
                q_crit=crit, exemplars=[])


def statement_result(X, RR, j, c, rows):
    names, W, E = X.model.expert_names, RR["W"], RR["E"]
    fam_out, fus = RR["fam_out"], RR["fus"]
    experts = []
    for k, n in enumerate(names):
        r = dict(expert=n, weight=float(W[c, k]), expert_logit=float(E[c, k]), contribution=float(W[c, k] * E[c, k]))
        if n in fam_out:
            fo = fam_out[n]
            r.update(pl=float(fo["pl"][c]), head=float(E[c, k] - fo["pl"][c]), reference=float(fo["e0"][c]),
                     evidence=float(fo["e1"][c] - fo["e0"][c]), ig_sum=float(fo["attr"][j].sum()))
        elif n == "fus" and fus is not None:
            r.update(reference=float(fus["e0"][c]), evidence=float(fus["e1"][c] - fus["e0"][c]),
                     ig_sum=float(sum(v[j].sum() for v in fus["B"].values())))
        experts.append(r)
    dec = dict(reference=sum(r["weight"] * r["reference"] for r in experts),
               prototype_evidence=sum(r["weight"] * r["evidence"] for r in experts if r["expert"] != "fus"),
               fusion_evidence=sum(r["weight"] * r["evidence"] for r in experts if r["expert"] == "fus"),
               integration_error=sum(abs(r["weight"]) * abs(r["ig_sum"] - r["evidence"]) for r in experts))

    cand_pos, cand_neg, groups, tokens, per_family, arrays, amats = [], [], {}, {}, {}, {}, {}
    by_stmt = {}
    own_pos = tot_pos = 0.0
    for f, fo in fam_out.items():
        wk = W[c, fo["k"]]
        a = wk * fo["attr"][j]                                   # (T, P) in final-logit units
        ap = a.sum(0)
        pi = X.pinfo[f]
        g = pd.Series(ap).groupby(pi.group).sum().sort_values(ascending=False)
        groups[f] = {str(k_): float(v) for k_, v in g.items()}
        pos = np.clip(ap, 0, None)
        own_pos += float(pos[pi.stmt_idx == c].sum())
        tot_pos += float(pos.sum())
        for k_, v in pd.Series(pos).groupby(pi.stmt).sum().items():
            by_stmt[k_] = by_stmt.get(k_, 0.0) + float(v)
        tokens[f] = top_tokens(a.sum(1), rows[f])
        per_family[f] = [dict(proto=int(p), prototype_of=pi.label(p), contrib=float(ap[p]))
                         for p in np.argsort(-ap)[:10] if ap[p] > 0]
        arrays[f] = (ap.astype(np.float32), a.sum(1).astype(np.float32))
        amats[f] = a                                             # (T, P): token x prototype, final-logit units
        for p in np.argsort(-ap)[:X.args.top]:
            if ap[p] > 0:
                cand_pos.append((float(ap[p]), f, int(p)))
        for p in np.argsort(ap)[:3]:
            if ap[p] < 0:
                cand_neg.append((float(ap[p]), f, int(p)))
    top = [proto_item(X, f, p, v, fam_out[f], j, rows[f]) for v, f, p in sorted(cand_pos, reverse=True)[:X.args.top]]
    against = [proto_item(X, f, p, v, fam_out[f], j, rows[f]) for v, f, p in sorted(cand_neg)[:3]]
    # --hide_groups (e.g. uncertain,unknown): share of the supporting evidence that comes from those groups,
    # per family and in total -- used to choose the panels, by --rank, and printed in the figure title
    # Hidden = evidence from a prototype of a hidden group OR from a token of THIS ECG whose weak label is a
    # hidden group (the labeler abstained). Panels only use (named prototype, labelled token) evidence.
    hide = [g.strip() for g in getattr(X.args, "hide_groups", "").split(",") if g.strip()]
    hidden, hid_pos, all_pos, proto_ok, tok_ok = {}, 0.0, 0.0, {}, {}
    for f in fam_out:
        proto_ok[f] = ~np.isin(X.pinfo[f].group.astype(str), hide)
        T = amats[f].shape[0]
        tg = (rows[f]["group"].astype(str).values[:T] if (rows[f] is not None and "group" in rows[f].columns)
              else np.array([""] * T))
        tok_ok[f] = ~np.isin(tg, hide) if hide else np.ones(T, bool)
        if hide:
            pos = np.clip(amats[f], 0, None)
            named = float(pos[tok_ok[f]][:, proto_ok[f]].sum())
            if pos.sum() > 0:
                hidden[f] = 1.0 - named / float(pos.sum())
            hid_pos += float(pos.sum()) - named
            all_pos += float(pos.sum())
    hidden_total = hid_pos / all_pos if all_pos > 0 else 0.0
    # --per_family K panels, two ways of choosing them:
    #   prototypes: the K prototypes of each family with the largest contribution, each at its strongest segment
    #   segments:   the K segments of THIS ECG with the largest contribution (summed over prototypes), each with
    #               the prototype that carries most of it -- "which parts of this ECG mattered most"
    panels = None
    if getattr(X.args, "per_family", 0) > 0:
        panels = []
        for f in [g for g in AC.FAMS if g in fam_out]:
            A, K = amats[f], X.args.per_family
            if getattr(X.args, "panel_mode", "prototypes") == "segments":
                seg = A[:, proto_ok[f]].sum(1)                      # token total over the (named) prototypes
                seg = np.where(tok_ok[f], seg, -np.inf)
                for t in np.argsort(-seg)[:K]:
                    if not np.isfinite(seg[t]) or seg[t] <= 0:
                        continue
                    p = int(np.argmax(np.where(proto_ok[f], A[t], -np.inf)))
                    it = proto_item(X, f, p, float(A[t, p]), fam_out[f], j, rows[f], token=int(t))
                    it.update(seg_total=float(seg[t]), proto_part=float(A[t, p]), contrib=float(seg[t]),
                              seg_share=float(seg[t] / max(np.clip(A, 0, None).sum(), 1e-8)))
                    panels.append(it)
                continue
            ap_all = arrays[f][0]
            ap_f = A[tok_ok[f]].sum(0) if hide else ap_all          # evidence from the labelled tokens only
            for p in [p for p in np.argsort(-ap_f) if proto_ok[f][p]][:K]:
                if ap_f[p] > 0:
                    it = proto_item(X, f, int(p), float(ap_f[p]), fam_out[f], j, rows[f],
                                    tok_mask=tok_ok[f] if hide else None)
                    it["contrib_all"] = float(ap_all[p])            # incl. tokens the labeler abstained on
                    panels.append(it)
    cname = X.classes[c]
    others = sorted(((k_, v) for k_, v in by_stmt.items() if k_ != cname), key=lambda kv: -kv[1])[:3]

    fusion = {}
    if fus is not None:
        wf = W[c, fus["k"]]
        for f, b in fus["B"].items():
            bf = wf * b[j]
            fusion[f] = dict(total=float(bf.sum()), tokens=top_tokens(bf, rows[f]))
    return dict(statement=cname, idx=int(c), prob=float(RR["prob"][c]), threshold=float(X.thr[c]),
                true=bool(RR["yv"][c] > 0), logit=float(RR["L"][c]), experts=experts, decomposition=dec,
                groups=groups, top=top, against=against, panels=panels, hidden_share=hidden,
                hidden_total=hidden_total, prototype_tokens=tokens,
                top10_per_family=per_family,
                _arrays=arrays,
                own_statement_share=(own_pos / tot_pos if tot_pos > 0 else float("nan")),
                other_statements=[(k_, v / tot_pos if tot_pos > 0 else 0.0) for k_, v in others],
                fusion=fusion)


def add_exemplars(X, statements):
    """Nearest real training tokens of every shown prototype (trained vectors, train store).
    --same_lead:  only training tokens from the lead of this ECG's matching token
    --same_group: only training tokens whose weak label is the prototype's predicate group
    (each restriction is dropped again if no training token satisfies it)."""
    def lead_of(it):
        return int(it["q_leads"][0]) if (X.args.same_lead and len(it["q_leads"]) == 1) else None

    def group_of(it):
        return str(it["group"]) if X.args.same_group else None
    need = {}
    for S in statements:
        for it in S["top"] + S["against"] + (S.get("panels") or []):
            need.setdefault(it["fam"], set()).add((it["proto"], lead_of(it), group_of(it)))
    found = {}
    for f, keys in need.items():
        if f not in X.stores:
            print(f"loading the {FAM_NAME[f]} train store for the nearest training tokens ...")
            X.stores[f] = Store(f, X.args.mode)
        keys = sorted(keys, key=lambda k: (k[0], -1 if k[1] is None else k[1], k[2] or ""))
        ids = [p for p, _, _ in keys]
        vecs, st = X.pinfo[f].trained[ids], X.stores[f]
        hide = [g.strip() for g in X.args.hide_groups.split(",") if g.strip()]      # never retrieve these labels
        res = st.nearest(vecs, X.args.n_exemplars, leads=[l for _, l, _ in keys], groups=[g for _, _, g in keys],
                         exclude=hide)
        if any(len(lst) == 0 for lst in res):                       # relax: same group, any lead
            alt = st.nearest(vecs, X.args.n_exemplars, groups=[g for _, _, g in keys], exclude=hide)
            res = [lst if lst else a for lst, a in zip(res, alt)]
        if any(len(lst) == 0 for lst in res):                       # relax: any labelled token
            alt = st.nearest(vecs, X.args.n_exemplars, exclude=hide)
            res = [lst if lst else a for lst, a in zip(res, alt)]
        meta = st.meta
        for (p, lead, grp), lst in zip(keys, res):
            exs = []
            for i_, s_ in lst:
                ti = token_info(meta.iloc[i_])
                lab = X.label_map.get(ti["ecg_id"])
                si = X.pinfo[f].stmt_idx[p]
                exs.append(dict(store_row=i_, ecg_id=ti["ecg_id"], cos=s_, label=ti["label"], leads=ti["leads"],
                                win=ti["win"], has_statement=(bool(lab[si]) if (lab is not None and si >= 0) else None),
                                crit=(criteria_text(f, ti["group"], lf_votes(f, meta.iloc[i_]))
                                      if getattr(X.args, "criteria", False) else None)))
            found[(f, p, lead, grp)] = exs
    for S in statements:
        for it in S["top"] + S["against"] + (S.get("panels") or []):
            it["exemplars"] = found.get((it["fam"], it["proto"], lead_of(it), group_of(it)), [])


# =========================================================
# PRINT / FIGURE
# =========================================================
# PDF figures (--fig_format pdf) go through pdflatex (pgf backend), so every font is Type 1 Times as AAAI requires
# (needs pdflatex on the PATH). Without LaTeX they fall back to matplotlib's TrueType fonts (not for the paper).
TYPE1_RC = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
            "pdf.fonttype": 42, "ps.fonttype": 42, "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"}
TEX_CHARS = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "&": r"\&", "~": r"\textasciitilde{}",
             "\u00b7": r"$\cdot$", "\u21d2": r"$\Rightarrow$", "\u2192": r"$\rightarrow$", "\u2265": r"$\geq$",
             "\u2264": r"$\leq$", "\u00d7": r"$\times$", "\u00b1": r"$\pm$"}


def save_figure(fig, path, **kw):
    """Save a figure; a .pdf goes through pdflatex (Type 1 fonts) with the text outside $...$ escaped for LaTeX,
    and falls back to matplotlib's own PDF backend (TrueType) if pdflatex fails."""
    from matplotlib.text import Text
    path = Path(path)
    if path.suffix != ".pdf":
        fig.savefig(path, **kw)
        return
    texts = [(t, t.get_text()) for t in fig.findobj(Text) if t.get_text()]
    for t, s in texts:
        parts = s.split("$")
        parts[::2] = [re.sub(r"(?<= ) ", r"\\ ", "".join(TEX_CHARS.get(ch, ch) for ch in p))  # keep double spaces
                      for p in parts[::2]]
        t.set_text("$".join(parts))
    try:
        fig.savefig(path, backend="pgf", **kw)
        print(f"{path.name}: Type 1 fonts (pdflatex)")
        return
    except Exception as e:                                  # e.g. no pdflatex on this machine
        print(f"[warn] {path.name}: pdflatex failed ({type(e).__name__}: {str(e)[-300:]}); "
              f"saved with TrueType fonts (not for the camera-ready PDF)")
    for t, s in texts:
        t.set_text(s)
    fig.savefig(path, **kw)


def yn(v):
    return "-" if v is None else ("yes" if v else "no")


def print_statement(X, S):
    print(f"\n--- {S['statement']}  p={S['prob']:.2f} (threshold {S['threshold']:.2f})  logit {S['logit']:+.2f}  "
          f"[{'true label' if S['true'] else 'NOT in the labels'}]")
    print(f"  {'expert':7s} {'weight':>6s}   {'expert logit = pl + Head':26s} {'absent':>7s} {'evidence':>9s} {'-> logit':>9s}")
    for r in S["experts"]:
        if "pl" in r:
            mid = f"{r['expert_logit']:+6.2f} = {r['pl']:+6.2f} {r['head']:+6.2f}"
        else:
            mid = f"{r['expert_logit']:+6.2f}"
        print(f"  {FAM_NAME[r['expert']]:7s} {r['weight']:6.2f}   {mid:26s} {r['reference']:+7.2f} "
              f"{r['evidence']:+9.2f} {r['contribution']:+9.2f}")
    d = S["decomposition"]
    print(f"  logit {S['logit']:+.2f} = reference with all evidence absent {d['reference']:+.2f} + prototype evidence "
          f"{d['prototype_evidence']:+.2f} + fusion evidence {d['fusion_evidence']:+.2f}   "
          f"(integration error {d['integration_error']:.3f})")
    if S["groups"]:
        parts = []
        for f, g in S["groups"].items():
            items = [(k, v) for k, v in g.items() if abs(v) >= 0.01]
            items = sorted(items, key=lambda kv: -abs(kv[1]))[:4]
            parts.append(f"{FAM_NAME[f]} " + (", ".join(f"{k} {v:+.2f}" for k, v in items) or "~0"))
        print("  evidence by group: " + " | ".join(parts))
    if S["top"]:
        print(f"  supporting prototypes (contribution to the final logit):")
        print(f"   {'#':>2s} {'family':6s} {'proto':>6s}  {'prototype of':22s} {'contrib':>7s}  {'matching token (this ECG)':28s} "
              f"{'cos':>4s}  {'nearest training token':32s} {'cos':>4s} {'stmt?':>5s} {'drift':>5s}")
        for i, it in enumerate(S["top"], 1):
            ex = it["exemplars"][0] if it["exemplars"] else None
            exl = f"{ex['ecg_id']} {ex['label']}" if ex else "-"
            print(f"   {i:2d} {FAM_NAME[it['fam']]:6s} {it['proto']:6d}  {it['proto_label'][:22]:22s} {it['contrib']:+7.2f}  "
                  f"{it['token_label'][:28]:28s} {it['cos']:4.2f}  {exl[:32]:32s} {ex['cos'] if ex else float('nan'):4.2f} "
                  f"{yn(ex['has_statement']) if ex else '-':>5s} {it['drift']:5.2f}")
    if S["against"]:
        print("  opposing: " + ", ".join(f"{FAM_NAME[it['fam']]} {it['proto']} {it['proto_label']} {it['contrib']:+.2f} "
                                         f"({it['token_label']})" for it in S["against"]))
    if S["top"]:
        oth = ", ".join(f"{k} {v:.0%}" for k, v in S["other_statements"])
        print(f"  own-statement share of the supporting prototype evidence: {S['own_statement_share']:.0%}"
              + (f" | rest via the Head from: {oth}" if oth else ""))
        print("  prototype evidence by token: " + " | ".join(
            f"{FAM_NAME[f]} " + (", ".join(f"{l} {v:+.2f}" for l, v in toks) or "~0")
            for f, toks in S["prototype_tokens"].items()))
    if S["fusion"]:
        print("  fusion evidence by family: " + " | ".join(
            f"{FAM_NAME[f]} {v['total']:+.2f}" + (" (" + ", ".join(f"{l} {x:+.2f}" for l, x in v["tokens"][:2]) + ")"
                                                   if v["tokens"] else "")
            for f, v in S["fusion"].items()))


def token_segments(sig, leads, win):
    """baseline-free segments of the leads a panel shows (all 4 AXV leads for 12-lead tokens)"""
    s, e = max(0, int(win[0])), min(sig.shape[1], int(win[1]))
    show = leads if len(leads) == 1 else AXV_SHOW_LEADS
    return [(l, sig[l, s:e] - np.median(sig[l, s:e])) for l in show] if e > s else []


def draw_token(ax, sig, leads, win, color, label, y0=0.0, spacing=2.5):
    segs = token_segments(sig, leads, win)
    for i, (l, seg) in enumerate(segs):
        t = np.arange(len(seg)) / FS
        ax.plot(t, seg + y0 - i * spacing, color=color, lw=1.1, label=label if i == 0 else None)
        if len(segs) > 1:
            ax.text(0.0, y0 - i * spacing + 0.35 * spacing / 2.5, LEADS[l], ha="left", va="bottom",
                    fontsize=6, color=INK2)
    if not segs:
        return
    show = [l for l, _ in segs]
    ax.set_xlabel("time in window (s)", fontsize=6.5)
    if len(show) == 1:
        ax.set_ylabel("mV", fontsize=6.5)
    else:
        ax.set_yticks([])


def plot_statement(path, X, R, S, sigs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    plt.rcParams.update(TYPE1_RC)                    # Times; Type 1 fonts through pdflatex in save_figure (AAAI)
    q = sigs.get(R["ecg_id"])
    if q is None:
        return False
    per_fam = bool(S.get("panels"))
    items = S["panels"] if per_fam else S["top"]
    net = {r["expert"]: r["weight"] * r["evidence"] for r in S["experts"] if "evidence" in r}
    tot = sum(abs(v) for v in net.values()) + 1e-8

    shown = {}                                        # summed contribution of the panels shown per family
    for it in items:
        shown[it["fam"]] = shown.get(it["fam"], 0.0) + max(it["contrib"], 0.0)

    def fam_warning(f):                               # one short phrase per family, or None
        nf = net.get(f, 0.0)
        if nf < 0:
            return f"net {nf:+.2f} (against)"
        if nf < 0.5 * shown.get(f, 0.0):
            return f"net {nf:+.2f} of {shown[f]:+.2f} shown"
        if nf < X.args.min_family_share * tot:
            return f"{nf / tot:.0%} of the evidence"
        return None

    def cos_warning(it, k):
        if it["cos"] < 0:
            return f"#{k} cos {it['cos']:.2f}"
        if it["cos"] < X.args.min_cos:
            return f"#{k} cos {it['cos']:.2f}"
        return None

    if per_fam:                                       # one column per family (QRS, ST, PR/AV, AXV), rank downwards
        cols = [f for f in AC.FAMS if f in net]                      # every family keeps its column
        ncol, nrow, pos, seen = len(cols), X.args.per_family, [], {}
        for it in items:
            pos.append((seen.get(it["fam"], 0), cols.index(it["fam"])))
            seen[it["fam"]] = seen.get(it["fam"], 0) + 1
    else:
        ncol = 3
        nrow = max(1, int(np.ceil(len(items) / ncol)))
        pos = [(k // ncol, k % ncol) for k in range(len(items))]
    crit = getattr(X.args, "criteria", False)
    fig = plt.figure(figsize=(max(14, 4.0 * ncol), 6.6 + (3.0 if crit else 2.6) * nrow))
    fs_panel = 6.4 if crit else 6.8                   # panel titles: two more lines with --criteria
    outer = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.0 * nrow], hspace=0.30 if crit else 0.22)
    gs = outer[1].subgridspec(nrow, ncol, hspace=1.05 if crit else 0.75, wspace=0.18)       # panel rows
    ax = fig.add_subplot(outer[0])
    p2p = [np.percentile(q[i], 99.5) - np.percentile(q[i], 0.5) for i in range(12)]
    T, off = q.shape[1], float(np.clip(1.1 * max(p2p), 3.0, 8.0))        # tall (e.g. LVH) leads must not overlap
    t = np.arange(T) / FS
    for i in range(12):
        ax.plot(t, q[i] - np.median(q[i]) - i * off, color=INK, lw=0.6)
        ax.text(-0.12, -i * off, LEADS[i], ha="right", va="center", fontsize=8, color=INK2)
    spans, fams_seen = {}, []
    for rank, it in enumerate(items, 1):
        spans.setdefault((it["fam"], tuple(it["q_leads"]), tuple(it["q_win"])), []).append(rank)
        if it["fam"] not in fams_seen:
            fams_seen.append(it["fam"])
    for (f, leads, (s, e)), ranks in spans.items():
        for l in leads:
            ax.add_patch(Rectangle((s / FS, -l * off - off / 2), (e - s) / FS, off,
                                   facecolor=FAM_COLOR[f], alpha=0.25, lw=0))
        ax.text(s / FS + 0.02, -min(leads) * off + off * 0.28, ",".join(f"#{r}" for r in ranks),
                fontsize=7.5, color=INK, va="bottom")
    ax.set_xlim(-0.05, T / FS + 0.05)
    ax.set_ylim(-11 * off - off * 0.8, off * 0.9)
    ax.set_yticks([])
    ax.set_xlabel("time (s)", fontsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    if fams_seen:
        ax.legend(handles=[Patch(facecolor=FAM_COLOR[f], alpha=0.4, label=FAM_NAME[f]) for f in fams_seen],
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=len(fams_seen), frameon=False, fontsize=8)
    a = X.args
    hidden = S.get("hidden_share") or {}
    # short title: what, how sure, and the exact logit decomposition; how to read shading / red / exemplars
    # belongs in the figure caption (it is the same for every figure)
    terms = " | ".join(f"{FAM_NAME[r['expert']]} {r['weight'] * r['evidence']:+.2f}"
                       for r in S["experts"] if "evidence" in r)
    lines = [f"ECG {R['ecg_id']}  ·  {S['statement']} p={S['prob']:.2f} "
             f"({'true label' if S['true'] else 'not in the labels'})",     # model and seed: in the file path
             f"logit {S['logit']:+.2f} = {S['decomposition']['reference']:+.2f} (no evidence) + {terms}"]
    ax.set_title("\n".join(lines), loc="left", fontsize=9.5, color=INK)
    head_ax, line_parts = {}, {}                      # one red line per column (per panel without --per_family)
    for k, it in enumerate(items):
        axk = fig.add_subplot(gs[pos[k][0], pos[k][1]])
        ex = it["exemplars"][0] if it["exemplars"] else None
        xs = sigs.get(ex["ecg_id"]) if ex is not None else None
        q_seg = token_segments(q, it["q_leads"], it["q_win"])
        x_seg = token_segments(xs, ex["leads"], ex["win"]) if xs is not None else []
        segs = [v for _, v in q_seg + x_seg if len(v)]
        spacing = max(0.6, 1.15 * max((v.max() - v.min()) for v in segs)) if segs else 2.5   # AXV: 4 leads, scaled to the beat
        long_token = (it["q_win"][1] - it["q_win"][0]) > 2 * FS          # e.g. PR/AV: whole 10 s lead
        if long_token and q_seg and x_seg:                                 # unaligned rhythms -> stack, not overlay
            y_ex = min(v.min() for _, v in q_seg) - max(v.max() for _, v in x_seg) - 0.2
        else:
            y_ex = 0.0
        draw_token(axk, q, it["q_leads"], it["q_win"], INK, "this ECG", spacing=spacing)
        if x_seg:
            draw_token(axk, xs, ex["leads"], ex["win"], FAM_COLOR[it["fam"]], "nearest training token",
                       y0=y_ex, spacing=spacing)
        if long_token and x_seg:
            axk.set_ylabel("mV (stacked)", fontsize=6.5)
        ex_txt = f"\ntrain ECG {ex['ecg_id']}: {ex['label']} (cos {ex['cos']:.2f})" if ex is not None else ""
        if ex is not None and ex.get("crit"):
            ex_txt += f"\n    {ex['crit']}"
        q_crit = f"\n    {it['q_crit']}" if it.get("q_crit") else ""
        if "seg_total" in it:                         # segment-first panel
            axk.set_title(f"#{k + 1} {FAM_NAME[it['fam']]} segment {it['token_label']}  {it['seg_total']:+.2f} "
                          f"({it['seg_share']:.0%} of the family's support)\n"
                          f"best prototype {it['proto']} ({it['proto_label']}) {it['proto_part']:+.2f}, "
                          f"cos {it['cos']:.2f}{q_crit}{ex_txt}", loc="left", fontsize=fs_panel, color=INK)
        else:
            c_txt = f"{it['contrib']:+.2f}"
            if "contrib_all" in it and abs(it["contrib_all"] - it["contrib"]) > 0.005 and not crit:
                c_txt += f" (all tokens {it['contrib_all']:+.2f})"     # --criteria (paper figures): too long
            axk.set_title(f"#{k + 1} {FAM_NAME[it['fam']]} prototype {it['proto']} ({it['proto_label']})  "
                          f"{c_txt}\nthis ECG: {it['token_label']} (cos {it['cos']:.2f}){q_crit}{ex_txt}",
                          loc="left", fontsize=fs_panel, color=INK)
        axk.tick_params(labelsize=6.5)
        for sp in ("top", "right"):
            axk.spines[sp].set_visible(False)
        if k == 0:
            axk.legend(fontsize=6.5, frameon=False, loc="upper right")
        key = it["fam"] if per_fam else k
        if pos[k][0] == 0 or not per_fam:
            head_ax[key] = axk
        fw, cw = fam_warning(it["fam"]), cos_warning(it, k + 1)
        parts = line_parts.setdefault(key, [])
        if fw and (f"{FAM_NAME[it['fam']]} {fw}" not in parts):
            parts.insert(0, f"{FAM_NAME[it['fam']]} {fw}")
        if cw:
            parts.append(cw)
        if fw or cw:                                  # red frame: marks the panel without covering the signal
            for sp in ("left", "bottom"):
                axk.spines[sp].set_color(WARN)
                axk.spines[sp].set_linewidth(1.4)
    for key, parts in line_parts.items():
        if parts:                                     # just above the panel title, outside the plot area
            head_ax[key].annotate("! " + "; ".join(parts), xy=(0, 1), xycoords="axes fraction",
                                  xytext=(0, 52 if crit else 34), textcoords="offset points", ha="left", va="bottom",
                                  fontsize=6.8, color=WARN, annotation_clip=False)
    if per_fam:
        for f in cols:
            if f not in seen:                                         # no prototype of this family supports
                axe = fig.add_subplot(gs[0, cols.index(f)])
                axe.axis("off")
                why = (f"all supporting prototypes are in\nthe hidden groups ({a.hide_groups})"
                       if hidden.get(f, 0.0) > 0.999 else f"no prototype of this family\nsupports {S['statement']}")
                axe.text(0.0, 0.95, f"{FAM_NAME[f]}: net evidence {net[f]:+.2f}\n{why}",
                         fontsize=8, color=INK2, va="top", transform=axe.transAxes)
    save_figure(fig, path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


# =========================================================
# PIPELINE OVERVIEW  (--overview): one ECG through every stage, one row per family
# =========================================================
def ov_window(f, row):
    """embedder input of one token row: (start, L, lead or None, q of the mask channels, (lo, hi) where they hold q)"""
    s = OV_SPEC[f]

    def num(c):
        return float(row[c]) if (c in row.index and pd.notna(row[c])) else None
    L = s["L"]
    if s["start"] is None:
        st = 0
    elif num(s["start"]) is not None:
        st = int(num(s["start"]))
    else:
        st = int(num(s["center"])) - L // 2
    lead = int(num("lead")) if num("lead") is not None else None
    q = np.array([num(c) if num(c) is not None else np.nan for c, _ in s["masks"]], dtype=float)   # nan: no q
    if s.get("abstain") is not None:               # QRS, AXV: 0.5 = no vote on this predicate (shown as n/a)
        q[q == s["abstain"]] = np.nan
    span = (0, L)
    if s["span"] and all(num(c) is not None for c in s["span"]):
        lo, hi = int(num(s["span"][0])), int(num(s["span"][1]))
        if not s["span_local"]:
            lo, hi = lo - st, hi - st
        span = (max(0, lo), min(L, hi))
    return st, L, lead, q, span


def ov_segment(sig, f, st, L, lead):
    """[(lead, baseline-free segment in mV)] of the embedder input (AXV: leads I and aVF)"""
    s, e = max(0, st), min(sig.shape[1], st + L)
    leads = OV_AXV_LEADS if (f == "axv" or lead is None) else [lead]
    return [(l, sig[l, s:e] - np.median(sig[l, s:e])) for l in leads] if e > s else []


def ov_embedding(X, f, q_vec, p_vec, group, n=2500, seed=0):
    """2D view of the family's train store (half of the sample from the prototype's predicate group, half from the
    rest): x = direction from the rest to the group (difference of the means), y = main direction of what remains;
    with this ECG's segment and the prototype projected the same way"""
    if f not in X.stores:
        X.stores[f] = Store(f, X.args.mode)
    st = X.stores[f]
    rng = np.random.default_rng(seed)
    g_all = st.meta["group"].astype(str).values
    ins, out = np.flatnonzero(st.valid & (g_all == group)), np.flatnonzero(st.valid & (g_all != group))
    pick = [rng.choice(a, size=min(n // 2, len(a)), replace=False) for a in (ins, out) if len(a)]
    idx = np.sort(np.concatenate(pick))
    E = l2n(np.asarray(st.emb[idx], dtype=np.float32))
    G = g_all[idx]
    mu = E.mean(0)
    pv = l2n(np.atleast_2d(np.asarray(p_vec, dtype=np.float32)))[0]
    d1 = (E[G == group].mean(0) - E[G != group].mean(0)) if (G == group).any() and (G != group).any() else pv - mu
    d1 = d1 / (np.linalg.norm(d1) + 1e-8)
    Rm = (E - mu) - np.outer((E - mu) @ d1, d1)
    _, _, Vt = np.linalg.svd(Rm, full_matrices=False)
    B = np.stack([d1, Vt[0]], axis=1)
    proj = lambda v: (l2n(np.atleast_2d(np.asarray(v, dtype=np.float32))) - mu) @ B
    return proj(E), G, proj(q_vec)[0], proj(p_vec)[0]


def overview_items(X, RR, S, j, rows, exemplars=True):
    """per family: the named predicate group (not in --hide_groups) with the largest evidence for statement S, and
    the (segment, prototype) pair of that group with the largest contribution: a segment of this ECG whose weak
    label is that group (else any named segment, else any segment) and a prototype of that group; None if no named
    group supports S. So that the segments do not overlap in stage 1, the families are chosen in the order AXV,
    QRS, PR/AV, ST, each preferring a lead not used yet and (QRS, ST) a window outside the AXV beat; PR/AV spans the
    whole strip, so it always crosses the AXV beat. ov_free: the chosen segment overlaps no family chosen before.
    The nearest training segment of each prototype is added as in the explanation figures (not with
    exemplars=False, as in rank_candidates)."""
    hide = [g.strip() for g in X.args.hide_groups.split(",") if g.strip()]
    c, out = S["idx"], {}
    used_leads, axv_win = set(), None
    first = [f for f in ("axv", "qrs", "prav", "st") if f in RR["fam_out"]]
    for f in first + [f for f in RR["fam_out"] if f not in first]:
        fo = RR["fam_out"][f]
        g = {k: v for k, v in S["groups"].get(f, {}).items() if k not in hide and v > 0}
        out[f] = None
        if not g:
            continue
        gbest = max(g, key=g.get)
        a = np.asarray(RR["W"][c, fo["k"]] * fo["attr"][j], dtype=float)   # (T, P), final-logit units
        T_ = a.shape[0]
        tg = np.full(T_, "", dtype=object)
        if rows[f] is not None and "group" in rows[f].columns:
            v_ = rows[f]["group"].astype(str).values[:T_]
            tg[:len(v_)] = v_
        tg = tg.astype(str)
        pg = np.asarray(X.pinfo[f].group).astype(str) == gbest
        win = [None] * T_                                                   # (start, L, lead) of each segment
        free = np.ones(T_, bool)                                            # no overlap with the families before
        if rows[f] is not None and f in OV_SPEC:
            for t_ in range(min(T_, len(rows[f]))):
                try:
                    st_, L_, lead_, _, _ = ov_window(f, rows[f].iloc[t_])
                except (TypeError, ValueError, KeyError):
                    continue
                win[t_] = (st_, L_, lead_)
                if lead_ is not None and lead_ in used_leads:
                    free[t_] = False
                if f in ("qrs", "st") and axv_win is not None and st_ < axv_win[1] and axv_win[0] < st_ + L_:
                    free[t_] = False
        named, every = ~np.isin(tg, hide), np.ones(T_, bool)
        tp = None
        for tm in ((tg == gbest) & free, tg == gbest, named & free, named, free, every):
            sub = np.where(tm[:, None] & pg[None, :], a, -np.inf)
            if np.isfinite(sub).any() and sub.max() > 0:
                tp = np.unravel_index(int(np.argmax(sub)), sub.shape)
                break
        if tp is None:
            continue
        t, p = int(tp[0]), int(tp[1])
        if win[t] is not None:
            if f == "axv":
                axv_win = (win[t][0], win[t][0] + win[t][1])
            elif win[t][2] is not None:
                used_leads.add(win[t][2])
        it = proto_item(X, f, p, float(a[:, p].sum()), fo, j, rows[f], token=t)
        it["group_evidence"] = float(g[gbest])
        it["ov_free"] = bool(free[t])
        out[f] = it
    if exemplars:
        add_exemplars(X, [dict(top=[it for it in out.values() if it is not None], against=[], panels=[])])
    return out


def plot_overview(path, X, R, S, rows, rec, items):
    """Figure for the paper: the ECG, and per family its segment, weak labels q, embedder input (segment + mask
    channel), place in the frozen embedding space, best named prototype (its nearest training segment) and the
    family's evidence for statement S; at the bottom the exact decomposition of the statement's logit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
    sig = X.sigs.get(R["ecg_id"])
    if sig is None:
        print("--overview: no raw signal for this ECG -> no figure")
        return False
    fams = [f for f in AC.FAMS if f in OV_SPEC]
    panel = {f: items.get(f) for f in fams}
    net = {r["expert"]: r["weight"] * r["evidence"] for r in S["experts"] if "evidence" in r}
    MUTED, FAINT, GRAY, BOX = INK2, "#d9d8d3", "#9c9b95", "#fbfaf8"
    rc = {**TYPE1_RC, "font.size": 7}
    with plt.rc_context(rc):
        W, H = 7.0, 4.15
        fig = plt.figure(figsize=(W, H))
        Rr = fig.canvas.get_renderer()

        def axes_in(x, y, w, h):
            a = fig.add_axes([x / W, y / H, w / W, h / H])
            a.set_axis_off()
            return a

        def text_in(x, y, s, **kw):
            return fig.text(x / W, y / H, s, **kw)

        def box(x, y, w, h, fc="white", ec=FAINT, lw=0.6, r=0.04):
            fig.add_artist(FancyBboxPatch((x / W, y / H), w / W, h / H, transform=fig.transFigure, fc=fc, ec=ec,
                                          lw=lw, boxstyle=f"round,pad=0,rounding_size={r / W}", zorder=0))

        def arrow(x0, y0, x1, y1, c=GRAY):
            fig.add_artist(FancyArrowPatch((x0 / W, y0 / H), (x1 / W, y1 / H), transform=fig.transFigure, color=c,
                                           lw=0.7, arrowstyle="-|>,head_length=3,head_width=1.6", shrinkA=0, shrinkB=0))

        def paper_panel(x, y, w, h, segs, slot, color, lead_names=False):
            """segments on ECG paper at true scale (0.2 s x 0.5 mV squares, first `slot` samples of each): the panel
            shrinks to keep the squares square and is centered in (x, y, w, h); returns (left, width, gap, x range s)"""
            gap = int(0.15 * slot) if len(segs) > 1 else 0
            vs = [v[:slot] for _, v in segs]
            x1 = (len(segs) * slot + (len(segs) - 1) * gap) / FS
            lo = min(min(float(v.min()) for v in vs), -0.5) - 0.15
            hi = max(max(float(v.max()) for v in vs), 0.5) + 0.15
            k = min(w / x1, h / (0.4 * (hi - lo)))                   # inch per second; on ECG paper 1 mV = 0.4 s
            wa, ha = x1 * k, 0.4 * (hi - lo) * k
            xa = x + (w - wa) / 2
            a = axes_in(xa, y + (h - ha) / 2, wa, ha)
            _paper_grid(a, 0, x1, lo, hi, minor=k * 0.04 >= 0.025)    # minor squares only where they stay visible
            for i, ((l, _), v) in enumerate(zip(segs, vs)):
                a.plot((np.arange(len(v)) + i * (slot + gap)) / FS, v, color=color, lw=0.7, zorder=3)
                if lead_names:
                    a.text((i * (slot + gap) + 2) / FS, hi, LEADS[l], fontsize=5.5, color=MUTED, va="top", zorder=4)
            return xa, wa, gap, x1

        COLS = {1: (0.30, 1.30), 2: (1.88, 0.95), 3: (2.98, 0.95), 4: (4.08, 0.85), 5: (5.08, 0.95), 6: (6.18, 0.62)}
        HEAD = {1: ("ECG and the", "segments of each family"), 2: ("weak labels q", "labeling functions\n+ label model"),
                3: ("segment + masks", "input of the embedder"),
                4: ("frozen embedder", "$E_F$, trained with the\nweak labels"),
                5: ("nearest prototype", "shown by its nearest\ntraining segment"),
                6: ("evidence", f"for {S['statement']}, read out\nfrom the similarities")}
        yh = H - 0.06
        for k, (x, w) in COLS.items():
            xh = x if k != 1 else 0.05
            text_in(xh, yh, str(k), fontsize=8, fontweight="bold", va="top")
            text_in(xh + 0.13, yh, HEAD[k][0], fontsize=7, va="top")
            text_in(xh + 0.13, yh - 0.13, HEAD[k][1], fontsize=5.6, va="top", color=MUTED, linespacing=0.95)
        row_h, row_top = 0.80, H - 0.52
        ry = {f: row_top - (i + 1) * row_h for i, f in enumerate(fams)}
        xr0, xr1 = COLS[2][0] - 0.08, COLS[6][0] + COLS[6][1] + 0.08
        T = sig.shape[1]
        tt = np.arange(T) / FS
        ev_max = max([abs(v) for v in net.values()] + [1e-6])
        # 1: all 12 leads of the ECG; the segment of each family is shaded on its lead below (AXV: a box over all 12)
        y1_bot, y1_top = ry[fams[-1]] + 0.10, row_top - 0.02
        a1 = axes_in(COLS[1][0], y1_bot, COLS[1][1], y1_top - y1_bot)
        sig0 = sig - np.median(sig, axis=1, keepdims=True)
        p2p = [np.percentile(sig0[i], 99.5) - np.percentile(sig0[i], 0.5) for i in range(12)]
        off = float(np.clip(1.1 * max(p2p), 2.0, 6.0))                   # tall leads must not overlap
        for i in range(12):
            a1.plot(tt, sig0[i] - i * off, color=INK, lw=0.4, zorder=3)
            a1.text(-0.12, -i * off, LEADS[i], fontsize=5.6, ha="right", va="center", color=MUTED)
        a1.set_xlim(0, T / FS)
        a1.set_ylim(-11.5 * off, 0.5 * off)
        seg1 = {}                                                        # family -> (start, L, lead) for the shading
        for f in fams:
            c, y0, it = FAM_COLOR[f], ry[f], panel[f]
            fr = rows.get(f)
            box(xr0, y0 + 0.03, xr1 - xr0, row_h - 0.08, fc=BOX)
            text_in(xr0 + 0.07, y0 + row_h - 0.11, FAM_NAME[f], fontsize=7.5, color=c, fontweight="bold", va="center")
            ym = y0 + row_h / 2
            if it is None or fr is None:
                text_in(COLS[2][0] + 0.3, ym, (f"no named prototype of this family supports {S['statement']} "
                                               f"(net evidence {net.get(f, 0.0):+.2f})"), fontsize=6.5, color=MUTED,
                        va="center")
                continue
            row = fr.iloc[it["token"]]
            st, L, lead, q, span = ov_window(f, row)
            seg1[f] = (st, L, lead)
            arrow(COLS[1][0] + COLS[1][1] + 0.03, ym, xr0 - 0.02, ym, c=c)
            # 2: weak labels q of the segment (the mask channels), the three largest
            labs = OV_SPEC[f]["masks"]
            cols_ = [m for m, _ in labs]
            own = OV_GROUP_MASK.get(str(row.get("group", "")))
            qs = np.where(np.isnan(q), -1.0, q)                           # nan (no q) sorts last
            j0 = cols_.index(own) if own in cols_ else int(np.argmax(qs))  # the mask channel of the token's predicate
            order = [j0] + [j for j in np.argsort(-qs) if j != j0][:2]
            a2 = axes_in(COLS[2][0] + 0.50, y0 + 0.17, COLS[2][1] - 0.55, row_h - 0.36)
            for i, j in enumerate(order):
                v_ = 0.0 if np.isnan(q[j]) else q[j]
                a2.barh(i, v_, color=c if j == j0 else GRAY, height=0.6)
                a2.text(-0.04, i, labs[j][1], fontsize=5.8, ha="right", va="center", color=c if j == j0 else INK)
                txt = "n/a" if np.isnan(q[j]) else (f"{q[j]:.2f}"[1:] if q[j] < 1 else f"{q[j]:.2f}")
                a2.text(v_ + 0.05, i, txt, fontsize=5.5, ha="left", va="center", color=MUTED)
            a2.set_xlim(0, 1.45)
            a2.set_ylim(len(order) - 0.4, -0.6)
            where = OV_SPEC[f]["unit"] + ("" if f == "axv" or lead is None else f", lead {LEADS[lead]}")
            text_in(COLS[2][0], y0 + 0.07, where, fontsize=5.6, color=MUTED)
            # 3: the embedder input on ECG paper: segment + the mask channel of the token's predicate, where it holds q
            segs = ov_segment(sig, f, st, L, lead)
            slot = min(L, int(OV_PRAV_SHOW_S * FS)) if f == "prav" else L
            xa = COLS[3][0]
            if segs:
                xa, wa, gap, x1 = paper_panel(COLS[3][0], y0 + 0.25, COLS[3][1], row_h - 0.37, segs, slot, INK,
                                              lead_names=len(segs) > 1)
                am = axes_in(xa, y0 + 0.15, wa, 0.08)
                am.set_xlim(0, x1)
                am.set_ylim(0, 1)
                am.add_patch(Rectangle((0, 0), x1, 1, fc=FAINT, lw=0))
                al = 0.9 * float(np.clip(np.nan_to_num(q[j0], nan=OV_SPEC[f]["nan"]), 0, 1))  # q = 0: no block
                lo_, hi_ = span[0], min(span[1], slot)
                for i in range(len(segs)):
                    if hi_ > lo_:
                        am.add_patch(Rectangle(((lo_ + i * (slot + gap)) / FS, 0), (hi_ - lo_) / FS, 1, fc=c,
                                               alpha=al, lw=0))
            note = ""
            if f == "prav":
                note = f", {OV_PRAV_SHOW_S:g} of {L // FS} s shown"
            elif len(segs) > 1:
                note = f", {len(segs)} of 12 leads shown"
            zero = " = 0" if q[j0] < 0.005 else ""                          # e.g. narrow QRS: the wide QRS mask is 0
            text_in(xa, y0 + 0.135, f"mask: {labs[j0][1]}{zero}{note}", fontsize=5.2, color=MUTED, va="top")
            # 4: frozen embedder and the embedding space (train sample, this segment, the prototype)
            ridx = X.data[f]["groups"][rec][it["token"]]
            zq = X.data[f]["emb"][ridx].float().numpy() if torch.is_tensor(X.data[f]["emb"]) else X.data[f]["emb"][ridx]
            ex = it["exemplars"][0] if it["exemplars"] else None
            pv = (np.asarray(X.stores[f].emb[ex["store_row"]], dtype=np.float32) if ex is not None
                  else X.pinfo[f].trained[it["proto"]])        # the prototype as in 5: its nearest training segment
            P2, G2, q2, p2 = ov_embedding(X, f, zq, pv, str(it["group"]))
            box(COLS[4][0], y0 + 0.40, 0.32, 0.24, fc="white", ec=c, lw=0.8, r=0.03)
            text_in(COLS[4][0] + 0.16, y0 + 0.52, f"$E_{{\\mathrm{{{FAM_NAME[f].replace('/', '')}}}}}$", fontsize=6.5,
                    ha="center", va="center")
            a4 = axes_in(COLS[4][0] + 0.47, y0 + 0.11, COLS[4][1] - 0.48, row_h - 0.24)
            same = G2 == str(it["group"])
            a4.scatter(P2[~same, 0], P2[~same, 1], s=1.2, color="#c9c8c2", lw=0, rasterized=True)
            a4.scatter(P2[same, 0], P2[same, 1], s=1.6, color=c, lw=0, alpha=0.7, rasterized=True)
            a4.scatter([p2[0]], [p2[1]], s=7, marker="D", color="white", edgecolor=INK, lw=0.5, zorder=5)
            a4.scatter([q2[0]], [q2[1]], s=26, marker="*", color=INK, lw=0, zorder=6)
            lo2, hi2 = np.percentile(P2, 1, axis=0), np.percentile(P2, 99, axis=0)
            pad = 0.18 * (hi2 - lo2)                                  # room for the markers at the border
            a4.set_xlim(min(lo2[0], q2[0], p2[0]) - pad[0], max(hi2[0], q2[0], p2[0]) + pad[0])
            a4.set_ylim(min(lo2[1], q2[1], p2[1]) - pad[1], max(hi2[1], q2[1], p2[1]) + pad[1])
            a4.add_patch(Rectangle((0, 0), 1, 1, transform=a4.transAxes, fc="none", ec=FAINT, lw=0.5))
            text_in(COLS[4][0], y0 + 0.31, f"$\\star$ this ECG\n$\\diamond$ prototype\ncos {it['cos']:.2f}",
                    fontsize=5.2, color=MUTED, va="top", linespacing=0.95)
            # 5: the prototype, shown by its nearest training segment (on ECG paper, as in 3)
            xs = X.sigs.get(ex["ecg_id"]) if ex is not None else None
            segs5 = []
            if xs is not None:
                trow = X.stores[f].meta.iloc[ex["store_row"]]
                st5, L5, lead5, _, _ = ov_window(f, trow)
                segs5 = ov_segment(xs, f, st5, L5, lead5)
            x5 = COLS[5][0]
            if segs5:
                x5, _, _, _ = paper_panel(COLS[5][0], y0 + 0.25, COLS[5][1], row_h - 0.37, segs5, slot, c,
                                          lead_names=len(segs5) > 1)
                lab5 = (f"{OV_GROUP.get(str(it['group']), it['group'])} group"
                        f"\ntrain ECG {ex['ecg_id']}, cos {ex['cos']:.2f}")
            else:
                lab5 = f"{OV_GROUP.get(str(it['group']), it['group'])} group (no training segment found)"
            text_in(x5, y0 + 0.17, lab5, fontsize=5.2, color=MUTED, va="top", linespacing=0.95)
            for k in (2, 3, 4, 5):
                arrow(COLS[k][0] + COLS[k][1] - 0.01, ym + 0.06, COLS[k + 1][0] - 0.04, ym + 0.06)
            # 6: the family's evidence for the statement (final-logit units)
            a6 = axes_in(COLS[6][0], y0 + 0.37, COLS[6][1], 0.18)
            v = net.get(f, 0.0)
            a6.barh(0, v, color=c, height=0.8)
            a6.set_xlim(min(0, -ev_max) if v < 0 else 0, 1.05 * ev_max)
            a6.set_ylim(-0.6, 0.6)
            text_in(COLS[6][0], y0 + 0.27, f"{v:+.2f}", fontsize=6.5, va="center")
            # the shown group and its share of the evidence, on two lines so that long names stay in the box
            text_in(COLS[6][0], y0 + 0.20, f"{OV_GROUP.get(str(it['group']), it['group'])}\n{it['group_evidence']:+.2f}",
                    fontsize=5.2, va="top", color=MUTED, linespacing=0.95)
        for f, (st, L, lead) in seg1.items():                            # 1: the segments on the 12 leads
            if f == "axv" or lead is None:
                a1.add_patch(Rectangle((st / FS, -11.5 * off), L / FS, 12 * off, fc=FAM_COLOR[f], alpha=0.12, lw=0,
                                       zorder=1))
                a1.add_patch(Rectangle((st / FS, -11.5 * off), L / FS, 12 * off, fc="none", ec=FAM_COLOR[f], lw=1.0,
                                       zorder=4))
                a1.text((st + L / 2) / FS, 0.5 * off, "one beat, 12 leads", fontsize=5.3, ha="center", va="bottom",
                        color="#9a6900")
            else:
                a1.add_patch(Rectangle((st / FS, -(lead + 0.5) * off), L / FS, off, fc=FAM_COLOR[f],
                                       alpha=0.25 if L < T else 0.18, lw=0, zorder=2))
        true = ", ".join(R["true"]) or "-"
        text_in(COLS[1][0], ry[fams[-1]] + 0.02, f"test ECG {R['ecg_id']} ({true})", fontsize=5.8, color=MUTED, va="top")
        # bottom: logit = reference + evidence of each family (exact), probability
        yb = 0.06
        box(xr0, yb, xr1 - xr0, 0.40, fc="white", ec=INK, lw=0.6)
        parts = [(f"logit({S['statement']}) = {S['decomposition']['reference']:+.2f} (reference)", INK)]
        parts += [(f" {'+' if net.get(f, 0.0) >= 0 else '-'} {abs(net.get(f, 0.0)):.2f} {FAM_NAME[f]}", FAM_COLOR[f])
                  for f in fams]
        rest = S["logit"] - S["decomposition"]["reference"] - sum(net.get(f, 0.0) for f in fams)
        if abs(rest) >= 0.005:                                      # fusion evidence or integration error, if any
            parts.append((f" {'+' if rest >= 0 else '-'} {abs(rest):.2f} other", MUTED))
        parts.append((f" = {S['logit']:+.2f}   ⇒   p = {S['prob']:.2f}", INK))
        x = xr0 + 0.10
        for s_, col in parts:
            t_ = text_in(x, yb + 0.27, s_, fontsize=7, va="center", color=col)
            x += t_.get_window_extent(Rr).width / fig.dpi
        text_in(xr0 + 0.10, yb + 0.11, "the family experts are averaged, so the logit splits exactly into a "
                "reference and the evidence of the families", fontsize=5.8, color=MUTED, va="center")
        save_figure(fig, path, dpi=300)
        plt.close(fig)
    return True


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def explain(X, rec, must=()):
    targets = None
    if X.args.statements:
        targets = [X.classes.index(s.strip()) for s in X.args.statements.split(",")]
    t0 = time.time()
    RR = run_record(X, rec, targets, must)
    rows = {f: token_rows(X.data, f, rec) for f in X.model.fams}
    statements = [statement_result(X, RR, j, c, rows) for j, c in enumerate(RR["targets"])]
    add_exemplars(X, statements)
    prob, yv = RR["prob"], RR["yv"]
    R = dict(ecg_id=int(rec), split=X.args.split, variant=X.args.variant, mode=X.args.mode, seed=X.args.seed,
             task=X.args.task, thresholds=X.thr_note,
             families_present={FAM_NAME[f]: (0 if rows[f] is None else len(rows[f])) for f in X.model.fams},
             true=[X.classes[i] for i in np.flatnonzero(yv > 0)],
             predicted=[(X.classes[i], float(prob[i])) for i in np.argsort(-prob) if prob[i] >= X.thr[i]],
             forward_check_max_abs_diff=RR["max_diff"], absent_vs_dropped_max_abs_diff=RR["absent_diff"],
             statements=statements)
    print(f"\n{'=' * 110}\nECG {rec} ({X.args.split}) | tokens: "
          + ", ".join(f"{k} {v}" for k, v in R["families_present"].items())
          + f" | checks: forward {RR['max_diff']:.1e}, absent == dropped {RR['absent_diff']:.1e} | {time.time() - t0:.0f}s")
    if RR["absent_diff"] > 1e-3:
        print("NOTE: the 'absent' reference (similarity 0) differs from the family-dropped output -> read 'absent' "
              "as 'similarity 0 to every prototype', not as 'family dropped'")
    print("true:      " + (", ".join(R["true"]) or "-"))
    print("predicted: " + (", ".join(f"{n} {p:.2f}" for n, p in R["predicted"]) or "- (nothing above its threshold)"))
    for S in statements:
        print_statement(X, S)
    odir = X.odir / "explanations"
    odir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for S in statements:
        for f, (ap, at) in S.pop("_arrays").items():
            arrays[f"{S['statement']}__{f}__per_prototype"] = ap
            arrays[f"{S['statement']}__{f}__per_token"] = at
    if X.args.save_attr and arrays:
        np.savez_compressed(odir / f"ecg{rec}_attr.npz", **arrays)
    (odir / f"ecg{rec}.json").write_text(json.dumps(to_jsonable(R), indent=1))
    saved = []
    if not X.args.no_plot:
        for S in statements:
            fig_path = odir / f"ecg{rec}_{safe(S['statement'])}.{X.args.fig_format}"
            if S["top"] and plot_statement(fig_path, X, R, S, X.sigs):
                saved.append(fig_path.name)
            if X.args.overview:
                ov_path = odir / f"ecg{rec}_{safe(S['statement'])}_overview.{X.args.fig_format}"
                items = overview_items(X, RR, S, RR["targets"].index(S["idx"]), rows)
                if plot_overview(ov_path, X, R, S, rows, rec, items):
                    saved.append(ov_path.name)
    print(f"\nsaved -> {odir}/ecg{rec}.json" + (f" + {', '.join(saved)}" if saved else ""))


# =========================================================
# DELETION TEST + COVERAGE  (over many test records)
# =========================================================
def run_deletion(X):
    args, model = X.args, X.model
    assert model.use_proto, "this variant has no prototype experts -> nothing to delete"
    rng = np.random.default_rng(args.sample_seed)
    recs = list(X.recs)
    sample = recs if args.n_del >= len(recs) else sorted(rng.choice(recs, size=args.n_del, replace=False).tolist())
    ks = [int(k) for k in args.ks.split(",")]
    del_rows, cov_rows = [], []
    t0 = time.time()
    for i, rec in enumerate(sample):
        inputs, y = one_record(X, rec)
        with torch.no_grad():
            logits, experts, w, _ = model(inputs)
        L = logits[0].float().cpu().numpy()
        prob = sigmoid(L)
        yv = y[0].cpu().numpy()
        pos = np.flatnonzero(prob >= X.thr)
        if len(pos) == 0:
            continue
        targets = [int(t) for t in pos[np.argsort(-prob[pos])][:args.max_statements]]
        K = len(model.expert_names)
        W = w[0].float().cpu().numpy() if w is not None else np.full((len(X.classes), K), 1.0 / K)
        nt = len(targets)
        proto_abs, fus_abs, own, tot, ig_err, ev_abs = (np.zeros(nt) for _ in range(6))
        head_share = [[] for _ in range(nt)]
        for k, f in enumerate(model.expert_names):
            if f == "fus":
                with torch.no_grad():
                    ef1 = experts[0, :, k].float().cpu().numpy()
                    ef0 = fusion_forward(model, {g: torch.zeros_like(inputs[g][0]) for g in model.fams},
                                         {g: inputs[g][1] for g in model.fams})[0].float().cpu().numpy()
                for jj, c in enumerate(targets):
                    fus_abs[jj] += abs(W[c, k] * (ef1[c] - ef0[c]))
                continue
            pm, head = model.protos[f], model.heads[f]
            z, m, p = expert_inputs(inputs, f, X.task)
            if not bool(m.any()):
                continue                                         # family absent for this record
            with torch.no_grad():
                _, sim = proto_sim(pm, z, X.task)
                _, pl = expert_from_sim(pm, head, sim, m, p, X.task, X.classes, X.C)
            attr, e1, e0 = ig_proto(X, pm, head, sim, m, p, targets)
            e1, e0, pl = e1.float().cpu().numpy(), e0.float().cpu().numpy(), pl[0].float().cpu().numpy()
            pi = X.pinfo[f]
            P = len(pi.stmt)
            for jj, c in enumerate(targets):
                wk = W[c, k]
                ap = attr[jj].sum(0).float().cpu().numpy()
                evid = float(e1[c] - e0[c])
                proto_abs[jj] += abs(wk * evid)
                ev_abs[jj] += abs(evid)
                ig_err[jj] += abs(float(ap.sum()) - evid)
                hd = float(e1[c] - pl[c])
                head_share[jj].append(abs(hd) / (abs(pl[c]) + abs(hd) + 1e-8))
                posv = np.clip(ap, 0, None)
                own[jj] += posv[pi.stmt_idx == c].sum()
                tot[jj] += posv.sum()
                order = np.argsort(-ap)
                own_ids = np.flatnonzero(pi.stmt_idx == c)
                variants, labels = [], []
                for kk in ks:
                    if kk > P:
                        continue
                    variants.append(order[:kk]); labels.append(("top", kk))
                    for _ in range(args.n_random):
                        variants.append(rng.choice(P, kk, replace=False)); labels.append(("random_family", kk))
                        if len(own_ids) >= kk:
                            variants.append(rng.choice(own_ids, kk, replace=False))
                            labels.append(("random_statement", kk))
                d = deletion_logits(X, pm, head, sim, m, p, variants, c) - float(e1[c])
                for (kind, kk), dv in zip(labels, d):
                    dl = float(wk * dv)
                    del_rows.append(dict(ecg_id=rec, statement=X.classes[c], true=int(yv[c] > 0), fam=f, kind=kind,
                                         k=kk, d_logit=dl, d_prob=float(sigmoid(L[c] + dl) - prob[c])))
        for jj, c in enumerate(targets):
            cov_rows.append(dict(ecg_id=rec, statement=X.classes[c], true=int(yv[c] > 0), prob=float(prob[c]),
                                 prototype_share=proto_abs[jj] / (proto_abs[jj] + fus_abs[jj] + 1e-8),
                                 own_statement_share=own[jj] / tot[jj] if tot[jj] > 0 else np.nan,
                                 head_share=float(np.mean(head_share[jj])) if head_share[jj] else np.nan,
                                 ig_rel_error=ig_err[jj] / (ev_abs[jj] + 1e-6)))
        if (i + 1) % 20 == 0 or i + 1 == len(sample):
            el = time.time() - t0
            print(f"  {i + 1}/{len(sample)} records | {len(cov_rows)} (record, statement) pairs | {el / 60:.1f} min "
                  f"(~{el / (i + 1) * (len(sample) - i - 1) / 60:.1f} min left)")

    D, Cv = pd.DataFrame(del_rows), pd.DataFrame(cov_rows)
    D.to_csv(X.odir / f"explain_deletion_{args.split}.csv", index=False)
    Cv.to_csv(X.odir / f"explain_coverage_{args.split}.csv", index=False)
    summarize_deletion(D, Cv, ks, [f for f in AC.FAMS if f in model.protos], model.use_fusion, args.split)
    print(f"\nsaved -> {X.odir}/explain_deletion_{args.split}.csv, explain_coverage_{args.split}.csv")


def summarize_deletion(D, Cv, ks, fams, use_fusion, split):
    if D.empty:
        print("no (record, statement) pairs above threshold -> nothing to report")
        return
    case = ["ecg_id", "statement", "fam", "k"]
    M = D.groupby(case + ["kind"], as_index=False).d_logit.mean()
    piv = M.pivot_table(index=case, columns="kind", values="d_logit").reset_index()
    print("\n" + "=" * 104)
    print(f"PROTOTYPE DELETION TEST  ({split}, {Cv.ecg_id.nunique()} records, {len(Cv)} predicted (record, statement) "
          f"pairs; similarities of k prototypes set to 0)")
    print("change of the final logit, mean ± s.e.; 'top' = the k prototypes with the largest attribution; random "
          "= k random prototypes\nof the family / of the statement's own prototypes; 'wins' = share of cases where "
          "top-k lowers the logit more than random-own")
    print("=" * 104)
    print(f"{'family':7s} {'k':>3s}  {'top-k':>15s}  {'random (family)':>17s}  {'random (own stmt)':>18s}  {'wins':>5s}  {'n':>5s}")

    def ms(x):
        x = x.dropna()
        return f"{x.mean():+.3f} ± {x.std(ddof=1) / np.sqrt(len(x)):.3f}" if len(x) > 1 else "-"
    for f in fams + ["all"]:
        sub = piv if f == "all" else piv[piv.fam == f]
        for kk in ks:
            s = sub[sub.k == kk]
            if s.empty:
                continue
            rs = s["random_statement"] if "random_statement" in s else pd.Series(dtype=float)
            both = s.dropna(subset=["top", "random_statement"]) if "random_statement" in s else s.iloc[:0]
            wins = f"{(both['top'] < both['random_statement']).mean():.0%}" if len(both) else "-"
            print(f"{('all' if f == 'all' else FAM_NAME[f]):7s} {kk:3d}  {ms(s['top']):>15s}  "
                  f"{ms(s.get('random_family', pd.Series(dtype=float))):>17s}  {ms(rs):>18s}  {wins:>5s}  {len(s):5d}")
    print("\nEXPLANATION COVERAGE  (median [25th-75th pct] over the predicted pairs)")

    def q(col):
        x = Cv[col].dropna()
        return f"{x.median():.2f} [{x.quantile(.25):.2f}-{x.quantile(.75):.2f}]" if len(x) else "-"
    if use_fusion:
        print(f"  share of |evidence| carried by the prototype experts (rest: fusion): {q('prototype_share')}")
    print(f"  own-statement share of the supporting prototype evidence:            {q('own_statement_share')}")
    print(f"  Head share of the prototype expert logit |Head| / (|pl| + |Head|):    {q('head_share')}")
    print(f"  integrated-gradients completeness error (relative):                  {q('ig_rel_error')}")


# =========================================================
# EXAMPLE SELECTION  (--rank)
# =========================================================
def rank_candidates(X, c, cand, prob_of):
    """Explain statement c on the --pool most confident candidates and score each explanation.

    own_share  share of the supporting prototype evidence that comes from c's own prototypes
    top_own    share of the SHOWN supporting prototypes (the --per_family panels, else the --top list)
               that are prototypes of c
    match      mean cosine (negative -> 0) between each shown prototype and its matching token of this ECG
    named      with --hide_groups: share of the supporting evidence that comes from a prototype outside those
               groups AND a token of this ECG whose weak label is outside those groups
    proto_frac share of the evidence carried by prototype experts (1 without a fusion expert)
    score      mean(own_share, top_own, match[, named]) * proto_frac -- a fixed rule, stated in the paper
    QRS/ST/PR/AV/AXV/fusion columns: share of |evidence| per expert (reported, NOT used for the score)
    with --overview, does the ECG make a clean overview figure (overview_items)?
    ov_fams     families with a named group that supports c (best: all)
    ov_clash    families whose segment overlaps another family's (same lead, or QRS/ST inside the AXV beat)
    ov_mismatch families whose segment's weak label is not the group of the shown prototype
    ov_named    mean over the families of the share of the family's evidence carried by the shown group
    and the candidates are sorted by these first (ov_fams, ov_clash, ov_mismatch, ov_named), then by score
    """
    hide = [g.strip() for g in X.args.hide_groups.split(",") if g.strip()]
    pool = sorted(cand, key=lambda r: -prob_of[r])[:X.args.pool]
    out = []
    for i, rec in enumerate(pool, 1):
        RR = run_record(X, rec, [c])
        rows = {f: token_rows(X.data, f, rec) for f in X.model.fams}
        S = statement_result(X, RR, 0, c, rows)
        shown = S["panels"] if S.get("panels") else S["top"]
        own = S["own_statement_share"] if np.isfinite(S["own_statement_share"]) else 0.0
        top_own = float(np.mean([it["statement"] == X.classes[c] for it in shown])) if shown else 0.0
        match = float(np.mean([max(it["cos"], 0.0) for it in shown])) if shown else 0.0
        named = 1.0 - S.get("hidden_total", 0.0)
        terms = [own, top_own, match] + ([named] if hide else [])
        pe, fe = S["decomposition"]["prototype_evidence"], S["decomposition"]["fusion_evidence"]
        pf = abs(pe) / (abs(pe) + abs(fe) + 1e-8)
        ev = {r["expert"]: abs(r["weight"] * r.get("evidence", 0.0)) for r in S["experts"]}
        tot = sum(ev.values()) + 1e-8
        row = dict(ecg_id=int(rec), true=",".join(X.classes[k] for k in np.flatnonzero(RR["yv"] > 0)),
                   prob=S["prob"], own_share=own, top_own=top_own, match=match)
        if hide:
            row["named"] = named
        row.update(proto_evidence=pe, proto_frac=pf, score=float(np.mean(terms)) * pf)
        if X.args.overview:
            items = overview_items(X, RR, S, 0, rows, exemplars=False)
            net = {r["expert"]: r["weight"] * r.get("evidence", 0.0) for r in S["experts"]}
            pf_ = [f for f in X.model.fams if f in RR["fam_out"]]
            sh = [f for f in pf_ if items.get(f) is not None]
            row.update(ov_fams=len(sh), ov_clash=sum(not items[f]["ov_free"] for f in sh),
                       ov_mismatch=sum(items[f]["token_group"] != items[f]["group"] for f in sh),
                       ov_named=float(np.mean([float(np.clip(items[f]["group_evidence"] / net[f], 0, 1))
                                               if (f in sh and net.get(f, 0.0) > 0) else 0.0 for f in pf_])))
        row.update({FAM_NAME[k]: v / tot for k, v in ev.items()})
        out.append(row)
        if i % 10 == 0 or i == len(pool):
            print(f"  ranked {i}/{len(pool)}")
    D = pd.DataFrame(out)
    D = D[D.proto_evidence > 0]
    if X.args.overview:
        keys = ["ov_fams", "ov_clash", "ov_mismatch", "ov_named", "score"]
        return D.sort_values(keys, ascending=[False, True, True, False, False]).reset_index(drop=True)
    return D.sort_values(["score", "prob"], ascending=False).reset_index(drop=True)


# =========================================================
# PROTOTYPE ATLAS  (--atlas: one page per (statement, family) for the physician rating)
# =========================================================
ATLAS_GRID = ("#eea7a3", "#f8d9d7")      # ECG paper: major / minor grid lines (light red)


def atlas_select(X):
    """One prototype per (statement c, family f): the prototype of c in f that is most often THE best-matching
    prototype of c (highest cosine to any token of the ECG) over the ECGs of the split that carry c.
    A fixed rule: it picks the prototype the model would show most often for c, before anyone sees an image."""
    model = X.model
    fams = [f for f in AC.FAMS if f in model.protos]
    hide = [g.strip() for g in X.args.hide_groups.split(",") if g.strip()]
    n_cls = len(X.classes)
    own = {f: [np.flatnonzero((X.pinfo[f].stmt_idx == c) & ~np.isin(X.pinfo[f].group.astype(str), hide))
               for c in range(n_cls)] for f in fams}
    wins = {f: np.zeros(len(X.pinfo[f].stmt)) for f in fams}
    cos_sum = {f: np.zeros(len(X.pinfo[f].stmt)) for f in fams}
    npos = {f: np.zeros(n_cls, dtype=int) for f in fams}
    loader = X.C.make_loader(X.recs, X.data, model.fams, X.label_map, batch_size=64)
    with torch.no_grad():
        for batch in loader:
            inputs, y = prep(X.C, batch, model.fams, X.dev, X.task)
            Y = y.cpu().numpy() > 0
            for f in fams:
                z, m, _ = expert_inputs(inputs, f, X.task)
                s = model.protos[f].proto(z).masked_fill(~m.bool().unsqueeze(-1), -2.0)
                s = s.amax(dim=1).float().cpu().numpy()                     # (B, P): best token per prototype
                has = m.bool().any(dim=1).cpu().numpy()
                for c in np.flatnonzero(Y.any(axis=0)):
                    ids, rows = own[f][c], np.flatnonzero(Y[:, c] & has)
                    if not len(ids) or not len(rows):
                        continue
                    sc = s[np.ix_(rows, ids)]
                    w = ids[sc.argmax(axis=1)]
                    np.add.at(wins[f], w, 1)
                    np.add.at(cos_sum[f], w, sc.max(axis=1))
                    npos[f][c] += len(rows)
    out = []
    for f in fams:
        for c in range(n_cls):
            ids = own[f][c]
            if not len(ids) or npos[f][c] == 0:
                continue
            wv, cv = wins[f][ids], cos_sum[f][ids] / np.maximum(wins[f][ids], 1)
            order = ids[np.lexsort((-cv, -wv))]                             # most wins, then highest cosine
            top = [p for p in order[:X.args.atlas_k] if wins[f][p] > 0] or [order[0]]
            for rank, p in enumerate(top, 1):
                p = int(p)
                out.append(dict(statement=X.classes[c], fam=f, rank=rank, proto=p, group=str(X.pinfo[f].group[p]),
                                n_pos=int(npos[f][c]), wins=int(wins[f][p]), win_share=float(wins[f][p] / npos[f][c]),
                                mean_cos=float(cos_sum[f][p] / max(wins[f][p], 1)), n_own=int(len(ids)),
                                target_pair=X.classes[c] in AC.TARGET_STATEMENTS.get(f, [])))
    return pd.DataFrame(out)


ATLAS_SPAN_FAMS = {"st"}      # families whose measured span is drawn darker (QRS q_on/q_off: 10-ms steps at 100 Hz,
                              # wide QRS underestimated -> not shown; add "qrs" / "axv" here to show them)


def token_span(row, f, win):
    """the part of the token window the labelling functions measured (absolute samples), None if unknown:
    QRS / AXV: QRS onset - offset (q_on / q_off); ST: the ST measurement window of the episode
    (episode_st_start/end_sample, relative to episode_start). PR/AV tokens are the whole lead -> None."""
    def num(col):
        return float(row[col]) if col in row.index and pd.notna(row[col]) else None
    if f not in ATLAS_SPAN_FAMS:
        return None
    if f == "st":
        a, b, o = num("episode_st_start_sample"), num("episode_st_end_sample"), num("episode_start")
        span = (o + a, o + b) if None not in (a, b, o) else None
    elif f in ("qrs", "axv"):
        a, b = num("q_on"), num("q_off")
        span = (a, b) if None not in (a, b) else None
    else:
        span = None
    if span is None or not (win[0] - 1 <= span[0] < span[1] <= win[1] + 1):
        return None                                                         # outside the window: not shown
    return (int(span[0]), int(span[1]))


def atlas_source(X, D):
    """The real training segment of every selected prototype: its nearest training token (for projected
    prototypes the segment itself, cosine 1.00)."""
    hide = [g.strip() for g in X.args.hide_groups.split(",") if g.strip()]
    cols = {k: [] for k in ("src_ecg", "src_label", "src_leads", "src_win", "src_cos", "src_has_statement",
                            "src_span", "src_group")}
    for f, g in D.groupby("fam", sort=False):
        if f not in X.stores:
            print(f"loading the {FAM_NAME[f]} train store ...")
            X.stores[f] = Store(f, X.args.mode)
        st = X.stores[f]
        groups = [None if x == "ALL" else str(x) for x in g.group] if X.args.same_group else None
        vecs = X.pinfo[f].trained[g.proto.values]
        res = st.nearest(vecs, 1, groups=groups, exclude=hide)
        if groups is not None and any(len(lst) == 0 for lst in res):         # relax: any labelled token
            alt = st.nearest(vecs, 1, exclude=hide)
            res = [lst if lst else a for lst, a in zip(res, alt)]
        for (i, r), lst in zip(g.iterrows(), res):
            if not lst:
                for k in cols:
                    cols[k].append((i, None))
                continue
            row, cos = lst[0]
            ti = token_info(st.meta.iloc[row])
            lab = X.label_map.get(ti["ecg_id"])
            c = X.classes.index(r.statement)
            for k, v in (("src_ecg", ti["ecg_id"]), ("src_label", ti["label"]), ("src_leads", ti["leads"]),
                         ("src_win", ti["win"]), ("src_cos", cos),
                         ("src_has_statement", None if lab is None else bool(lab[c])),
                         ("src_span", token_span(st.meta.iloc[row], f, ti["win"])), ("src_group", ti["group"])):
                cols[k].append((i, v))
    for k, v in cols.items():
        D[k] = pd.Series(dict(v), dtype=object)
    return D


def _paper_grid(ax, x0, x1, y0, y1, minor=True):
    """ECG paper: 0.2 s / 0.5 mV major squares, 0.04 s / 0.1 mV minor squares."""
    steps = [(0.2, 0.5, 0.6, ATLAS_GRID[0])] + ([(0.04, 0.1, 0.3, ATLAS_GRID[1])] if minor else [])
    for dx, dy, lw, col in steps[::-1]:
        for x in np.arange(np.ceil(x0 / dx) * dx, x1, dx):
            ax.axvline(x, color=col, lw=lw, zorder=0)
        for y in np.arange(np.ceil(y0 / dy) * dy, y1, dy):
            ax.axhline(y, color=col, lw=lw, zorder=0)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(0.4)                                   # 25 mm/s and 10 mm/mV: square ECG paper
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


PRED_TEXT = {                                   # the predicate groups (weak labels) in clinical words
    "qrs":  {"RBBB": "right bundle branch block morphology", "LBBB": "left bundle branch block morphology",
             "NARROW": "narrow (normal) QRS"},
    "st":   {"up": "ST elevation", "down": "ST depression", "none": "no ST deviation"},
    "prav": {"normal": "normal PR and AV conduction", "first_deg_avb": "first-degree AV block",
             "wenckebach": "Mobitz I (Wenckebach)", "mobitz_ii": "Mobitz II", "high_grade_block": "high-grade AV block",
             "short_pr": "short PR"},
    "axv":  {"LAD": "left axis deviation", "RAD": "right axis deviation", "LVH_V": "LVH voltage",
             "LOW_V": "low QRS voltage", "PRWP": "poor R-wave progression", "AXV_NORMAL": "normal axis and voltage"},
}
MULTI_FAMS = {"axv"}                            # predicates that can co-occur -> "tick all that apply"


def _rating(ar, shown, wide, fam, group, q2):
    """question 1: representativeness of the statement (1-5, as ProtoECGNet); question 2: the weak label --
    blind (which predicate does the segment show?) or confirm (the labelling functions said <group>: agree?)."""
    ar.axis("off")
    box = "\u25a1"
    # y positions (axes fraction): the wide layout (PR/AV) is a short strip with the questions side by side
    L = (dict(h=0.95, t=0.82, b=0.55, sc=0.37, x2=0.5, h2=0.95, t2=0.82, o2=0.58, dy=0.12, col=0.25) if wide else
         dict(h=0.97, t=0.89, b=0.73, sc=0.64, x2=0.0, h2=0.50, t2=0.42, o2=0.30, dy=0.065, col=0.5))
    ar.text(0.0, L["h"], "1  Representativeness", fontsize=10.5, weight="bold", color=INK, va="top")
    t1 = f"Does the highlighted segment show a typical or defining presentation of {shown}?"
    ar.text(0.0, L["t"], textwrap.fill(t1, 58), fontsize=9.5, color=INK, va="top")
    ar.text(0.0, L["b"], "   ".join(f"{box} {i}" for i in range(1, 6)), fontsize=13, color=INK, va="top")
    ar.text(0.0, L["sc"], "1 = not at all  ...  5 = textbook example", fontsize=8, color=INK2, va="top")
    x2 = L["x2"]
    ar.text(x2, L["h2"], "2  Segment finding", fontsize=10.5, weight="bold", color=INK, va="top")
    opts = PRED_TEXT.get(fam, {})
    if q2 == "confirm":
        t2 = f"The automatic labelling found evidence of {opts.get(group, group)} in this segment. Do you agree?"
        ar.text(x2, L["t2"], textwrap.fill(t2, 58), fontsize=9.5, color=INK, va="top")
        ar.text(x2, L["o2"] - L["dy"], f"{box} yes     {box} no     {box} cannot tell", fontsize=11, color=INK,
                va="top")
    else:
        how = "tick all that apply" if fam in MULTI_FAMS else "tick one"
        ar.text(x2, L["t2"], f"The highlighted segment shows evidence of:\n({how})",
                fontsize=9.5, color=INK, va="top")
        items = list(opts.values()) + ["cannot tell"]
        per = int(np.ceil(len(items) / (2 if len(items) > 4 else 1)))
        for k, txt in enumerate(items):
            ar.text(x2 + (k // per) * L["col"], L["o2"] - (k % per) * L["dy"], f"{box} {txt}", fontsize=9,
                    color=INK, va="top")
    ar.text(0.0, -0.02, "Comment: " + "_" * (110 if wide else 48), fontsize=9.5, color=INK, va="bottom")


def atlas_page(pdf, it, sig, shown, desc, fam, q2="blind"):
    """One A4 landscape page: the 12-lead 10-s ECG of the segment's record (segment shaded), the segment
    enlarged on ECG paper (25 mm/s, 10 mm/mV proportions), and the two rating questions. No model numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    leads, (s, e) = list(it["src_leads"]), it["src_win"]
    span = it.get("src_span") if isinstance(it.get("src_span"), (tuple, list)) else None
    T = sig.shape[1]
    long_tok = len(leads) == 1 and (e - s) > 2 * FS                   # PR/AV: the whole 10-s lead
    fig = plt.figure(figsize=(11.69, 8.27))
    lead_txt = LEADS[leads[0]] if len(leads) == 1 else "all 12 leads (one beat)"
    fig.text(0.04, 0.965, f"Item {it['item']}", fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.16, 0.965, f"{shown}: {desc}", fontsize=13, color=INK, va="top")
    fig.text(0.16, 0.935, f"family {FAM_NAME[fam]}  \u00b7  highlighted segment: {lead_txt}, "
             f"{s / FS:.2f}\u2013{e / FS:.2f} s", fontsize=9.5, color=INK2, va="top")
    if long_tok:
        gs = fig.add_gridspec(3, 1, left=0.05, right=0.98, top=0.90, bottom=0.04, height_ratios=[1.45, 0.62, 0.5],
                              hspace=0.18)
        az, ar = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0])
    else:
        gs = fig.add_gridspec(2, 2, left=0.05, right=0.98, top=0.90, bottom=0.05, height_ratios=[1.45, 1.0],
                              width_ratios=[1.55, 1.0], hspace=0.2, wspace=0.08)
        az, ar = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    # --- overview: 12 leads, 10 s, segment shaded ---
    ax = fig.add_subplot(gs[0, :] if not long_tok else gs[0, 0])
    p2p = [np.percentile(sig[i], 99.5) - np.percentile(sig[i], 0.5) for i in range(12)]
    off = float(np.clip(1.1 * max(p2p), 2.0, 6.0))
    for i in range(12):
        ax.plot(np.arange(T) / FS, sig[i] - np.median(sig[i]) - i * off, color=INK, lw=0.6, zorder=2)
        ax.text(-0.08, -i * off, LEADS[i], ha="right", va="center", fontsize=8, color=INK2)
    for l in leads:
        ax.add_patch(Rectangle((s / FS, -l * off - off / 2), (e - s) / FS, off, facecolor=FAM_COLOR[fam],
                               alpha=0.28, lw=0, zorder=1))
        if span is not None:                                             # the exact measured part: darker
            ax.add_patch(Rectangle((span[0] / FS, -l * off - off / 2), max(span[1] - span[0], 1) / FS, off,
                                   facecolor=FAM_COLOR[fam], alpha=0.75, lw=0, zorder=1))
    for x in np.arange(0, T / FS + 1e-6, 0.2):
        ax.axvline(x, color=ATLAS_GRID[1], lw=0.5, zorder=0)
    ax.set_xlim(0, T / FS)
    ax.set_ylim(-11.5 * off, 0.6 * off)
    ax.set_yticks([])
    ax.tick_params(labelsize=7)
    ax.set_xlabel("time (s)", fontsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    # --- the segment enlarged on ECG paper ---
    if len(leads) == 1:
        pad = 0.0 if long_tok else 0.2                                   # 0.2 s of context around a beat / episode
        a, b = max(0, int(s - pad * FS)), min(T, int(e + pad * FS))
        seg = sig[leads[0], a:b] - np.median(sig[leads[0], s:e])
        t = np.arange(a, b) / FS
        _paper_grid(az, t[0], t[-1], min(seg.min(), -0.5) - 0.2, max(seg.max(), 0.5) + 0.2)
        if not long_tok:
            az.axvspan(s / FS, e / FS, color=FAM_COLOR[fam], alpha=0.15, lw=0, zorder=1)
        if span is not None:
            az.axvspan(span[0] / FS, max(span[1], span[0] + 1) / FS, color=FAM_COLOR[fam], alpha=0.45, lw=0, zorder=1)
        az.plot(t, seg, color=INK, lw=1.2 if not long_tok else 0.9, zorder=2)
        what = {"st": "the ST measurement window", "qrs": "QRS onset to offset"}.get(fam, "")
        az.set_title(f"lead {LEADS[leads[0]]}" + ("" if long_tok else "  (light: the segment, \u00b10.2 s context"
                     + (f"; dark: {what})" if span is not None and what else ")")), fontsize=9, loc="left", color=INK)
    else:                                                               # AXV: the beat in all 12 leads, 2 rows x 6
        w, gap = (e - s) / FS, 0.12
        segs = [sig[l, s:e] - np.median(sig[l, s:e]) for l in range(12)]
        lo = min(min(x.min() for x in segs), -0.5) - 0.2
        hi = max(max(x.max() for x in segs), 0.5) + 0.35
        h = hi - lo
        _paper_grid(az, 0, 6 * (w + gap), lo - h, hi)
        for l, x in enumerate(segs):
            x0, y0 = (l % 6) * (w + gap), -(l // 6) * h
            if span is not None:
                az.add_patch(Rectangle((x0 + (span[0] - s) / FS, y0 + lo), max(span[1] - span[0], 1) / FS, h,
                                       facecolor=FAM_COLOR[fam], alpha=0.35, lw=0, zorder=1))
            az.plot(x0 + np.arange(len(x)) / FS, x + y0, color=INK, lw=1.0, zorder=2)
            az.text(x0 + 0.02, y0 + hi - 0.08, LEADS[l], fontsize=7.5, color=INK, va="top", zorder=3,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        az.set_title("the beat in every lead" + ("  (dark: QRS onset to offset)" if span is not None else ""),
                     fontsize=9, loc="left", color=INK)
    _rating(ar, shown, long_tok, fam, str(it.get("src_group", "")), q2)
    pdf.savefig(fig)
    plt.close(fig)


def run_atlas(X):
    args = X.args
    t0 = time.time()
    A = atlas_select(X)
    rng = np.random.default_rng(args.atlas_seed)
    print(f"selected {len(A)} prototypes for {A.groupby(['statement', 'fam']).ngroups} (statement, family) pairs "
          f"from {X.args.split} ECGs ({A[A.target_pair].groupby(['statement', 'fam']).ngroups} target pairs) "
          f"| {time.time() - t0:.0f}s")
    if args.atlas_pairs == "targets":
        # pages: the target pairs (top --atlas_k each) + --atlas_nontarget reference pairs (best prototype each) +
        # --atlas_controls blind controls: the best prototype of further non-target pairs, shown under a wrong
        # TARGET statement of the same family (a real segment that does not come from the statement on the page)
        T = A[A.target_pair].assign(role="target", shown=lambda d: d.statement)
        pool = A[~A.target_pair & (A["rank"] == 1)]
        pick = rng.permutation(len(pool))
        R = pool.iloc[pick[:args.atlas_nontarget]].assign(role="reference", shown=lambda d: d.statement)
        cand = pool.iloc[pick[args.atlas_nontarget:]]
        cand = cand[cand.fam.isin(T.fam.unique())]
        Cn = cand.iloc[:args.atlas_controls].copy()
        Cn["role"] = "control"
        Cn["shown"] = [str(rng.choice(sorted(set(T.statement[T.fam == f]) - {s}))) for f, s in zip(Cn.fam, Cn.statement)]
        D = pd.concat([T, R, Cn], ignore_index=True)
    else:
        assert args.atlas_controls == 0, "--atlas_controls needs --atlas_pairs targets"
        D = A.assign(role=np.where(A.target_pair, "target", "other"), shown=A.statement)
    D["control"] = D.role == "control"
    D = atlas_source(X, D.reset_index(drop=True))
    D = D[D.src_ecg.notna()].reset_index(drop=True)
    order = rng.permutation(len(D)) if args.atlas_order == "shuffle" else np.arange(len(D))
    D = D.iloc[order].reset_index(drop=True)
    D.insert(0, "item", [f"A{k + 1:03d}" for k in range(len(D))])
    D["model"] = os.environ.get("PG_E2E_TAG", "").strip() or f"decoupled:{args.variant}"
    scp = pd.read_csv(AC.ROOT / "ptbxl/scp_statements.csv", index_col=0)
    desc = {k: str(v) for k, v in scp["description"].items()}
    odir = X.odir / "atlas"
    odir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.atlas_pairs}"
    write_atlas(X, D, odir, tag, desc)
    if args.atlas_extra:
        # a second PDF for another rater: these pages + the target pages (best prototype each) of another model's
        # atlas key (e.g. the decoupled model), shuffled together under new item numbers M001...
        E = pd.read_csv(args.atlas_extra)
        E = E[(E.role == "target") & (E["rank"] == 1)].copy()
        for c in ("src_leads", "src_win", "src_span"):
            E[c] = [ast.literal_eval(v) if isinstance(v, str) else None for v in E[c]]
        E["src_ecg"] = E.src_ecg.astype(int)
        M = pd.concat([D.assign(src_item=D["item"]), E.assign(src_item=E["item"])], ignore_index=True)
        M = M.drop(columns=["item"]).iloc[rng.permutation(len(M))].reset_index(drop=True)
        M.insert(0, "item", [f"M{k + 1:03d}" for k in range(len(M))])
        seg = M.src_ecg.astype(str) + "|" + M.src_label.astype(str)
        dup = seg[seg.duplicated(keep=False)]
        if len(dup):
            print(f"note: {dup.nunique()} segment(s) appear on more than one page of the mixed atlas")
        write_atlas(X, M, odir, tag + "_mixed", desc)


def write_atlas(X, D, odir, tag, desc):
    """the PDF (raters), the empty rating sheet (raters) and the key (analysis) of one atlas."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(odir / f"atlas_{tag}.pdf") as pdf:
        for k, it in D.iterrows():
            sig = X.sigs.get(int(it.src_ecg))
            if sig is None:
                print(f"  {it['item']}: no signal for ECG {it.src_ecg} -> skipped")
                continue
            atlas_page(pdf, it, sig, it.shown, desc.get(it.shown, ""), it.fam, X.args.atlas_q2)
            if (k + 1) % 25 == 0:
                print(f"  {k + 1}/{len(D)} pages")
    D["src_finding"] = [PRED_TEXT.get(f, {}).get(str(g), str(g)) for f, g in zip(D.fam, D.src_group)]
    D.to_csv(odir / f"atlas_key_{tag}.csv", index=False)                       # for the analysis, not the raters
    pd.DataFrame(dict(item=D["item"], statement=D.shown, representativeness="", segment_finding="",
                      comment="")).to_csv(odir / f"atlas_rating_{tag}.csv", index=False)
    print(D.groupby([c for c in ("model", "role", "fam") if c in D]).agg(
        pages=("item", "size"), pairs=("statement", "nunique"), median_win_share=("win_share", "median"),
        min_src_cos=("src_cos", "min")).to_string())
    print(f"\nsaved -> {odir}/atlas_{tag}.pdf  (raters)\n         {odir}/atlas_rating_{tag}.csv  (raters)\n"
          f"         {odir}/atlas_key_{tag}.csv  (key: selection, source segment, controls)\n")


# =========================================================
# CURATION SHEET  (--curation: the most influential prototypes per predicate group, crossed out by experts)
# =========================================================
CURATION_TARGETS = {    # = faithfulness_ablation.GROUP_TARGETS (a priori); groups without a target statement: none
    "qrs":  {"RBBB": ["CRBBB", "IRBBB"], "LBBB": ["CLBBB", "ILBBB"]},
    "st":   {"up": ["STE_"], "down": ["STD_", "DIG"]},
    "prav": {"first_deg_avb": ["1AVB", "LPR"], "wenckebach": ["2AVB"], "mobitz_ii": ["2AVB"],
             "high_grade_block": ["3AVB"], "short_pr": ["WPW"]},
    "axv":  {"LAD": ["LAFB"], "RAD": ["LPFB", "RVH"], "LVH_V": ["LVH", "VCLVH", "HVOLT"], "LOW_V": ["LVOLT"]},
}
CURATION_CONTROL_GROUP = {"qrs": "NARROW", "st": "none", "prav": "normal", "axv": "AXV_NORMAL"}  # --curation_controls
CURATION_LAYOUT = {"qrs": (2, 2), "st": (2, 3), "prav": (4, 1), "axv": (2, 2)}     # cells per page (rows, cols)
CURATION_12LEAD = {"qrs"}           # single-lead beat tokens drawn as the beat in all 12 leads, the token lead marked
CURATION_ZOOM = {"prav"}            # 10-s strips: + one beat enlarged (P wave to QRS)
ZOOM_BEFORE, ZOOM_AFTER = 0.45, 0.12   # enlarged beat: seconds before / after the R peak (PR up to ~0.35 s visible)
CURATION_SCALE = ("Rate how clearly the segment shows {what}: 1 = clearly not, 2 = probably not, 3 = uncertain, "
                  "4 = probably, 5 = clearly. Tick □ cannot judge if the signal does not allow a judgment. "
                  "Grid: large squares 0.2 s and 0.5 mV, small squares 0.04 s and 0.1 mV.")
CURATION_RATE = "1    2    3    4    5      □ cannot judge"      # under every cell: circle one number
CURATION_NOTE = {
    "qrs":  "Judge the highlighted lead, the segment the model uses; the other leads of the same beat are context only.",
    "st":   "Light shading: the episode the model uses; dark band: where the ST level was measured.",
    "prav": "Right: one beat of the strip enlarged (P wave to QRS; tall QRS peaks are cut off), marked in the strip.",
}


def curation_groups(X):
    """{(family, group): target class indices} for the groups of the model that have target statements"""
    out = {}
    for f, gt in CURATION_TARGETS.items():
        if f not in X.model.protos:
            continue
        for g, ts in gt.items():
            cs = [X.classes.index(s) for s in ts if s in X.classes]
            if cs and g in X.model.protos[f].groups:
                out[(f, g)] = cs
    return out


def curation_k(X):
    """--curation_k for every family, overridden per family by --curation_k_fam (e.g. st=40)"""
    k = {f: X.args.curation_k for f in CURATION_TARGETS}
    for part in [p.strip() for p in X.args.curation_k_fam.split(",") if p.strip()]:
        f, v = part.split("=")
        assert f.strip() in k, f"--curation_k_fam: unknown family {f}"
        k[f.strip()] = int(v)
    return k


def curation_influence(X):
    """Influence of every prototype of a target group on the group's target statements, summed over the --split
    ECGs that carry one of them (see CURATION INFLUENCE in the docstring). Computed once and cached in
    curation/curation_influence_<split>.npz (--curation_recompute: compute again); the selection (top K per group)
    is made from it, so another K or layout needs no new run."""
    groups = curation_groups(X)
    assert groups, "no predicate group with target statements in this model"
    gmask = {k: X.pinfo[k[0]].group.astype(str) == k[1] for k in groups}
    cache = X.odir / "curation" / f"curation_influence_{X.args.split}.npz"
    use_cache = not X.args.curation_max_records and not X.args.curation_recompute and cache.exists()
    if use_cache:
        z = np.load(cache, allow_pickle=True)
        assert int(z["ckpt_epoch"]) == int(X.ck["epoch"]), f"{cache.name} is from another checkpoint -> --curation_recompute"
        infl = {f: z[f"infl__{f}"] for f in X.model.protos}
        n_sup = {f: z[f"nsup__{f}"] for f in X.model.protos}
        n = int(z["n_ecgs"])
        assert all(len(infl[f]) == len(X.pinfo[f].stmt) for f in infl), f"{cache.name}: other prototype bank"
        print(f"curation: influence from {cache} ({n} ECGs; --curation_recompute computes it again)")
    else:
        tcls = sorted({c for cs in groups.values() for c in cs})
        recs = [r for r in X.recs if X.label_map.get(r) is not None and any(X.label_map[r][c] > 0 for c in tcls)]
        if X.args.curation_max_records:
            recs = recs[:X.args.curation_max_records]
        n = len(recs)
        infl = {f: np.zeros(len(X.pinfo[f].stmt)) for f in X.model.protos}
        n_sup = {f: np.zeros(len(X.pinfo[f].stmt), dtype=int) for f in X.model.protos}
        print(f"curation: influence of the prototypes of {len(groups)} predicate groups on {X.args.split} ECGs "
              f"with a target statement ({n} ECGs) ...")
        t0 = time.time()
        for i, r in enumerate(recs, 1):
            tg = [c for c in tcls if X.label_map[r][c] > 0]
            RR = run_record(X, r, tg, only={f for (f, g), cs in groups.items() if set(cs) & set(tg)})
            for f, fo in RR["fam_out"].items():
                per = fo["attr"].sum(axis=1)                               # (n_targets, P): summed over the tokens
                for (ff, g), cs in groups.items():
                    if ff != f:
                        continue
                    for c in cs:
                        if c in tg:
                            v = np.maximum(RR["W"][c, fo["k"]] * per[tg.index(c)], 0.0) * gmask[(f, g)]
                            infl[f] += v
                            n_sup[f] += v > 0
            if i % 50 == 0 or i == n:
                print(f"  {i}/{n} ECGs | {time.time() - t0:.0f}s")
        if not X.args.curation_max_records:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, n_ecgs=n, ckpt_epoch=int(X.ck["epoch"]),
                                **{f"infl__{f}": v for f, v in infl.items()}, **{f"nsup__{f}": v for f, v in n_sup.items()})
            print(f"influence cached -> {cache}")
    K = curation_k(X)
    rows, summary = [], []
    for (f, g), cs in groups.items():
        gm = gmask[(f, g)]
        tot = float(infl[f][gm].sum())
        ids = np.flatnonzero(gm & (infl[f] > 0))
        top = ids[np.argsort(-infl[f][ids])][:K[f]]
        for rank, p in enumerate(top, 1):
            rows.append(dict(fam=f, group=g, proto=int(p), statement=str(X.pinfo[f].stmt[p]), rank=rank,
                             influence=float(infl[f][p]), influence_share=float(infl[f][p] / tot) if tot > 0 else np.nan,
                             n_support=int(n_sup[f][p]), group_size=int(gm.sum()),
                             targets=",".join(X.classes[c] for c in cs)))
        summary.append(dict(family=FAM_NAME[f], group=g, targets=",".join(X.classes[c] for c in cs),
                            prototypes=int(gm.sum()), with_influence=len(ids), selected=len(top),
                            share_of_group_influence=float(infl[f][top].sum() / tot) if tot > 0 else np.nan))
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    return pd.DataFrame(rows), n


def r_peaks(x, fs=FS):
    """R peaks of one lead (numpy only): the largest |x - median| within +-0.4 s (no P or T wave next to a QRS),
    between half and twice the typical beat amplitude (median of the 2-s maxima: an artefact sets no threshold)"""
    a = np.abs(x - np.median(x))
    w, n = int(0.4 * fs), int(2 * fs)
    typ = np.median([a[i:i + n].max() for i in range(0, len(a) - n + 1, n)]) if len(a) >= n else a.max()
    return np.array([i for i in range(len(a)) if 0.5 * typ <= a[i] <= 2.0 * typ
                     and a[i] == a[max(0, i - w):i + w + 1].max()], dtype=int)


def zoom_beat(seg):
    """(za, zb, R) of the enlarged beat of a strip: ZOOM_BEFORE / ZOOM_AFTER around the R peak nearest the middle"""
    pk = r_peaks(seg)
    if not len(pk):
        return None
    R = int(pk[np.argmin(np.abs(pk - len(seg) / 2))])
    return max(0, R - int(ZOOM_BEFORE * FS)), min(len(seg), R + int(ZOOM_AFTER * FS)), R


def zoom_yrange(seg, zw):
    """amplitude range of the enlarged beat: the P wave and PR segment in full (up to 40 ms before the R peak) with
    0.6 mV above and 0.4 mV below for the QRS onset; taller QRS peaks are cut off, so the P wave stays large"""
    za, zb, R = zw
    pre = seg[za:max(za + 1, R - int(0.04 * FS))]
    lo, hi = min(pre.min(), -0.2) - 0.4, max(pre.max(), 0.2) + 0.6
    return max(lo, -1.0), min(hi, 1.2)    # at fast rates the window holds the previous QRS: it must not set the scale


def beat_yrange(sig, s, e):
    """amplitude range (mV) of one beat in the two rows of the 12-lead panel (limb leads, chest leads), each lead
    centred on its median: (lo_limb, hi_limb, lo_chest, hi_chest)"""
    out = []
    for row in (range(6), range(6, 12)):
        segs = [sig[l, s:e] - np.median(sig[l, s:e]) for l in row]
        out += [min(min(x.min() for x in segs), -0.5) - 0.2, max(max(x.max() for x in segs), 0.5) + 0.35]
    return tuple(out)


def cell_window(it, T, dur=None):
    """samples (a, b) of a single-lead cell: the token + 0.2 s (10-s strips: the token), widened with real signal
    to dur seconds when another cell of the page is longer"""
    s, e = int(it["src_win"][0]), int(it["src_win"][1])
    if (e - s) > 2 * FS:
        return s, e
    a, b = int(s - 0.2 * FS), int(e + 0.2 * FS)
    if dur is not None and int(round(dur * FS)) > b - a:
        extra = int(round(dur * FS)) - (b - a)
        a, b = a - extra // 2, b + extra - extra // 2
    n = min(b - a, T)
    a = min(max(a, 0), T - n)
    return a, a + n


def cell_extent(sig, it, fam, dur=None):
    """what a cell needs on calibrated ECG paper: cell = (seconds, lo, hi) (12-lead: (seconds, lo, hi) per row; None
    for the 10-s strips: full width, not calibrated), zoom = (lo, hi) of the enlarged beat (strips of CURATION_ZOOM)"""
    leads, (s, e) = list(it["src_leads"]), it["src_win"]
    if len(leads) == 1 and fam not in CURATION_12LEAD:
        a, b = cell_window(it, sig.shape[1], dur)
        seg = sig[leads[0], a:b] - np.median(sig[leads[0], s:e])
        if (e - s) <= 2 * FS:
            return dict(cell=((b - a) / FS, min(seg.min(), -0.5) - 0.2, max(seg.max(), 0.5) + 0.2), zoom=None)
        zw = zoom_beat(seg) if fam in CURATION_ZOOM else None
        if zw is None:
            return dict(cell=None, zoom=None)
        return dict(cell=None, zoom=zoom_yrange(seg, zw))
    return dict(cell=((e - s) / FS, *beat_yrange(sig, s, e)), zoom=None)


def page_extent(X, P, fam):
    """the common extent (cell_extent) of the cells of one page: all calibrated cells and all enlarged beats of a
    page get the same size and scale"""
    cells = [(X.sigs.get(int(it.src_ecg)), it) for _, it in P.iterrows()]
    cells = [(sg, it) for sg, it in cells if sg is not None]
    ex = [cell_extent(sg, it, fam) for sg, it in cells]
    c = [x["cell"] for x in ex if x["cell"] is not None]
    dur = max(x[0] for x in c) if c else None
    if dur is not None:                                         # the amplitude range over the widened cells
        c = [x["cell"] for x in (cell_extent(sg, it, fam, dur) for sg, it in cells) if x["cell"] is not None]
    z = [x["zoom"] for x in ex if x["zoom"] is not None]
    cell = None
    if c:                                                       # seconds: max; per row lo: min, hi: max
        cell = tuple([dur] + [(min if i % 2 else max)(x[i] for x in c) for i in range(1, len(c[0]))])
    return dict(cell=cell, zoom=(min(x[0] for x in z), max(x[1] for x in z)) if z else None)


def draw_12lead_beat(ax, sig, s, e, span, fam, mark=None, ext=None):
    """one beat in all 12 leads (limb leads above, chest leads below, each row as high as it needs) on ECG paper;
    mark = a lead to highlight (the model's segment); ext = the page's extent from page_extent: the beat centred
    in a box of the page's size"""
    from matplotlib.patches import Rectangle
    w, gap = (e - s) / FS, 0.12
    segs = [sig[l, s:e] - np.median(sig[l, s:e]) for l in range(12)]
    yr, W = list(beat_yrange(sig, s, e)), w
    if ext is not None:
        W = max(w, ext[0])
        yr = [(min if i % 2 == 0 else max)(v, ext[i + 1]) for i, v in enumerate(yr)]
    rows = [(yr[0], yr[1], 0.0), (yr[2], yr[3], np.floor((yr[0] - yr[3]) / 0.5) * 0.5)]   # (lo, hi, baseline)
    c = (W - w) / 2
    _paper_grid(ax, 0, 6 * (W + gap), rows[1][2] + rows[1][0], yr[1], minor=True)     # small squares: QRS width, voltage
    for l, x in enumerate(segs):
        lo, hi, y0 = rows[l // 6]
        h, x0 = hi - lo, (l % 6) * (W + gap)
        if mark == l:
            ax.add_patch(Rectangle((x0 - 0.02, y0 + lo), W + 0.04, h, facecolor=FAM_COLOR[fam], alpha=0.22, lw=0,
                                   zorder=1))
        if span is not None:
            ax.add_patch(Rectangle((x0 + c + (span[0] - s) / FS, y0 + lo), max(span[1] - span[0], 1) / FS, h,
                                   facecolor=FAM_COLOR[fam], alpha=0.35, lw=0, zorder=1))
        ax.plot(x0 + c + np.arange(len(x)) / FS, x + y0, color=INK, lw=1.3 if mark == l else 0.9, zorder=2)
        ax.text(x0 + 0.02, y0 + hi - 0.08, LEADS[l], fontsize=6.5, color=INK, va="top", zorder=3,
                weight="bold" if mark == l else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.85))


def curation_cell(ax, sig, it, fam, axz=None, ext=None, title=None, rate=True):
    """One sheet cell: the prototype's real segment on ECG paper -- a beat / an episode with 0.2 s of context
    (QRS: the beat in all 12 leads, the token lead marked), a PR/AV strip over the full width (+ one beat enlarged
    in axz), an AXV beat in all 12 leads -- with the item number and the check box. ext = page_extent: all
    calibrated cells of a page get the same size and scale."""
    leads, (s, e) = list(it["src_leads"]), it["src_win"]
    span = it.get("src_span") if isinstance(it.get("src_span"), (tuple, list)) else None
    long_tok = len(leads) == 1 and (e - s) > 2 * FS
    ce, ze = (ext["cell"], ext["zoom"]) if ext else (None, None)
    if len(leads) == 1 and fam not in CURATION_12LEAD:
        a, b = cell_window(it, sig.shape[1], None if ce is None else ce[0])
        seg = sig[leads[0], a:b] - np.median(sig[leads[0], s:e])
        t = np.arange(a, b) / FS
        if long_tok:                                    # strips: no spike decides the amplitude range
            lo, hi = np.percentile(seg, [0.5, 99.5])
            _paper_grid(ax, t[0], t[-1], min(lo, -0.5) - 0.2, max(hi, 0.5) + 0.2, minor=False)
        elif ce is None:
            _paper_grid(ax, t[0], t[-1], min(seg.min(), -0.5) - 0.2, max(seg.max(), 0.5) + 0.2)
        else:
            _paper_grid(ax, t[0], t[0] + max(ce[0], (b - a) / FS), ce[1], ce[2])
        if long_tok:
            ax.set_aspect("auto")                       # 10-s strips: the full cell width (the time axis matters)
        else:
            ax.axvspan(s / FS, e / FS, color=FAM_COLOR[fam], alpha=0.15, lw=0, zorder=1)
        if span is not None:
            ax.axvspan(span[0] / FS, max(span[1], span[0] + 1) / FS, color=FAM_COLOR[fam], alpha=0.45, lw=0, zorder=1)
        ax.plot(t, seg, color=INK, lw=0.8 if long_tok else 1.1, zorder=2)
        where = f"lead {LEADS[leads[0]]}"
        if axz is not None:
            zw = zoom_beat(seg)
            if zw is not None:
                za, zb, _ = zw
                ax.axvspan(t[za], t[zb - 1], color=FAM_COLOR[fam], alpha=0.25, lw=0, zorder=1)
                z, tz = seg[za:zb], t[za:zb]
                zlo, zhi = ze if ze is not None else zoom_yrange(seg, zw)
                _paper_grid(axz, tz[0], tz[-1], zlo, zhi)
                axz.plot(tz, z, color=INK, lw=1.2, zorder=2)
                axz.set_title("enlarged beat", fontsize=8, loc="left", color=INK2)
            else:
                axz.axis("off")
    else:
        mark = leads[0] if len(leads) == 1 else None
        draw_12lead_beat(ax, sig, s, e, span, fam, mark, ce)
        where = f"model segment: lead {LEADS[mark]}" if mark is not None else "one beat, all 12 leads"
    ax.set_title(f"{title or it['item']}    ({where})", fontsize=9.5, loc="left", color=INK)
    if rate:
        ax.text(0.0, -0.03, CURATION_RATE, transform=ax.transAxes, fontsize=9, ha="left", va="top", color=INK)


TYPICAL_LAYOUT = {"qrs": (1, 2), "st": (1, 2), "prav": (5, 1), "axv": (2, 2)}     # --curation_typical: one page each
TYPICAL_NOTE = {"qrs": "The highlighted lead is the segment the model uses; the other leads of the beat are context."}


def write_typical(X, D, odir, tag):
    """--curation_typical: one page per family with the most influential prototype (rank 1, the fixed curation
    rule) of each predicate group, drawn like the curation cells (its real training segment), without ratings"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    T = D[(~D["control"]) & (D["rank"] == 1)].drop_duplicates(["fam", "group"])
    with PdfPages(odir / f"curation_typical_{tag}.pdf") as pdf:
        for f, G in T.groupby("fam", sort=False):
            nr, nc = TYPICAL_LAYOUT.get(f, (2, 2))
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.04, 0.965, f"{FAM_NAME[f]}: the most influential prototype of each predicate group",
                     fontsize=13, weight="bold", color=INK, va="top")
            fig.text(0.04, 0.925, textwrap.fill("Each panel shows the real training segment of the prototype with the "
                     f"largest influence on the group's target statements. {TYPICAL_NOTE.get(f, CURATION_NOTE.get(f, ''))}",
                     150),
                     fontsize=10, color=INK2, va="top")
            gs = fig.add_gridspec(nr, nc, left=0.04, right=0.98, top=0.84, bottom=0.04, hspace=0.5, wspace=0.08)
            ext = page_extent(X, G, f)
            for k, (_, it) in enumerate(G.iterrows()):
                if f in CURATION_ZOOM:
                    sub = gs[k // nc, k % nc].subgridspec(1, 2, width_ratios=[3.3, 1.0], wspace=0.05)
                    ax, axz = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
                else:
                    ax, axz = fig.add_subplot(gs[k // nc, k % nc]), None
                sig = X.sigs.get(int(it.src_ecg))
                if sig is None:
                    ax.axis("off")
                    continue
                what = PRED_TEXT.get(f, {}).get(str(it.group), str(it.group))
                curation_cell(ax, sig, it, f, axz, ext, title=what[:1].upper() + what[1:], rate=False)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"saved -> {odir}/curation_typical_{tag}.pdf  (rank-1 prototype of each group: "
          + ", ".join(f"{FAM_NAME[f]} {g} = {i}" for f, g, i in zip(T.fam, T.group, T.item)) + ")")


def write_curation(X, D, odir, tag):
    """the sheet PDF + the empty sheet (raters): one cell / row per item (= shown segment), and the key (analysis):
    one row per prototype, several prototypes on the same segment share the item and its rating"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(odir / f"curation_{tag}.pdf") as pdf:
        for (f, g), G in D.groupby(["fam", "group"], sort=False):
            G = G.drop_duplicates("item")                                       # each shown segment once
            nr, nc = CURATION_LAYOUT.get(f, (3, 2))
            per = nr * nc
            pages = int(np.ceil(len(G) / per))
            what = PRED_TEXT.get(f, {}).get(g, g)
            note = CURATION_NOTE.get(f, "")
            for pg in range(pages):
                fig = plt.figure(figsize=(11.69, 8.27))
                fig.text(0.04, 0.965, f"{FAM_NAME[f]}: {what}", fontsize=13, weight="bold", color=INK, va="top")
                fig.text(0.96, 0.965, f"page {pg + 1} of {pages}", fontsize=9.5, color=INK2, va="top", ha="right")
                ctrl = (f"Each panel shows a real ECG segment: most are segments that the model uses as evidence of "
                        f"{what}, some are control segments." if D["control"].any() else
                        f"Each panel shows a real ECG segment that the model uses as evidence of {what}.")
                head = textwrap.fill(f"{ctrl} {CURATION_SCALE.format(what=what)} {note}", 150)
                fig.text(0.04, 0.935, head, fontsize=10, color=INK2, va="top")
                top = min(0.85, 0.935 - 0.022 * (head.count("\n") + 1) - 0.045)     # longer instructions: lower
                gs = fig.add_gridspec(nr, nc, left=0.04, right=0.98, top=top, bottom=0.03, hspace=0.45, wspace=0.08)
                P = G.iloc[pg * per:(pg + 1) * per]
                ext = page_extent(X, P, f)
                for k, (_, it) in enumerate(P.iterrows()):
                    if f in CURATION_ZOOM:
                        sub = gs[k // nc, k % nc].subgridspec(1, 2, width_ratios=[3.3, 1.0], wspace=0.05)
                        ax, axz = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
                    else:
                        ax, axz = fig.add_subplot(gs[k // nc, k % nc]), None
                    sig = X.sigs.get(int(it.src_ecg))
                    if sig is None:
                        ax.axis("off")
                        if axz is not None:
                            axz.axis("off")
                        ax.text(0.0, 0.5, f"{it['item']}: no signal for this segment", fontsize=9, color=WARN)
                        continue
                    curation_cell(ax, sig, it, f, axz, ext)
                pdf.savefig(fig)
                plt.close(fig)
    D["finding"] = [PRED_TEXT.get(f, {}).get(str(g), str(g)) for f, g in zip(D.fam, D.group)]
    D["src_same_group"] = (D.src_group.astype(str) == D.group.astype(str)).astype(float)  # the segment's weak label
    D.loc[D["control"], "src_same_group"] = np.nan                            # controls: other group by design
    D.to_csv(odir / f"curation_key_{tag}.csv", index=False)                    # for the analysis, not the raters
    S = D.drop_duplicates("item")
    pd.DataFrame(dict(item=S["item"], finding=S["finding"], score="", cannot_judge="", comment="")).to_csv(
        odir / f"curation_sheet_{tag}.csv", index=False)
    print(D.groupby(["fam", "group"], sort=False).agg(
        prototypes=("control", lambda s: int((~s).sum())), controls=("control", "sum"),
        items=("item", "nunique"), numbers=("item", lambda s: f"{s.min()}-{s.max()}"),
        min_src_cos=("src_cos", "min"), segment_has_the_label=("src_same_group", "mean"),
        share_of_group_influence=("influence_share", "sum")).to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nsaved -> {odir}/curation_{tag}.pdf  (raters)\n         {odir}/curation_sheet_{tag}.csv  (raters)\n"
          f"         {odir}/curation_key_{tag}.csv  (key: prototype ids, influence, source segment)\n")


def curation_controls(X, D):
    """--curation_controls FRAC: blind controls, about FRAC x the items of every predicate group: real training
    segments of the family's normal group (CURATION_CONTROL_GROUP, e.g. a narrow QRS on the RBBB page) from records
    that carry none of the group's target statements, in the leads of the group's own items. They are shuffled in
    and numbered like the other items; only the key marks them (control = True, proto = -1)."""
    D = D.assign(control=False)
    frac = X.args.curation_controls
    if frac <= 0:
        return D
    rng = np.random.default_rng(X.args.atlas_seed + 1)
    rows = []
    for (f, g), G in D.groupby(["fam", "group"], sort=False):
        st, cg = X.stores[f], CURATION_CONTROL_GROUP.get(f)
        n_items = len({f"{int(e)}|{list(l)}|{tuple(w)}" for e, l, w in zip(G.src_ecg, G.src_leads, G.src_win)})
        n = max(1, int(round(frac * n_items)))
        tg = [X.classes.index(c) for c in CURATION_TARGETS[f][g] if c in X.classes]
        ok_ecg = [e for e, lab in X.label_map.items() if lab is not None and not any(lab[c] > 0 for c in tg)]
        meta = st.meta
        cand = np.flatnonzero((meta["group"].astype(str).values == cg) & st.valid & np.isin(meta["ecg_id"].values, ok_ecg)
                              & ~np.isin(meta["ecg_id"].values, G.src_ecg.astype(int).values))
        assert len(cand) >= n, f"--curation_controls: only {len(cand)} {cg} segments for {FAM_NAME[f]} {g}"
        leads = [int(l[0]) for l in G.src_leads if len(l) == 1]
        lead_col = meta["lead"].values if ("lead" in meta.columns and leads) else None
        used = set()
        for _ in range(n):
            pool = cand
            if lead_col is not None:                                      # the leads of the group's own items
                pl = cand[lead_col[cand] == rng.choice(leads)]
                pool = pl if len(pl) else cand
            pool = [i for i in pool if int(meta["ecg_id"].values[i]) not in used] or list(pool)
            i = int(rng.choice(pool))
            r = meta.iloc[i]
            ti = token_info(r)
            used.add(ti["ecg_id"])
            rows.append(dict(fam=f, group=g, proto=-1, statement="", rank=np.nan, influence=np.nan,
                             influence_share=np.nan, n_support=0, group_size=int(G.group_size.iloc[0]),
                             targets=G.targets.iloc[0], src_ecg=ti["ecg_id"], src_label=ti["label"],
                             src_leads=ti["leads"], src_win=ti["win"], src_cos=np.nan, src_has_statement=False,
                             src_span=token_span(r, f, ti["win"]), src_group=ti["group"], control=True))
    print(f"curation: {len(rows)} blind controls ({frac:.0%} of the items per group, from the normal groups)")
    return pd.concat([D, pd.DataFrame(rows)], ignore_index=True)


def run_curation(X):
    args = X.args
    assert args.split == "val", ("--curation selects the prototypes on the validation ECGs: pass --split val "
                                 "(the test ECGs stay untouched for the before/after comparison)")
    D, n = curation_influence(X)
    assert len(D), "no prototype with a positive influence"
    D = atlas_source(X, D)
    D = D[D.src_ecg.notna()].reset_index(drop=True)
    D = curation_controls(X, D)
    D["src_seg"] = [f"{int(e)}|{list(l)}|{tuple(w)}" for e, l, w in zip(D.src_ecg, D.src_leads, D.src_win)]
    U = D.drop_duplicates(["fam", "group", "src_seg"])                         # one item per shown segment
    rng = np.random.default_rng(args.atlas_seed)                               # shuffled within each group
    U = pd.concat([G.iloc[rng.permutation(len(G))] for _, G in U.groupby(["fam", "group"], sort=False)],
                  ignore_index=True)
    U["item"] = [f"{args.curation_prefix}{k + 1:03d}" for k in range(len(U))]   # one letter per rating PDF
    D = D.merge(U[["fam", "group", "src_seg", "item"]], on=["fam", "group", "src_seg"], how="left")
    D = D.sort_values(["item", "rank"], kind="stable").reset_index(drop=True)
    D.insert(0, "item", D.pop("item"))
    D["protos_on_item"] = D.groupby("item")["proto"].transform("size")         # prototypes that share this rating
    D["model"] = os.environ.get("PG_E2E_TAG", "").strip() or f"decoupled:{args.variant}"
    D["n_ecgs"] = n
    odir = X.odir / "curation"
    odir.mkdir(parents=True, exist_ok=True)
    kf = "".join(f"_{p.strip().replace('=', '')}" for p in args.curation_k_fam.split(",") if p.strip())
    kf += f"_ctrl{round(100 * args.curation_controls)}" if args.curation_controls > 0 else ""
    write_curation(X, D, odir, f"{args.split}_k{args.curation_k}{kf}")
    if args.curation_typical:
        write_typical(X, D, odir, f"{args.split}_k{args.curation_k}{kf}")


# =========================================================
# MAIN
# =========================================================
class Ctx:
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="71", choices=["71", "super"])
    ap.add_argument("--variant", default="all_full")
    ap.add_argument("--mode", "--modes", dest="mode", default="full")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--ecg_id", default="", help="comma list of ecg_ids of the split")
    ap.add_argument("--pick", default="", help="comma list: explain --n ECGs per statement that carry it (true label)")
    ap.add_argument("--rank", action="store_true",
                    help="with --pick: take the best-scored explanations instead of random ECGs (see rank_candidates)")
    ap.add_argument("--pure", action="store_true", help="with --pick: only ECGs whose single true label is the pick")
    ap.add_argument("--clean", action="store_true", help="with --pick: only ECGs where the pick is the ONLY prediction")
    ap.add_argument("--include_missed", action="store_true",
                    help="with --pick: every ECG with the true label, also those the model misses")
    ap.add_argument("--pool", type=int, default=40, help="--rank: most confident candidates that are scored")
    ap.add_argument("--n", type=int, default=3, help="ECGs to explain when no --ecg_id is given")
    ap.add_argument("--statements", default="", help="explain these statements instead of the predicted ones")
    ap.add_argument("--max_statements", type=int, default=4)
    ap.add_argument("--top", type=int, default=6, help="supporting prototypes shown per statement")
    ap.add_argument("--per_family", type=int, default=0,
                    help="figure: top-K supporting prototypes of EACH family, one column per family (0 = global --top)")
    ap.add_argument("--panel_mode", default="prototypes", choices=["prototypes", "segments"],
                    help="--per_family panels: the most contributing prototypes (each at its strongest segment), or "
                         "the most contributing segments of this ECG (each with its strongest prototype)")
    ap.add_argument("--min_family_share", type=float, default=0.10,
                    help="figure: warn on panels whose family's net evidence is below this share of the total")
    ap.add_argument("--hide_groups", default="",
                    help="--per_family figure: comma list of prototype groups not chosen for panels, e.g. "
                         "uncertain,unknown (their share of the supporting evidence is saved in the json as hidden_total)")
    ap.add_argument("--same_group", action="store_true",
                    help="figure/json: nearest training token must carry the prototype's predicate group (weak label)")
    ap.add_argument("--same_lead", action="store_true",
                    help="figure/json: nearest training token from the same lead as this ECG's matching token")
    ap.add_argument("--criteria", action="store_true",
                    help="figure: which labeling functions voted on the shown segments (this ECG and the training segment)")
    ap.add_argument("--min_cos", type=float, default=0.20,
                    help="figure: warn on panels whose matching token has a cosine below this (negative: 'dissimilar')")
    ap.add_argument("--n_exemplars", type=int, default=3, help="nearest training tokens per prototype (json)")
    ap.add_argument("--steps", type=int, default=32, help="integrated-gradients steps")
    ap.add_argument("--chunk", type=int, default=8, help="steps / deletion variants per forward pass")
    ap.add_argument("--deletion", action="store_true", help="deletion test + coverage instead of explanations")
    ap.add_argument("--n_del", type=int, default=200, help="records for --deletion")
    ap.add_argument("--ks", default="1,5,10,20")
    ap.add_argument("--n_random", type=int, default=3)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument("--fig_format", default="png", choices=["png", "pdf"],
                    help="file format of the per-statement explanation figures (pdf: vector, for the paper)")
    ap.add_argument("--curation", action="store_true",
                    help="curation sheet: the --curation_k most influential prototypes of every predicate group with "
                         "target statements (influence on --split val), for the experts to cross out")
    ap.add_argument("--curation_k", type=int, default=20, help="--curation: prototypes per predicate group")
    ap.add_argument("--curation_max_records", type=int, default=0,
                    help="--curation: only the first N ECGs for the influence (0 = all; for a quick test)")
    ap.add_argument("--curation_k_fam", default="",
                    help="--curation: K per family instead of --curation_k, e.g. st=40 (the file name gets _st40)")
    ap.add_argument("--curation_typical", action="store_true",
                    help="--curation: also curation_typical_<tag>.pdf, one page per family with the rank-1 prototype "
                         "of each predicate group (not for the raters: the item numbers are printed in the log)")
    ap.add_argument("--curation_controls", type=float, default=0.0,
                    help="--curation: blind controls, this fraction of the items per group (e.g. 0.1): real segments "
                         "of the family's normal group, shuffled in, marked only in the key (file name gets _ctrl10)")
    ap.add_argument("--curation_recompute", action="store_true",
                    help="--curation: compute the influence again instead of reading curation_influence_<split>.npz")
    ap.add_argument("--curation_prefix", default="C",
                    help="--curation: letter of the item numbers, one per rating PDF (e.g. A and B), so that the "
                         "ratings of two PDFs cannot be mixed up")
    ap.add_argument("--overview", action="store_true",
                    help="also ecg<id>_<statement>_overview.<fig_format>: the pipeline overview for the paper, one row "
                         "per family (ECG lead, weak labels q, embedder input, embedding space, best named prototype, "
                         "evidence) and the logit decomposition; per family the named group (not in --hide_groups) "
                         "with the largest evidence and its strongest prototype")
    ap.add_argument("--save_attr", action="store_true",
                    help="also save every prototype's and token's attribution per statement (ecg<id>_attr.npz)")
    ap.add_argument("--atlas", action="store_true",
                    help="prototype atlas for the physician rating: one PDF page per (statement, family)")
    ap.add_argument("--atlas_pairs", default="all", choices=["all", "targets"],
                    help="--atlas: every (statement, family) with prototypes, or the 33 a-priori target pairs only")
    ap.add_argument("--atlas_k", type=int, default=1,
                    help="--atlas: prototypes per (statement, family): the k most often best-matching ones")
    ap.add_argument("--atlas_nontarget", type=int, default=0,
                    help="--atlas_pairs targets: add this many random non-target pairs (best prototype) as reference")
    ap.add_argument("--atlas_controls", type=int, default=0,
                    help="--atlas_pairs targets: this many blind controls (a non-target prototype shown under a wrong "
                         "target statement of its family)")
    ap.add_argument("--atlas_q2", default="blind", choices=["blind", "confirm"],
                    help="--atlas question 2 on the weak label: blind (which predicate does the segment show?) or "
                         "confirm (the labelling said <predicate>: agree?)")
    ap.add_argument("--atlas_extra", default="",
                    help="--atlas: another model's atlas_key_*.csv (e.g. the decoupled model's); also writes "
                         "atlas_<tag>_mixed.pdf = these pages + its target pages (best prototype each), shuffled")
    ap.add_argument("--atlas_order", default="shuffle", choices=["shuffle", "statement"])
    ap.add_argument("--atlas_seed", type=int, default=0, help="--atlas: page order and controls")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="use the _smoke checkpoint tree")
    ap.add_argument("--skip_fresh_check", action="store_true")
    args = ap.parse_args()
    assert args.variant in AC.VARIANTS, f"unknown variant {args.variant}"

    X = Ctx()
    X.args, X.task = args, args.task
    X.dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    X.C, X.classes = task_module(args.task)
    X.model, X.ck, X.odir, fams, X.pinfo = load_model(X.C, args, X.classes, X.dev)
    X.label_map = X.C.load_labels()
    X.thr, X.thr_note = get_thresholds(X.C, X.model, X.odir, args, X.label_map, fams, X.dev, len(X.classes))
    print(f"thresholds: {X.thr_note}")
    X.data = X.C.load_split(args.mode, args.split, fams, args.skip_fresh_check)
    X.recs = X.C.select_records(X.data, X.label_map, args.split, fams, "all")
    for f in fams:
        assert X.data[f]["emb"].shape[1] == X.ck["emb_dims"][f], f"{f}: embedding dim differs from training"
    X.stores, X.sigs = {}, (None if args.no_plot or args.deletion else Signals())

    if args.deletion:
        run_deletion(X)
        return
    if args.atlas:
        run_atlas(X)
        return
    if args.curation:
        run_curation(X)
        return
    rng = np.random.default_rng(args.sample_seed)
    rset = set(X.recs)
    picks = [s.strip() for s in args.pick.split(",") if s.strip()]
    if args.ecg_id:
        ids = [int(s) for s in args.ecg_id.split(",") if s.strip()]
        bad = [i for i in ids if i not in rset]
        assert not bad, f"not in the {args.split} records (fold {sorted(AC.SPLIT_FOLDS[args.split])}, >= 1 label): {bad}"
        must = [X.classes.index(s) for s in picks]
        for rec in ids:
            explain(X, int(rec), must)
        return
    P = X.C.predict(X.model, X.C.make_loader(X.recs, X.data, fams, X.label_map, batch_size=64), X.dev)
    pred = P["final"] >= X.thr
    if not picks:
        cand = [r for r, pp in zip(X.recs, pred) if pp.any()]
        assert cand, "no candidate ECG"
        for rec in sorted(rng.choice(cand, size=min(args.n, len(cand)), replace=False).tolist()):
            explain(X, int(rec))
        return
    Y = {r: yy for r, yy in zip(X.recs, P["y"])}
    prob_all = {r: pp for r, pp in zip(X.recs, P["final"])}
    for s in picks:
        assert s in X.classes, f"--pick {s}: not one of {X.classes}"
        c = X.classes.index(s)
        if args.include_missed:
            cand, note = [r for r in X.recs if Y[r][c] > 0], "true label (predicted or missed)"
        else:
            cand = [r for r, pp in zip(X.recs, pred) if Y[r][c] > 0 and pp[c]]
            note = "true AND predicted"
        if not cand:
            cand = [r for r in X.recs if Y[r][c] > 0]
            note = "true (none of them predicted)"
        if args.pure:
            only = [r for r in cand if (Y[r] > 0).sum() == 1]
            if only:
                cand, note = only, note + ", single true label"
            else:
                print(f"--pure: no {s} ECG with a single true label -> keeping multi-label ones")
        if args.clean:
            P_of = {r: pp for r, pp in zip(X.recs, pred)}
            only = [r for r in cand if P_of[r][c] and P_of[r].sum() == 1]
            if only:
                cand, note = only, note + ", only prediction"
            else:
                print(f"--clean: no {s} ECG where {s} is the only prediction -> keeping the others")
        print(f"\n--pick {s}: {len(cand)} {args.split} ECGs {note}")
        assert cand, "no candidate ECG"
        if args.rank:
            D = rank_candidates(X, c, cand, {r: float(prob_all[r][c]) for r in cand})
            odir = X.odir / "explanations"
            odir.mkdir(parents=True, exist_ok=True)
            D.to_csv(odir / f"rank_{safe(s)}_{args.split}.csv", index=False)
            print(f"best-scored {s} explanations (top 8 of {len(D)}; all in explanations/rank_{safe(s)}_{args.split}.csv):")
            print(D.head(8).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
            ids = D.ecg_id.head(args.n).tolist()
        else:
            ids = sorted(rng.choice(cand, size=min(args.n, len(cand)), replace=False).tolist())
        for rec in ids:
            explain(X, int(rec), [c])


if __name__ == "__main__":
    main()