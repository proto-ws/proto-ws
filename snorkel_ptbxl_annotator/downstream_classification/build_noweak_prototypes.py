"""
build_noweak_prototypes.py -- prototypes WITHOUT any weak label, for mode "noweak"
(label-free embeddings, no predicate group, and no prototype count or statement list taken from the groups).

Run from downstream_classification/ (next to ablation_common.py), on the CPU, AFTER the ST and PR/AV noweak
stores exist (train_*_embedder --modes noweak, build_*_vector_store --modes noweak, val/test --modes noweak):
    python build_noweak_prototypes.py                  # all four families, both tasks
    python build_noweak_prototypes.py --families st,prav
    python build_noweak_prototypes.py --tasks 71 --record_key patient_id     # ICBEB windows (see below)
--tasks 71: only the 71-statement prototypes (the 5-superclass budget file is then not needed).
--record_key: what counts as one record in the neighbour rule (not the anchor's record, one neighbour per record)
and in the pool size (>= MIN_SAMPLES records). ecg_id (default) = as before; patient_id = the recording of an
ICBEB window, so that overlapping windows of one recording count once. Labels stay per ecg_id.

Embeddings (STORE below):
  * ST, PR/AV: their own label-free noweak store (<family store>/noweak/). Their no_mask embedders saw the weak
    labels through data selection (ST: up/down/none episodes only) and sampling (ST stratified, PR/AV weighted).
  * QRS, AXV:  the no_mask store -- those no_mask embedders are already label-free (loss and sampling).
Keys (which pools get prototypes) -- the rule of your hierarchical builders with the group loop removed:
  * 71 statements: a diagnostic statement -> its own superclass, any other statement -> each of the 5
    superclasses; a key needs >= MIN_SAMPLES ECGs with the statement and the superclass and >= MIN_SAMPLES valid
    tokens. The grouped files only kept keys whose PREDICATE-GROUP pools were large enough, so their statement
    list depended on the weak labels (e.g. PACE had no QRS prototype, AXV covered 16 of 71 statements).
  * 5 superclasses: one pool per superclass (as before).
Budget: the family's TOTAL number of prototypes is that of the grouped no_mask file (capacity matched; one number
per family and task). It is spread evenly over the keys; what a small pool cannot use (too few distinct
neighbourhoods) is handed on to the keys that filled their share and those are rebuilt (at most PASSES rounds).
Construction unchanged (your builders: density anchors, mean of the top-10 neighbours above a similarity
threshold, one neighbour per ECG, dedup 0.95, closer anchors 0.85 / 0.92 allowed if a pool cannot fill its
budget): 71-class neighbours inside the pool (threshold 0.3), 5-class in the whole store (0.5; 0.3 for AXV).
Token validity is the model's own (e.g. failed PR/AV extractions are never tokens) -- not a predicate.
Every key has its own random generator (seed = SEED, key number), so the result does not depend on the order.

Writes into the store folder of the embeddings it used (the grouped files are never touched):
    <family store>/<noweak | no_mask>/<name>_prototypes_hierarchical_noweak.npz      (71 statements)
    <family store>/<noweak | no_mask>/<name>_prototypes_superclass_noweak.npz        (5 superclasses)
"""
import argparse, ast, json, time
import numpy as np
import pandas as pd
import faiss

import ablation_common as AC
import ablation_common_super as ACS

SEED, MIN_SAMPLES = 42, 10
HIER_SIM, HIER_KNN_MAX = 0.3, 4000
SUPER_SIM = {"qrs": 0.5, "st": 0.5, "prav": 0.5, "axv": 0.3}
SUPER_KNN_MAX = 40
TOP_K, DEDUP = 10, 0.95
ANCHOR_PASSES = (0.75, 0.85, 0.92)   # anchor spacing: your builders' 0.75 first; if a pool cannot fill its budget
                                     # (one pool now holds what several groups held), closer anchors are allowed.
                                     # The dedup at 0.95 stays, so no near-duplicate prototype is ever added.
SUPERCLASSES = ["MI", "STTC", "NORM", "CD", "HYP"]
PASSES = 8                           # budget hand-over rounds (see the header)

# store folder of the label-free embeddings per family (see the header)
STORE = {"qrs": "no_mask", "st": "noweak", "prav": "noweak", "axv": "no_mask"}


def in_store(path, f):
    """the same file name in the family's label-free store folder: <vector store>/<STORE[f]>/<file>"""
    return path.parent.parent / STORE[f] / path.name


# =========================================================
# LABELS
# =========================================================
def load_label_sets():
    db = pd.read_csv(AC.ROOT / "ptbxl/ptbxl_database.csv")
    scp = pd.read_csv(AC.ROOT / "ptbxl/scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    to_super = dict(zip(scp.index, scp["diagnostic_class"]))
    codes_of = {int(e): set(ast.literal_eval(c)) for e, c in zip(db.ecg_id, db.scp_codes)}
    supers_of = {e: {to_super[c] for c in cs if c in to_super} for e, cs in codes_of.items()}
    rec_of = {int(e): r for e, r in zip(db.ecg_id, db[RECORD_KEY])}      # ecg_id -> record (--record_key)
    return codes_of, supers_of, rec_of


def diagnostic_superclass():
    """{diagnostic statement: its superclass} from scp_statements.csv (as subclass_to_superclasses in your builders)"""
    scp = pd.read_csv(AC.ROOT / "ptbxl/scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]
    return dict(zip(scp.index, scp["diagnostic_class"]))


# =========================================================
# PROTOTYPE CONSTRUCTION (your builders, one pool per key, budget = target)
# =========================================================
def density_anchors(vecs, target, rng, spacing, exclude=()):
    """local indices of up to 2*target diverse high-density anchors (densest first)."""
    n = len(vecs)
    loc = rng.choice(n, size=min(n, max(256, 8 * target)), replace=False)
    if len(exclude):
        loc = np.setdiff1d(loc, np.asarray(list(exclude)))
        if len(loc) < 2:
            return []
    sub = vecs[loc]
    sims = sub @ sub.T
    np.fill_diagonal(sims, -1.0)
    density = np.percentile(sims, 97, axis=1)
    anchors, avecs = [], np.zeros((0, vecs.shape[1]), dtype=np.float32)
    for i in np.argsort(-density):
        v = vecs[loc[i]]
        if len(anchors) == 0 or float((avecs @ v).max()) < spacing:
            anchors.append(int(loc[i]))
            avecs = np.vstack([avecs, v[None]])
        if len(anchors) >= 2 * target:
            break
    return anchors


def finish(cands, target, out=None):
    """dedup (densest anchors first, also against `out`) and keep at most `target` prototypes."""
    out = [] if out is None else out
    for p, info in cands:
        if out and max(float(p @ q) for q, _ in out) >= DEDUP:
            continue
        out.append((p, info))
        if len(out) >= target:
            break
    return out


def build_hierarchical(emb, ecg, rows, target, rng, rec=None):
    """71-class builder: neighbours searched INSIDE the pool (one per ECG, not the anchor's ECG; ECG = rec if given)."""
    n = len(rows)
    if n < MIN_SAMPLES or target <= 0:
        return []
    vecs = emb[rows]
    k_nn = min(HIER_KNN_MAX, max(15, int(0.1 * n)))
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    out, used = [], set()
    for spacing in ANCHOR_PASSES:
        anchors = density_anchors(vecs, target, rng, spacing, used)
        used.update(anchors)
        if anchors:
            out = finish(hier_candidates(vecs, rows, ecg, anchors, index, n, k_nn, rec), target, out)
        if len(out) >= target:
            break
    return out


def hier_candidates(vecs, rows, ecg, anchors, index, n, k_nn, rec=None):
    rk = ecg if rec is None else rec                       # what counts as one record (--record_key)
    D, I = index.search(vecs[anchors], min(n, k_nn + 100))
    cands = []
    for a, d_row, i_row in zip(anchors, D, I):
        a_ecg, a_rec, neigh, seen = ecg[rows[a]], rk[rows[a]], [], set()
        for li in i_row:
            if li < 0:
                continue
            e = rk[rows[li]]
            if e == a_rec or e in seen:
                continue
            neigh.append(li)
            seen.add(e)
            if len(neigh) >= k_nn:
                break
        if len(neigh) < MIN_SAMPLES:
            continue
        neigh = np.asarray(neigh)
        s = vecs[neigh] @ vecs[a]
        keep = s > HIER_SIM
        if keep.sum() < MIN_SAMPLES:
            continue
        neigh, s = neigh[keep], s[keep]
        top = np.argsort(-s)[:TOP_K]
        p = vecs[neigh[top]].mean(axis=0)
        p /= np.linalg.norm(p) + 1e-8
        cands.append((p.astype(np.float32), dict(
            anchor_index=int(rows[a]), anchor_ecg_id=int(a_ecg), num_neighbors=int(len(neigh)),
            neighbor_indices=[int(rows[x]) for x in neigh[:50]], mean_sim=float(s.mean()),
            topk_sim=float(s[top].mean()))))
    return cands


def build_superclass(emb, ecg, rows, target, index_all, sim_thr, rng, rec=None):
    """5-class builder: neighbours searched in the WHOLE store (as in your superclass builder)."""
    n = len(rows)
    if n < MIN_SAMPLES or target <= 0:
        return []
    k_nn = min(SUPER_KNN_MAX, max(15, int(0.1 * n)))
    vecs = emb[rows]
    out, used = [], set()
    for spacing in ANCHOR_PASSES:
        loc = density_anchors(vecs, target, rng, spacing, used)
        used.update(loc)
        if loc:
            anchors = [int(rows[a]) for a in loc]
            out = finish(super_candidates(emb, ecg, anchors, index_all, k_nn, sim_thr, rec), target, out)
        if len(out) >= target:
            break
    return out


def super_candidates(emb, ecg, anchors, index_all, k_nn, sim_thr, rec=None):
    rk = ecg if rec is None else rec                       # what counts as one record (--record_key)
    D, I = index_all.search(emb[anchors], k_nn)
    cands = []
    for a, i_row in zip(anchors, I):
        neigh = i_row[i_row >= 0]
        neigh = neigh[rk[neigh] != rk[a]]
        if len(neigh) < MIN_SAMPLES:
            continue
        s = emb[neigh] @ emb[a]
        keep = s > sim_thr
        if keep.sum() < MIN_SAMPLES:
            continue
        neigh, s = neigh[keep], s[keep]
        top = np.argsort(-s)[:TOP_K]
        p = emb[neigh[top]].mean(axis=0)
        p /= np.linalg.norm(p) + 1e-8
        cands.append((p.astype(np.float32), dict(
            anchor_index=int(a), anchor_ecg_id=int(ecg[a]), num_neighbors=int(len(neigh)),
            neighbor_indices=[int(x) for x in neigh[:50]], mean_sim=float(s.mean()), topk_sim=float(s[top].mean()))))
    return cands


# =========================================================
# MAIN
# =========================================================
def grouped_budget(path, key_fields):
    """{key: number of prototypes} of the grouped no_mask file (the budget this control must match) and the number
    of its prototypes that are near-duplicates (cos >= DEDUP) of another prototype of the same key (other group)."""
    z = np.load(path, allow_pickle=True)
    meta = json.loads(z["metadata"].item())
    P = np.asarray(z["prototypes"], dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
    keys = [tuple(m.get(k, "ALL") for k in key_fields) for m in meta]
    n_dup = 0
    for key in set(keys):
        idx = [i for i, k in enumerate(keys) if k == key]
        kept = []
        for i in idx:                                       # greedy: how many would the 0.95 dedup remove
            if kept and float((P[kept] @ P[i]).max()) >= DEDUP:
                n_dup += 1
            else:
                kept.append(i)
    return pd.Series(keys).value_counts().to_dict(), n_dup


def save(path, items, level):
    meta = [dict(prototype_id=i, **key, group="ALL", level=level, **info) for i, (key, (p, info)) in enumerate(items)]
    np.savez(path, prototypes=np.stack([p for _, (p, _) in items]).astype(np.float32), metadata=json.dumps(meta))


def keys_71(codes_of, supers_of, to_super, ecg, valid, rec_of=None):
    """[((statement, superclass), token rows)] -- your hierarchical builders' key rule without the group loop."""
    keys = []
    for sub in AC.SUBCLASSES:
        ecg_sub = [e for e, cs in codes_of.items() if sub in cs]
        for sup in ([to_super[sub]] if sub in to_super else SUPERCLASSES):     # fallback as in your builders
            ids = np.asarray([e for e in ecg_sub if sup in supers_of[e]], dtype=np.int64)
            if len(ids if rec_of is None else {rec_of[int(e)] for e in ids}) < MIN_SAMPLES:   # records
                continue
            rows = np.flatnonzero(np.isin(ecg, ids) & valid)
            if len(rows) >= MIN_SAMPLES:
                keys.append(((sub, sup), rows))
    return keys


def fill_budget(keys, total, build):
    """Spread `total` prototypes evenly over the keys; hand what short keys could not use on to the keys that
    filled their share (rebuilt with the larger target). build(rows, target, rng) -> list of (prototype, info)."""
    n = len(keys)
    target = np.full(n, total // n, dtype=int)
    target[: total % n] += 1
    built, todo = [None] * n, list(range(n))
    for p in range(PASSES):
        for i in todo:
            built[i] = build(keys[i][1], int(target[i]), np.random.default_rng([SEED, i]))
        got = np.array([len(b) for b in built])
        left = int(total - got.sum())
        full = np.flatnonzero(got >= target)
        if left <= 0 or len(full) == 0:
            break
        add = np.zeros(n, dtype=int)
        add[full] = left // len(full)
        add[full[: left % len(full)]] += 1
        target = target + add
        todo = [int(i) for i in full if add[i] > 0]
    return built, got, p + 1


def run_family(f, codes_of, supers_of, to_super, rec_of):
    t0 = time.time()
    emb_p, meta_p = AC.family_paths(f, "no_mask", "train")
    emb_p, meta_p = in_store(emb_p, f), in_store(meta_p, f)          # ST / PR/AV -> their noweak store
    assert emb_p.exists(), f"{emb_p} missing -- build the {STORE[f]} store first (--modes {STORE[f]})"
    meta = pd.read_csv(meta_p)
    emb = np.load(emb_p).astype(np.float32)
    assert len(emb) == len(meta), f"{f}: {len(emb)} embeddings vs {len(meta)} metadata rows"
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    ecg = meta["record"].astype(str).str.split("_").str[0].astype(int).values
    rec = None if rec_of is None else np.array([rec_of[int(e)] for e in ecg])   # record of each token (--record_key)
    # token validity exactly as the model's (e.g. failed PR/AV extractions are never tokens) -- not a predicate
    valid = pd.Series(AC.assign_groups(f, meta)).map(AC.GROUP_MAP[f]).notna().values
    print(f"\n=== {f}: {len(emb):,} {STORE[f]} train tokens ({valid.mean():.1%} valid) <- {emb_p}")

    # ---------------- 71 statements: one pool per (statement, superclass) ----------------
    g_path = AC.proto_path(f, "no_mask")
    budget_g, n_dup = grouped_budget(g_path, ["subclass", "superclass"])
    total = int(sum(budget_g.values()))
    keys = keys_71(codes_of, supers_of, to_super, ecg, valid, rec_of)
    built, got, n_pass = fill_budget(keys, total, lambda rows, t, rng: build_hierarchical(emb, ecg, rows, t, rng, rec))
    items = [(dict(subclass=sub, superclass=sup), pb) for ((sub, sup), _), b in zip(keys, built) for pb in b]
    out = in_store(g_path, f).with_name(g_path.stem + "_noweak.npz")
    save(out, items, f)
    per_stmt = {}
    for ((sub, _), _), g in zip(keys, got):
        per_stmt[sub] = per_stmt.get(sub, 0) + int(g)
    st_new = {sub for sub, g in per_stmt.items() if g > 0}
    st_old = {sub for sub, _ in budget_g}
    print(f"  71-class: {len(keys)} keys, {len(st_new)} statements with prototypes (grouped file: {len(budget_g)} keys, "
          f"{len(st_old)} statements; new: {sorted(st_new - st_old)}; lost: {sorted(st_old - st_new)})")
    print(f"            {len(items)} prototypes of a budget of {total} (= grouped no_mask file, {n_dup} of them "
          f"near-duplicates across groups) | per key min/median/max {got.min()}/{int(np.median(got))}/{got.max()} | "
          f"{int((got == 0).sum())} keys without prototype | {n_pass} passes -> {out}")

    if "5" not in BUILD_TASKS:                  # --tasks 71: no 5-superclass prototypes (e.g. ICBEB)
        return

    # ---------------- 5 superclasses: one pool per superclass ----------------
    index_all = faiss.IndexFlatIP(emb.shape[1])
    index_all.add(emb)
    g_path = ACS.proto_path(f, "no_mask")
    budget_g, n_dup = grouped_budget(g_path, ["superclass"])
    total = int(sum(budget_g.values()))
    keys = []
    for sup in SUPERCLASSES:
        ids = np.fromiter((e for e, s in supers_of.items() if sup in s), dtype=np.int64)
        rows = np.flatnonzero(np.isin(ecg, ids) & valid)
        if len(rows) >= MIN_SAMPLES:
            keys.append(((sup,), rows))
    built, got, n_pass = fill_budget(
        keys, total, lambda rows, t, rng: build_superclass(emb, ecg, rows, t, index_all, SUPER_SIM[f], rng, rec))
    items = [(dict(superclass=sup), pb) for ((sup,), _), b in zip(keys, built) for pb in b]
    out = in_store(g_path, f).with_name(g_path.stem + "_noweak.npz")
    save(out, items, f)
    print(f"  5-class:  {len(keys)} keys | {len(items)} prototypes of a budget of {total} (= grouped no_mask file, "
          f"{n_dup} near-duplicates across groups) | per key {got.tolist()} | {n_pass} passes -> {out} | "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="qrs,st,prav,axv")
    ap.add_argument("--tasks", default="71,5", help="71 statements and/or 5 superclasses, e.g. --tasks 71")
    ap.add_argument("--record_key", default="ecg_id", choices=["ecg_id", "patient_id"],
                    help="one record in the neighbour rule and the pool size: ecg_id, or patient_id (ICBEB recording)")
    args = ap.parse_args()
    BUILD_TASKS = set(args.tasks.split(","))
    RECORD_KEY = args.record_key
    codes_of, supers_of, rec_of = load_label_sets()
    to_super = diagnostic_superclass()
    for f in [x.strip() for x in args.families.split(",")]:
        run_family(f, codes_of, supers_of, to_super, rec_of if RECORD_KEY != "ecg_id" else None)
    print("\ndone. Next: smoke-train  --modes noweak  (the model picks these files for mode noweak)")