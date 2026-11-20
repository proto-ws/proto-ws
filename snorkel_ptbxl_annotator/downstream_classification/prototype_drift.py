"""
prototype_drift.py -- are the trained prototypes still real training cases?

Per family of one trained model (best.pt), measured in the training store the model reads:
  sim_nn          cosine of each trained prototype to its nearest training token (mean; p10 = the worst 10 %)
  ge_0.9          share of prototypes whose nearest training token has cosine >= 0.9
  nn_class        share of prototypes whose nearest training token comes from an ECG that has the prototype's class
  class_base      the same share for a random training token (prevalence of the prototypes' classes): chance level
  nn_group        share whose nearest training token lies in the prototype's predicate group (grouped banks only)
  anchor_sim      cosine of the trained prototype to the token it was built around (if the bank records the anchor)
  anchor_in_k     share of prototypes whose anchor token is still among their k nearest training tokens
  distinct_nn     distinct nearest tokens / prototypes (1.0 = every prototype points to a case of its own)
relative closeness (scale-free, same definition for every model; predicate groups ignored):
  sim_cls         cosine of each prototype to its nearest token of an ECG with the prototype's class (mean)
  ref_cls         the same for real tokens of that class: cosine to their nearest token of the class from ANOTHER
                  ECG (beats of one ECG are near-duplicates), median over --ref_n random tokens per class
  rel_pct         median percentile of a prototype's sim_cls in the reference of its class
                  (0.5 = as close to a real case as a typical real case is to its nearest neighbour)
  rel_in          share of prototypes at least as close as the 10 % least close real cases (percentile >= 0.1)
decoupled models only (built bank and store share one embedding space; for an end-to-end model the bank was built
in the warm-up space, so these columns are left out):
  cos_mean / cos_min, nn1_same, overlap_k, overlap_k_records, sim_nn_built  -- trained vs. built prototype
The table is also written next to the checkpoint (prototype_drift.csv).

    python prototype_drift.py --variant all4_avg_linhead --mode full --seed 42            # decoupled, from downstream_classification/
    PG_E2E_TAG=v3_nounif_noaux python run_with_e2e_store.py --mode full --seed 42 prototype_drift.py   # end-to-end, from shared_embedder_full_ecg/
"""
import argparse
import json

import faiss
import numpy as np
import pandas as pd
import torch

import ablation_common as AC

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="all4_avg_linhead")
ap.add_argument("--mode", default=None, help="default: the end-to-end store's mode, else full")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--ref_n", type=int, default=500, help="real tokens per class for the relative-closeness reference")
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
E2E = getattr(AC, "E2E_STORE", None) is not None
args.mode = args.mode or getattr(AC, "E2E_MODE", None) or "full"


def unit(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    faiss.normalize_L2(x)
    return x


def relative_closeness(P, cls, E, tok_ecg, Yu, ref_n, seed=0):
    """per class c: s = cosine of each prototype of c to its nearest token of an ECG with c; reference = cosine of up
    to ref_n random tokens of c to their nearest token of c from another ECG; pct = percentile of s in it.
    Tokens without an embedding (zero rows) are left out."""
    rng = np.random.default_rng(seed)
    valid = np.abs(E).sum(1) > 0
    s, ref_med, pct = (np.full(len(P), np.nan) for _ in range(3))
    for c in np.unique(cls):
        idx = np.flatnonzero(valid & (Yu[tok_ecg, c] == 1))
        if len(np.unique(tok_ecg[idx])) < 2:
            continue
        sub = faiss.IndexFlatIP(E.shape[1])
        sub.add(E[idx])
        pi = np.flatnonzero(cls == c)
        s[pi] = sub.search(P[pi], 1)[0][:, 0]
        q = idx[rng.choice(len(idx), min(ref_n, len(idx)), replace=False)]
        kk = int(min(len(idx), np.bincount(tok_ecg[idx]).max() + 1))      # always reaches a token of another ECG
        sq, iq = sub.search(E[q], kk)
        other = tok_ecg[idx[iq]] != tok_ecg[q][:, None]
        has = other.any(1)
        ref = np.sort(sq[np.arange(len(q)), other.argmax(1)][has])
        ref_med[pi] = np.median(ref)
        pct[pi] = np.searchsorted(ref, s[pi], side="right") / len(ref)
    ok = ~np.isnan(pct)
    return dict(sim_cls=np.nanmean(s), ref_cls=np.nanmean(ref_med),
                rel_pct=np.median(pct[ok]) if ok.any() else np.nan,
                rel_in=(pct[ok] >= 0.1).mean() if ok.any() else np.nan)


odir = AC.out_dir(args.variant, args.mode, args.seed, args.smoke)
ck = torch.load(odir / "best.pt", map_location="cpu", weights_only=False)
sd = ck["state_dict"]
labels = AC.load_labels()
print(f"{args.variant} | {args.mode} | seed {args.seed} | {AC.task_banner()} | best epoch {ck.get('epoch')} | k = {args.k}"
      + (f" | end-to-end store {AC.E2E_STORE}" if E2E else ""))

rows = []
for f in AC.FAMS:
    key = f"protos.{f}.proto.prototypes"
    if key not in sd:
        continue
    P1 = unit(sd[key].float().numpy())                                     # trained
    bank = AC.load_prototypes(f, args.mode)                                 # built (the bank the model started from)
    P0 = unit(bank["prototypes"])
    pm = json.loads(bank["metadata"])
    assert len(P0) == len(P1) == len(pm), f"{f}: {P0.shape} / {P1.shape} / {len(pm)} metadata"

    d = AC.load_family(f, args.mode, "train", with_emb=True)
    E = unit(d["emb"].numpy())
    meta = d["meta"]
    index = faiss.IndexFlatIP(E.shape[1])
    index.add(E)
    s1, i1 = index.search(P1, args.k)
    nn = i1[:, 0]

    # class of each prototype vs. the labels of the ECG its nearest token comes from
    cls = np.array([AC.SUBCLASSES.index(m["subclass"]) for m in pm])
    ue, inv, cnt = np.unique(meta["ecg_id"].to_numpy(), return_inverse=True, return_counts=True)
    Yu = np.array([labels.get(int(e), [0] * AC.NUM_CLASSES) for e in ue], dtype=np.int8)   # ECGs x classes
    nn_class = Yu[inv[nn], cls].mean()
    class_base = ((Yu.T.astype(np.float64) @ cnt) / cnt.sum())[cls].mean()            # token-level prevalence

    row = dict(family=f, n_proto=len(P1), store=len(E),
               sim_nn=s1[:, 0].mean(), sim_nn_p10=np.quantile(s1[:, 0], 0.10), ge_09=(s1[:, 0] >= 0.9).mean(),
               nn_class=nn_class, class_base=class_base)
    row.update(relative_closeness(P1, cls, E, inv, Yu, args.ref_n))

    grp = np.array([m.get("group", "ALL") for m in pm], dtype=object)
    if (grp != "ALL").any():
        g = grp != "ALL"
        row["nn_group"] = (meta["group"].to_numpy()[nn[g]] == grp[g]).mean()

    anchors = np.array([m.get("anchor_index", -1) for m in pm], dtype=np.int64)
    if (anchors >= 0).all():
        row["anchor_sim"] = (P1 * E[anchors]).sum(1).mean()
        row["anchor_in_k"] = np.mean([a in r for a, r in zip(anchors, i1)])
    row["distinct_nn"] = len(np.unique(nn)) / len(nn)

    if not E2E:
        s0, i0 = index.search(P0, args.k)
        rec = meta["record"].to_numpy() if "record" in meta.columns else None
        cos = (P0 * P1).sum(1)
        row.update(cos_mean=cos.mean(), cos_min=cos.min(), nn1_same=(i0[:, 0] == nn).mean(),
                   overlap_k=np.mean([len(set(a) & set(b)) for a, b in zip(i0, i1)]) / args.k,
                   overlap_k_records=(np.mean([len(set(rec[a]) & set(rec[b])) / len(set(rec[a]))
                                               for a, b in zip(i0, i1)]) if rec is not None else np.nan),
                   sim_nn_built=s0[:, 0].mean())
    rows.append(row)
    print(f"  {f} done")

out = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print(out.round(4).to_string(index=False))
out.to_csv(odir / "prototype_drift.csv", index=False)
print(f"saved -> {odir / 'prototype_drift.csv'}")