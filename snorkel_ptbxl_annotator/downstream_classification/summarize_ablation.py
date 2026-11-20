"""
summarize_ablation.py -- collects every <variant>/<mode>/seed*/test_metrics.json into one table.
    python summarize_ablation.py [--split test] [--smoke] [--task 71|super|diag|form|rhythm|subdiag]
Writes <ABLATION_ROOT>/ablation_summary_<split>.csv and prints one table per mode.
It also checks that all variants were evaluated on EXACTLY the same records (same hash).
"""
import json, argparse, importlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from ablation_common import VARIANTS

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test"); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--task", default="71", choices=["71", "super", "diag", "form", "rhythm", "subdiag"],
                help="71 = all statements, super = superclass pipeline, diag/form/rhythm/subdiag = per-task models")
args = ap.parse_args()

C = importlib.import_module("ablation_common_super" if args.task == "super" else "ablation_common")
base = C.out_dir("all4_avg", "full", 42, args.smoke).parents[2]     # <root>[/_smoke] of this task
rows = []
for f in sorted(base.glob(f"*/*/seed*/{args.split}_metrics.json")):
    if not args.smoke and "_smoke" in f.parts:
        continue
    m = json.loads(f.read_text())
    flat = {k: v for k, v in m.items() if not isinstance(v, dict)}
    pz = f.parent / f"{args.split}_probs.npz"          # weighted (ProtoECGNet) + micro AUROC from the predictions
    if pz.exists():
        z = np.load(pz, allow_pickle=True)
        y, p = np.asarray(z["y"]) > 0, np.asarray(z["final"], dtype=float)
        ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
        flat["weighted_auroc"] = roc_auc_score(y[:, ok], p[:, ok], average="weighted")
        flat["micro_auroc"] = roc_auc_score(y[:, ok], p[:, ok], average="micro")
    for n, v in m.get("experts_macro_auroc", {}).items():
        flat[f"expert_{n}"] = v
    for n, v in m.get("router_mean_weights", {}).items():
        flat[f"w_{n}"] = v
    flat["families"] = "+".join(m["cfg"]["fams"]); flat["proto"] = m["cfg"]["proto"]
    flat["fusion"] = m["cfg"]["fusion"]; flat["router"] = m["cfg"]["router"]
    rows.append(flat)
assert rows, f"no {args.split}_metrics.json found under {base}"
df = pd.DataFrame(rows)

for mode, g in df.groupby("mode"):
    h = g.groupby("records_hash").variant.apply(list)
    if len(h) > 1:
        print(f"\n!! [{mode}] variants were NOT evaluated on the same records:")
        for hh, v in h.items():
            print("   ", hh[:8], v)
df.to_csv(base / f"ablation_summary_{args.split}.csv", index=False)
main = "macro_auroc_71" if args.task == "71" else "macro_auroc"
cols = (["variant", "families", "fusion", "router", "n_params", main, "weighted_auroc", "micro_auroc"]
        + (["macro_auroc_44", "macro_auroc_24", "macro_auroc_5", "macro_prauc_71", "fmax", "st_relevant_auroc",
            "diagnostic_auroc", "form_auroc", "rhythm_auroc"] if args.task == "71"
           else ["fmax"] if args.task == "super" else ["macro_prauc", "fmax", "n_classes", "n_records"]))
cols = [c for c in cols if c in df.columns]

order = {v: i for i, v in enumerate(VARIANTS)}
for mode, g in df.groupby("mode"):
    t = (g.groupby("variant")[[c for c in cols if c not in ("variant", "families", "fusion", "router")]].mean()
         .join(g.groupby("variant")[["families", "fusion", "router"]].first()).reset_index())
    t[f"{main}_sd"] = t.variant.map(g.groupby("variant")[main].std())
    t["seeds"] = t.variant.map(g.groupby("variant").seed.nunique())
    t = t.sort_values("variant", key=lambda s: s.map(order))
    print(f"\n===== {mode} ({args.split}) =====")
    print(t[cols + [f"{main}_sd", "seeds"]].round(4).to_string(index=False))
print(f"\nsaved {base / f'ablation_summary_{args.split}.csv'}")