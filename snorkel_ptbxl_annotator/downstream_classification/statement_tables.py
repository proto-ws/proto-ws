"""
statement_tables.py -- appendix tables: per-statement test AUROC of the six task models, one table per task.

For every task (all, diag, subdiag, super, form, rhythm): one row per statement of the task,
  first the target statements, grouped by family (QRS -> ST -> PR/AV -> AXV), then the other statements,
  each group sorted by the number of test positives (n);
  columns: n | ours | no weak labels  (mean over the seeds, from test_per_class.csv)
           + ProtoECGNet (task all, its reported per-statement AUROCs, compare_protoecgnet.py)
           + xresnet1d101 (task diag, --blackbox CSV with Strodthoff et al. Fig. 5)
A sub-diagnostic class counts as a target of a family if all of its statements are targets of that family
(e.g. _AVB = 1AVB, 2AVB, 3AVB -> PR/AV). Long tables are printed as two halves side by side,
scaled down only if wider than the text (needs \\usepackage{adjustbox}).

Run from downstream_classification/:
    python statement_tables.py --blackbox strodthoff_fig5_xresnet1d101.csv
Writes statement_tables.tex (into --out_dir, default: the ablation folder).
"""
import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(os.environ.get("PROTO_ROOT", "."), "snorkel_ptbxl_annotator/outputs")
TASKS = [("all", "statements"), ("diag", "statements"), ("subdiag", "classes"),
         ("super", "classes"), ("form", "statements"), ("rhythm", "statements")]
FAMS = ["QRS", "ST", "PR/AV", "AXV"]
TARGETS = {
    "QRS":   ["CRBBB", "IRBBB", "CLBBB", "ILBBB", "IVCD"],
    "ST":    ["ISC_", "ISCAL", "ISCAS", "ISCIN", "ISCIL", "ISCLA", "ISCAN", "INJAS", "INJAL", "INJIL",
              "INJIN", "INJLA", "STD_", "STE_", "NST_", "DIG"],
    "PR/AV": ["1AVB", "2AVB", "3AVB", "LPR", "WPW"],
    "AXV":   ["LAFB", "LPFB", "RVH", "LVH", "VCLVH", "HVOLT", "LVOLT"],
}
SUBDIAG = {"_AVB": ["1AVB", "2AVB", "3AVB"], "AVB": ["1AVB", "2AVB", "3AVB"], "LAFB/LPFB": ["LAFB", "LPFB"],
           "ISCA": ["ISCAL", "ISCAS", "ISCLA", "ISCAN"], "ISCI": ["ISCIN", "ISCIL"]}
FAM_OF = {c: f for f, cs in TARGETS.items() for c in cs}

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="all4_avg_linhead")
ap.add_argument("--seeds", default="42,43,44")
ap.add_argument("--blackbox", default="", help="CSV statement,auroc (Strodthoff et al. Fig. 5) for the diag table")
ap.add_argument("--split_above", type=int, default=24, help="tables with more rows are printed in two halves")
ap.add_argument("--out_dir", default=str(OUT / "ablation"))
args = ap.parse_args()
seeds = [int(s) for s in args.seeds.split(",")]


def read_json(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def task_of(d, M):
    if "ablation_superclass" in str(d):
        return "super"
    t = M.get("task") or read_json(d / "config.json").get("task")
    return {"superclass": "super", "71": "all", None: "all"}.get(t, t)


INDEX = {}
for f in OUT.glob("ablation*/**/test_per_class.csv"):
    d = f.parent
    if "_smoke" in str(d):
        continue
    M = read_json(d / "test_metrics.json")
    v, m = M.get("variant", d.parent.parent.name), M.get("mode", d.parent.name)
    s = int(M.get("seed", d.name.replace("seed", "")))
    if v == args.variant and s in seeds:
        INDEX.setdefault((task_of(d, M), m), []).append(f)


def ours(task, mode):
    files = INDEX.get((task, mode), [])
    if not files:
        return None, None, 0
    pcs = [pd.read_csv(f) for f in files]
    name = "subclass" if "subclass" in pcs[0].columns else pcs[0].columns[0]
    auc = pd.concat([p.set_index(name)["auroc"] for p in pcs], axis=1).mean(axis=1)
    return auc, pcs[0].set_index(name)["support"], len(files)


def family(c):
    if c in FAM_OF:
        return FAM_OF[c]
    members = SUBDIAG.get(c)
    if members and len({FAM_OF.get(x) for x in members}) == 1 and FAM_OF.get(members[0]):
        return FAM_OF[members[0]]
    return None


def protoecgnet():
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        from compare_protoecgnet import protoecgnet_table
    finally:
        sys.argv = argv
    return protoecgnet_table()["pe"]


def tex_name(c):
    return str(c).replace("_", r"\_").replace("&", r"\&")


def fmt(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f".{int(round(x * 1000)):03d}" if x < 1 else "1.00"


def head_cell(c):
    words = c.split()
    c = rf"\shortstack{{{words[0]} {words[1]}\\{' '.join(words[2:])}}}" if len(words) > 2 else c
    return rf"\textbf{{{c}}}"


def tabular(rows, cols, with_fam):
    first = [r"\textbf{Statement}"] + ([r"\textbf{Fam.}"] if with_fam else []) + [r"\textbf{$n$}"]
    head = " & ".join(first + [head_cell(c) for c in cols])
    spec = "l" + ("l" if with_fam else "") + "r" + "c" * len(cols)
    lines = [rf"\begin{{tabular}}[t]{{{spec}}}", r"\toprule", head + r" \\", r"\midrule"]
    prev = None
    for name, r in rows.iterrows():
        grp = r["family"] or "other"
        if prev is not None and grp != prev:
            lines.append(r"\midrule")
        prev = grp
        cells = [tex_name(name)] + ([r["family"] or "--"] if with_fam else []) + [str(int(r["n"]))]
        lines.append(" & ".join(cells + [fmt(r[c]) for c in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


blocks, report = [], []
for task, unit in TASKS:
    auc, n, k = ours(task, "full")
    if auc is None:
        report.append(f"[skip] {task}: no test_per_class.csv for {args.variant}/full")
        continue
    T = pd.DataFrame({"n": n, "Ours": auc})
    nw, _, nw_k = ours(task, "noweak")
    T["No weak labels"] = nw.reindex(T.index) if nw is not None else np.nan
    cols = ["Ours", "No weak labels"]
    note = ""
    if task == "all":
        T["ProtoECGNet"] = protoecgnet().reindex(T.index)
        cols.append("ProtoECGNet")
        note = r" ProtoECGNet: per-statement AUROCs reported in~\cite{protoecgnet}."
    if task == "diag" and args.blackbox:
        B = pd.read_csv(args.blackbox)
        B.columns = [c.strip().lower() for c in B.columns]
        T["xresnet1d101"] = B.set_index("statement")["auroc"].reindex(T.index)
        cols.append("xresnet1d101")
        note = (r" xresnet1d101: per-statement AUROCs reported by Strodthoff et al.~\cite{strodthoff}"
                r" (--: no unambiguous value).")
    T["family"] = [family(c) or "" for c in T.index]
    T["_g"] = [FAMS.index(f) if f else len(FAMS) for f in T.family]
    T = T.sort_values(["_g", "n"], ascending=[True, False]).drop(columns="_g")
    n_t = int((T.family != "").sum())
    if n_t:
        order = (rf"the {n_t} target {unit} first, grouped by family (Fam.), then the other {unit}, "
                 r"each group sorted by the number of test positives $n$")
        if task == "subdiag":
            note = r" A class is a target of a family if all of its statements are targets of that family." + note
    else:
        order = rf"none of the {unit} is a target of a family; sorted by the number of test positives $n$"
    nseeds = {1: "one seed", 2: "two seeds", 3: "three seeds"}.get(k, f"{k} seeds")
    cap = (rf"Per-statement test AUROC of our models for the task \emph{{{task}}} ({len(T)} {unit}), mean over {nseeds}; "
           rf"{order}.{note}")
    wf = n_t > 0
    if len(T) > args.split_above:
        h = int(np.ceil(len(T) / 2))
        body = tabular(T.iloc[:h], cols, wf) + "\n" + r"\hspace{1.5em}" + "\n" + tabular(T.iloc[h:], cols, wf)
    else:
        body = tabular(T, cols, wf)
    blocks.append("\n".join([r"\begin{table}[p]", r"\centering", r"\scriptsize", rf"\caption{{{cap}}}",
                             rf"\label{{tab:stmt_{task}}}", r"\setlength{\tabcolsep}{3pt}",
                             r"\begin{adjustbox}{max width=\linewidth}", body, r"\end{adjustbox}",
                             r"\end{table}"]))
    if task == "subdiag":
        report.append("     subdiag targets: " + ", ".join(f"{c} ({f})" for c, f in T.family.items() if f))
    report.append(f"[ok] {task}: {len(T)} {unit}, {n_t} targets, {k} seeds (full), {nw_k} (no weak labels), columns {cols}")

out = Path(args.out_dir) / "statement_tables.tex"
out.write_text("\n\n".join(blocks) + "\n")
print("\n".join(report))
print(f"saved -> {out}")