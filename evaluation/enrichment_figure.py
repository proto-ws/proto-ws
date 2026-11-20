# ============================================================
# FIGURE: mean SCP enrichment of our representation and its two conditions, per family,
# for the target and the other statements, one column per inclusion level. Reads enrichment_summary.csv
# (written by scp_enrichment.py), shows the figure inline and saves it as PDF.
#
# Markers: mean enrichment@K; vertical lines: its 95% bootstrap CI; numbers under the family names: statements
# in the set; * above our marker: the CI of (ours - no weak labels) lies above 0 (a dagger would mark one below 0).
# The PDF is written through pdflatex (pgf backend), so all text is Type 1 Times as AAAI requires. Without a
# LaTeX installation it falls back to matplotlib's own fonts (fine to look at, not for the camera-ready PDF).
# The PDF is cropped to its content (bbox_inches="tight"); include it with width=\textwidth, the labels stay >= 9 pt.
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------- config ----------------
PROJECT_ROOT = os.environ.get("PROTO_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG_DIR = os.path.join(PROJECT_ROOT, "purity_per_code")
SUMMARY_CSV = os.path.join(FIG_DIR, "enrichment_summary.csv")
LEVELS = [1, 10, 20]              # min_records levels, one column each ([10] -> one-column figure)
K = 5
OUT = os.path.join(FIG_DIR, "enrichment_levels")   # -> enrichment_levels.pdf
USE_PGF = True
FIG_H = 2.75                      # figure height in inches (was 3.25)

FAMS = ["QRS", "ST", "PR/AV", "AXV"]
PARTS = [("Target", "Enrichment, targets"), ("Other", "Enrichment, other")]
SERIES = [("full", "Ours", "#2a78d6", "o"), ("noweak", "Ablation: no weak labels", "#eb6834", "s"),
          ("mask_only", "Ablation: weak labels only", "#1baf7a", "^")]
OFF = (-0.22, 0.0, 0.22)
INK, INK2, GRID = "#111111", "#52514e", "#e4e3df"
LEVEL_TITLE = {1: "All statements"}
STYLE = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9,
         "pdf.fonttype": 42, "ps.fonttype": 42,
         "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"}
SAVE_KW = dict(bbox_inches="tight", pad_inches=0.02)   # crop the white margins

S = pd.read_csv(SUMMARY_CSV)
S = S[S["k"] == K]


def get(level, part, fam, mode):
    r = S[(S.min_records == level) & (S.set == part) & (S.branch == fam) & (S["mode"] == mode)]
    return None if r.empty else r.iloc[0]


lo_all = S.loc[S.min_records.isin(LEVELS), "ci_lo"].replace(0, np.nan).min()
hi_all = S.loc[S.min_records.isin(LEVELS), "ci_hi"].max()
ylim = (min(0.9, 0.85 * lo_all), max(25, 1.8 * hi_all))
yt = [t for t in (0.5, 1, 2, 5, 10, 20, 50) if ylim[0] <= t <= ylim[1]]

with plt.rc_context(STYLE):                       # the style stays local to this figure
    ncol = len(LEVELS)
    fig, axes = plt.subplots(2, ncol, figsize=(7.0 if ncol > 1 else 3.3, FIG_H), sharey=True, squeeze=False)
    for c, level in enumerate(LEVELS):
        for r, (part, ylabel) in enumerate(PARTS):
            ax = axes[r, c]
            ax.set_yscale("log")
            ax.axhline(1.0, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
            labels = []
            for i, fam in enumerate(FAMS):
                full = get(level, part, fam, "full")
                labels.append(f"{fam}\n({int(full.n_codes) if full is not None else 0})")
                for (mode, _, col, mk), dx in zip(SERIES, OFF):
                    v = get(level, part, fam, mode)
                    if v is None or not np.isfinite(v.enrichment):
                        continue
                    ax.plot([i + dx, i + dx], [max(v.ci_lo, ylim[0]), v.ci_hi], color=col, lw=0.9, zorder=2)
                    ax.plot(i + dx, v.enrichment, marker=mk, ms=4.6, color=col, mec=INK, mew=0.5, ls="none", zorder=3)
                nw = get(level, part, fam, "noweak")
                if full is not None and nw is not None and bool(nw.get("significant", False)):
                    up = nw.diff_full_minus > 0 if "diff_full_minus" in nw else full.enrichment > nw.enrichment
                    ax.text(i + OFF[0], full.ci_hi * 1.12, "*" if up else r"$\dagger$", ha="center", va="bottom",
                            color=INK)
            ax.set_xticks(range(len(FAMS)), labels, linespacing=1.0)
            ax.set_xlim(-0.55, len(FAMS) - 0.45)
            ax.set_ylim(*ylim)
            ax.set_yticks(yt, [f"{t:g}" for t in yt])
            ax.minorticks_off()
            ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=INK, pad=2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK2)
                ax.spines[s].set_linewidth(0.6)
            if c == 0:
                ax.set_ylabel(ylabel, color=INK)
            if r == 0 and ncol > 1:
                ax.set_title(LEVEL_TITLE.get(level, rf"$\geq$ {level} query records"), color=INK, fontsize=9, pad=4)
            if c == ncol - 1:
                ax.text(len(FAMS) - 0.47, 1.04, "chance", ha="right", va="bottom", color=INK2)

    handles = [Line2D([], [], marker=mk, ms=4.6, color=col, mec=INK, mew=0.5, ls="none", label=name)
               for _, name, col, mk in SERIES]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.0,
               bbox_to_anchor=(0.55 if ncol == 1 else 0.53, 1.0))
    fig.subplots_adjust(left=0.14 if ncol == 1 else 0.065, right=0.99, top=0.86 if ncol == 1 else 0.82,
                        bottom=0.12, hspace=0.42, wspace=0.08)

    saved_pgf = False
    if USE_PGF:
        try:
            fig.savefig(OUT + ".pdf", backend="pgf", **SAVE_KW)
            saved_pgf = True
        except Exception as e:                    # e.g. no pdflatex on this machine
            print(f"[warn] pgf/pdflatex failed ({type(e).__name__}: {e}); saving with matplotlib's own fonts")
    if not saved_pgf:
        fig.savefig(OUT + ".pdf", **SAVE_KW)
    print("saved", OUT + ".pdf", "(Type 1 Times via pdflatex)" if saved_pgf else "(matplotlib fonts: not for the camera-ready PDF)")
    plt.show()
