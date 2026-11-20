#!/usr/bin/env bash
# Neighbourhood evaluation of the four family embedders (Section 7.1 and Appendix C of the paper).
#   1. predicate and lead purity per family (Table 9); each script also saves the neighbours of every
#      test query (outputs/purity/<family>_neighbors_<mode>.npz)
#   2. enrichment of the 71 PTB-XL statements among these neighbours, with paired bootstrap CIs
#      (purity_per_code/enrichment_summary.csv)
#   3. Figure 3 from that summary
# Needs the trained embedders and vector stores of all modes (full, noweak / no_mask, mask_only).
# Set PROTO_ROOT if the data and outputs are not under the repository root.
set -e
cd "$(dirname "$0")"
python purity_qrs.py
python purity_st.py
python purity_pr_av.py
python purity_axv.py
python scp_enrichment.py
python enrichment_figure.py
