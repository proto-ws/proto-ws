# Proto-WS: Guideline-Derived Weak Supervision for Structured ECG Representations

Code for the paper *Guideline-Derived Weak Supervision for Structured ECG Representations*, presented at the AAAI 2027 Workshop on AI for Time Series (AI4TS). Labeling functions turn ECG guideline criteria into soft weak labels for four families (QRS, ST, PR/AV, AXV), one embedder per family learns from the signal together with these weak labels as masks, and a prototype-based classifier on the frozen embeddings predicts the 71 PTB-XL statements.

## Data

Place the data under the project root (or set `PROTO_ROOT` to the folder that contains them):

- `ptbxl/`: PTB-XL 1.0.3 (PhysioNet), 100 Hz records, `ptbxl_database.csv`, `scp_statements.csv`
- `ptbxl_segmentations_8bit/`: the published soft delineation of all PTB-XL records (Wagner et al. 2024, Zenodo 7610236)
- `ecg_ptbxl_benchmarking/` (optional): the published test predictions of xresnet1d101 (Strodthoff et al. 2021), only for the comparison in Table 3

## Model variants

| Name in the code                               | Name in the paper                  |
| ---------------------------------------------- | ---------------------------------- |
| `full`                                       | ours (signal and weak label masks) |
| `noweak` (ST, PR/AV), `no_mask` (QRS, AXV) | without weak labels                |
| `mask_only`                                  | weak labels only                   |

## Pipeline

Run the steps in this order. Each script describes its arguments in its header.

**1. Weak labels (Section 5.1).** For each family, the labeling functions in `<family>/annotators/*_from_delineation.py` are applied by `<family>/runs/run_*_delineation.py`, and the votes are aggregated by `train_*label_model.py`. For ST, the Snorkel label model is fitted on the votes of the training folds 1 to 8 only and then labels every fold; the other families aggregate their votes with fixed rules and fit nothing on the data.

| Family | Folder                             |
| ------ | ---------------------------------- |
| QRS    | `snorkel_ptbxl_QRS_annotator/`   |
| ST     | `snorkel_ptbxl_annotator/`       |
| PR/AV  | `snorkel_ptbxl_PR_AV_annotator/` |
| AXV    | `snorkel_ptbxl_AXV_annotator/`   |

**2. Segments.** `build_qrs_beat_dataset.py`, `build_st_episode_dataset.py`, `build_pr_av_datasets.py`, `build_axv_beat_dataset.py` cut the analysis units of each family and attach their weak labels.

**3. Family embedders (Section 5.2).** `train_qrs_embedder.py`, `train_st_embedder_multilead.py`, `train_pr_av_rhythm_embedder.py`, `train_axv_embedder.py` (model definitions in `<family>/models/`), for each variant.

**4. Vector stores and test embeddings.** `build_*_vector_store*.py` embed the training segments; the scripts in `<family>/downstream_classification/` embed the validation and test segments.

**5. Prototype classifier (Section 5.3).** In `snorkel_ptbxl_annotator/downstream_classification/`: `build_hierarchical_prototypes.py` (and `build_noweak_prototypes.py`, `../../snorkel_ptbxl_AXV_annotator/downstream_classification/build_axv_prototypes.py`) build the prototypes; `run_ablation.sh` trains and evaluates the classifier of the paper, the variant `all4_avg_linhead_sched` of `ablation_common.py`, in the three modes with seeds 42, 43 and 44 (`train_ablation.py`, `eval_ablation.py`, `summarize_ablation.py`), and runs the deletion tests. The classifier that filters out the groups without a predicate (appendix, Table 5) is `VARIANTS=all4_avg_linhead_sched_named MODES=full bash run_ablation.sh`.

**6. Evaluation (Sections 6 and 7, appendix).**

| Script                                    | Results                                                         |
| ----------------------------------------- | --------------------------------------------------------------- |
| `evaluation/run_evaluation.sh`          | predicate and lead purity, statement enrichment and its figure  |
| `target_auroc.py`, `bootstrap_auc.py` | AUROC on targets and other statements with paired bootstrap CIs |
| `compare_protoecgnet.py`                | comparison with ProtoECGNet and xresnet1d101                    |
| `faithfulness_ablation.py`              | family and group deletions                                      |
| `explain_ecg.py`                        | explanation figures and the prototype deletion test             |
| `prototype_drift.py`                    | distance of the trained prototypes to their construction        |
| `statement_tables.py`                   | per-statement test AUROC for each PTB-XL task (not in the paper) |

## Requirements

Python 3.10 or newer with PyTorch, NumPy, pandas, scikit-learn, Snorkel, FAISS, wfdb, matplotlib and tqdm. The PDF figures are written through pdflatex (pgf backend) when a LaTeX installation is available.

The experiments ran on a single NVIDIA A100 GPU with 80 GB of memory.

## Citation

```bibtex
@misc{ProtoWS:AI4TS2027,
  title        = {Guideline-Derived Weak Supervision for Structured ECG Representations},
  author       = {Kuete Tiayo, Perpetue and Gumpfer, Nils and Schl{\"o}tterer, J{\"o}rg and Seifert, Christin and Hannig, Jennifer},
  howpublished = {AAAI 2027 Workshop on AI for Time Series (AI4TS), Montr{\'e}al, Canada},
  year         = {2027},
  note         = {Non-archival workshop paper}
}
```

## License

MIT (see `LICENSE`).