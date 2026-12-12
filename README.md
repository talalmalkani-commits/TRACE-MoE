# TRACE-MoE

Code, result tables and figures for the manuscript:

**TRACE-MoE: Region-arbitrated mixture-of-experts with counterfactual gate supervision and Mondrian conformal triage for multi-label chest X-ray classification**
Talal, Shams ur Rehman (HITEC University). Submitted to *Artificial Intelligence in Medicine*.

TRACE-MoE puts a ConvNeXt-Tiny encoder in front of four region experts: global, right lung, left lung and cardiomediastinal. A per-finding gate chooses between the experts using a soft anatomical partition. Counterfactual necessity and invariance losses make the gate depend on the regions it selects. Label-conditional (Mondrian) conformal prediction then decides which findings are predicted automatically and which are deferred to a radiologist.

## Repository layout

| Path | What it is |
|---|---|
| `src/trace_moe_experiments.py` | Full training and evaluation pipeline, run as a Kaggle script on a T4 GPU. It runs 16 jobs: ConvNeXt baseline and TRACE-MoE (5 seeds), TRACE-MoE without counterfactual losses (5 seeds), DenseNet-121 (3 seeds) and plain MoE (3 seeds). Each job runs MC dropout, temperature scaling, conformal triage, faithfulness controls, corruption tests and the full NIH ChestX-ray14 test set (25,596 images). |
| `src/trace_moe_bbox_check.py` | Compares gates and partitions with the NIH radiologist bounding boxes, using the seed-42 checkpoints. |
| `analysis/aggregate_runs.py` | Builds the paper tables (mean ± SD across seeds, paired seed tests, DeLong + Holm) from the run outputs. Usage: `python analysis/aggregate_runs.py <runs_root> results/` |
| `analysis/conformal_scores.py` | Compares conformal scores (margin and aleatoric normalisation) and error-detection AUROC. |
| `analysis/selective_aurc.py` | Risk–coverage curves and AURC for the different confidence scores. |
| `analysis/nih_fewshot_recalibration.py` | Few-shot recalibration of the conformal thresholds on NIH (50 to 400 patients, 10 draws each). |
| `analysis/make_figures.py`, `analysis/make_figures_extra.py` | Draw the result figures in `figures/`. |
| `results/` | Aggregated CSV tables behind every number in the paper. `results/bbox/` holds the per-box radiologist comparison. |
| `figures/` | All figures as they appear in the manuscript. |

## Data

- **IU-CXR (Indiana University):** Kaggle dataset `raddar/chest-xrays-indiana-university`. Frontal views, 11 findings. Patient-level split 2295 / 302 / 463 / 758 (train / validation / calibration / test), seed-fixed in the code.
- **NIH ChestX-ray14:** Kaggle dataset `nih-chest-xrays/data`. The official test list (25,596 images) is the external set, and `BBox_List_2017.csv` is used for the box comparison.

No images are redistributed here.

## Reproducing the results

1. Create a Kaggle notebook (script type, GPU T4, internet on) and attach the two datasets above.
2. Paste in `src/trace_moe_experiments.py` and run it. Outputs go to `/kaggle/working/trace_moe/<tag>_seed<s>/<kind>/`.
3. Download the outputs. Then run `TRACE_RUNS=<downloaded>/trace_moe python analysis/aggregate_runs.py $TRACE_RUNS results/`, followed by the other analysis scripts with the same `TRACE_RUNS` variable.
4. For the box comparison, run `src/trace_moe_bbox_check.py` as a second Kaggle script, with the first notebook's output and `nih-chest-xrays/data` as inputs.

Seeds: 42, 7, 123, 2024, 31337.

## Main results (IU-CXR test, mean ± SD over 5 seeds)

| Model | Macro AUROC | Macro F1 | NIH macro AUROC |
|---|---|---|---|
| ConvNeXt-T baseline | 0.775 ± 0.010 | 0.280 ± 0.016 | 0.662 |
| TRACE-MoE | 0.795 ± 0.003 | 0.312 ± 0.014 | 0.693 |

The full tables, including negative results, are in `results/` and in the manuscript.

## Requirements

Python 3.10+, PyTorch, timm, numpy, pandas, scipy, scikit-learn, opencv-python, matplotlib. See `requirements.txt`. The experiments used the Kaggle GPU image of December 2026.

## License

MIT. See `LICENSE`.
