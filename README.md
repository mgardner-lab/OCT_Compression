# OCT compression and prediction switching

Reproducibility package for **Aggregate Accuracy Conceals Compression-Induced Prediction Instability in Deep Learning Models for Retinal OCT**.

The package contains the saved class scores, locked partitions, bootstrap draws, analysis code, figure sources, and MATLAB training and inference recipes. OCTDL, Kermany, and OLIVES are analyzed separately. The study includes 24 fitted networks and 48 model/seed/task entries; the five OLIVES outputs share the same fitted networks and patients.

## Reproduce the paper results

Python 3.11 or later is required. The tested environment uses Python 3.11.16; exact package versions are in `requirements.txt`.

From the extracted package directory:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --mode smoke --output results/smoke
python reproduce.py --mode quick --output results/quick
python reproduce.py --mode full --output results/full
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Use a new output directory for each run. All commands also work from another directory when the script and output paths are absolute. There are no downloads during analysis.

| Mode | Work performed |
| --- | --- |
| `smoke` | Numerical examples, partition checks, saved-result regressions, and package portability tests |
| `quick` | All 48 score entries, 100 bootstrap draws, primary endpoints and codec comparison; verifies point estimates and skips figure rendering |
| `full` | All 2,000 draws, weighted sensitivities, label strata, directional transitions, paired contrasts, codec analysis, Table 2, and Figures 1-9 |

The full saved-score analysis does not require MATLAB, source OCT images, pretrained networks, or trained checkpoints. It recomputes estimates and confidence intervals from the supplied scores and draws, then checks them against the recorded results. The release validation run completed in about 3.5 minutes; runtime depends on hardware and numerical libraries. Figure typography can differ from the original MATLAB exports.

To verify release checksums without running an analysis:

```sh
python reproduce.py --verify-only
```

## MATLAB

MATLAB R2026a Update 4 was used in the study. The complete MATLAB instructions, toolbox requirements, model installation steps, and image-root configuration are in [docs/MATLAB.md](docs/MATLAB.md).

```matlab
addpath(fullfile(pwd,'matlab'))
setup_reproduction
reproduction_smoke_test
quick = run_saved_analysis('quick');
full = run_saved_analysis('full');
```

Saved-score analysis reads the released MAT files. Source images and model weights are needed only for explicit image inference, training, or fresh Grad-CAM calculation. Copy `config/study_paths.example.json` to `config/study_paths.json` before those stages. The official MathWorks pretrained support packages must be installed through MATLAB Add-Ons; there is no random-weight fallback or unofficial model downloader.

The 24 fitted checkpoints are external inputs identified by SHA-256 in `config/checkpoints.csv`. `tools/collect_checkpoints.py` can verify and arrange an existing set of study checkpoints. A newly trained network is a replication of the training recipe and may produce different weights and predictions.

## Outputs

The full Python run writes:

- `table1_cohort_counts.csv` and `.tex`, plus `class_partition_counts.csv`: scan, patient-ID, and linked-group accounting.
- `summary_ci.csv`: per-fit and three-seed mean endpoints, including weighting sensitivities.
- `truth_specific_ci.csv`: endpoints within ground-truth label strata.
- `direction_cluster_ci.csv` and `directions.csv`: reference-to-compressed class transitions.
- `paired_contrasts.csv`: exploratory architecture and truth-stratum differences.
- `pooled_paired_codec_contrasts.csv`: JPEG2000 minus JPEG at common interpolated cohort-mean bitrates, with simultaneous intervals.
- `observed_model_mean_ci.csv`: fixed-architecture mean accuracy and switching curves with pointwise intervals.
- `figures/`: publication graphics, Table 2 in CSV/LaTeX, and plotting data.
- Validation receipts and reference-comparison tables.

See [docs/ANALYSIS.md](docs/ANALYSIS.md) for endpoint definitions and bootstrap details, [docs/DATA.md](docs/DATA.md) for the input schema and dataset links, and [docs/FIGURES.md](docs/FIGURES.md) for figure entrypoints and panel provenance. Executed checks are summarized in [VALIDATION.md](VALIDATION.md).

## Scope

A switch is a change in the frozen model's scan prediction relative to the distributed reference. It is not an adjudicated patient diagnosis change. Accuracy change is compressed minus reference. A confidence interval including zero does not establish equivalence. Group-any-switch depends on the number of scans observed per group. Confidence intervals condition on the fitted networks; the three seeds are not independent patient cohorts.

The main analysis and the later exploratory codec comparison used separate recorded bootstrap streams. Both are included with explicit names and are kept separate during reproduction. Source images are distributed references with dataset-specific processing histories; their file extensions alone do not establish earlier lossy compression. Grad-CAM examples are selected exploratory illustrations.

Dataset attribution and image-modification notices are in [NOTICE.md](NOTICE.md). Development and source records are in [PROVENANCE.md](PROVENANCE.md).
