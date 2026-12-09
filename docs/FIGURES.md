# Manuscript figures

The figure entrypoint reads paired-analysis exports and creates PDF, SVG and PNG files. It does not train networks, encode images, run inference, or compute new Grad-CAM maps.

```sh
python python/figures/reproduce_figures.py --analysis-dir results/analysis --out results/figures --dpi 600
```

Run this command from the package directory, or pass absolute paths when starting elsewhere. The script locates its own packaged inputs independently of the current working directory. It requires NumPy, pandas, Matplotlib and Pillow.

`--analysis-dir` must contain `summary_ci.csv` and `direction_cluster_ci.csv` in the supplied analysis schema. When `observed_model_mean_ci.csv` is present, its recomputed architecture-mean curves are used for Figure 9. Otherwise the saved curve CIs are used and the receipt records that choice. Regenerated estimates and bounds are compared with the bundled numerical reference to an absolute tolerance of `1e-8` in the plotted units. A mismatch stops the command rather than silently substituting reference values.

For a figure-only check from the frozen numerical inputs:

```sh
python python/figures/reproduce_figures.py --out results/figure_only --dpi 300
```

This second command redraws the saved analysis. It is not an independent bootstrap reproduction. The receipt `figure_reproduction.json` distinguishes the two input modes, lists numerical checks and file hashes, and records the plotting-library versions.

## Figure map

| Manuscript item | Generated stem | Numerical or image source |
|---|---|---|
| Figure 1 | `figure1_workflow` | Editable schematic of the study design |
| Figure 2 | `figure2_accuracy_scan_switching` | Seed-mean image-weighted accuracy and switching, OCTDL/Kermany |
| Figure 3 | `figure3_linked_group_switching` | Seed-mean group-any-switch, OCTDL/Kermany |
| Figure 4 | `figure4_olives_biomarkers` | Group-any-switch for five OLIVES outputs |
| Figure 5 | `figure5_compression_examples` | Nine verified native decoded image exports |
| Figure 6 | `figure6_q20` | All 16 task/architecture Q20 switching and accuracy-change estimates |
| Figure 7 | `figure7_directional_transitions` | Kermany ResNet-50 Q20 row-conditional transitions |
| Figure 8 | `figure8_gradcam_examples` | Twenty verified native-image/Grad-CAM panel exports |
| Figure 9 | `figure9_kermany_bitrate` | Kermany fixed-architecture means and pointwise group-bootstrap CIs |
| Table 2 | `table2_q20.csv`, `table2_q20.tex` | Reference accuracy and paired Q20 outcomes for 16 comparisons |

Six additional bitrate figures cover OCTDL and the five OLIVES outputs. All underlying plotting tables are saved beside the regenerated graphics. `figure7_matrix.csv` has a blank diagonal because unchanged predictions are not switches. Table 2 requires `booktabs` in LaTeX; accuracy change is compressed minus reference, in percentage points.

## Numerical and graphical fidelity

Figures 2-4, 6-7 and Table 2 can be redrawn from regenerated statistical results. These are data-equivalent Python layouts of the manuscript figures. DejaVu Sans is used consistently and embedded in PDF output. Font metrics and rendering differ from MATLAB Arial, so byte-identical figures are not promised. Native sample-image pixel arrays and their hashes are preserved; journal rendering can resample images to the chosen display size.

The original MATLAB plot builders for Figures 2-4 and the bitrate curves are retained in `python/figures/matlab_source/`. They accept explicit input/output paths. The wrapper redraws the archived MATLAB layouts from the bundled figure CSVs:

```matlab
addpath(fullfile(pwd,'python','figures','matlab_source'))
receipts = build_publication_curves(fullfile(pwd,'results','matlab_figures'));
```

These builders require the MATLAB release used in the study or a deliberate port. This package's MATLAB wrapper has not been runtime-tested merely because a Python redraw passed; consult the package validation record.

`reference/figures/` contains the original available vector targets for comparison. The archived workflow and compression-example layouts are earlier exports of the same design/cases and can differ from author-assembled manuscript layouts. They are reference artwork, not substitutes for a scientific recomputation. Figure 7 is reconstructed from its complete 12-cell data table.

## Image provenance

`data/figure_inputs/compression_examples/panel_manifest.csv` identifies the nine Figure 5 panels by public dataset image ID, condition, saved model prediction, achieved encoded bytes/BPP, dimensions and PNG SHA-256. The lossless PNG export bytes differ from the original encoded file bytes; storage costs in the manifest refer to the original scored codec files.

`data/figure_inputs/gradcam_examples/panel_manifest.csv` identifies the 20 Figure 8 panels, selected matched pair, fixed target, native image/map dimensions and shared display maximum. This script assembles already-computed, verified panels. Recomputing maps from the trained checkpoints is a separate MATLAB stage. The Kermany example changes from an incorrect DME prediction to a correct CNV prediction; the OLIVES example changes from correct absence to incorrect presence. Matched stable controls need not be correct.

The figure input checksum file covers all bundled plotting tables and native panel assets. The source images and derived overlays remain subject to the dataset licenses and attribution requirements described in the package's data notice. Cropping, contrast enhancement, denoising and new JPEG compression are not applied by the figure redraw. Grad-CAM overlays are exploratory class-specific attributions and do not establish lesion loss or clinical harm. The color scale is relative within each matched pair, not an absolute comparison across pairs.
