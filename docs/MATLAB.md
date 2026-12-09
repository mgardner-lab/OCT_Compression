# MATLAB reproduction

The MATLAB code retains the recipes used for the OCTDL, Kermany and OLIVES experiments. Run the saved-score analysis to reproduce statistics without source images or model weights. Image experiments are separate commands because encoding, inference and training require licensed software, public source images and external checkpoints.

## Requirements

The recorded study environment was MATLAB R2026a Update 4 on CPU. Deep Learning Toolbox and Image Processing Toolbox are required for image experiments. The original OCTDL smoke test and optional mixed-effects helper also use Statistics and Machine Learning Toolbox. GPU execution requires the appropriate Parallel Computing Toolbox and supported hardware; it was not used for the reported fits.

For training, install the official MathWorks model support packages for ResNet-18, ResNet-50 and MobileNet-v2 through **Home > Add-Ons > Get Add-Ons**. `imagePretrainedNetwork` loads the pretrained networks. A missing model must be installed through MathWorks; the package does not substitute random weights or download unofficial checkpoints. Training is not needed to analyze the supplied scores.

Use the tested MATLAB release when numerical agreement with historical inference is important. Training seeds and fixed data partitions do not guarantee identical fitted weights across releases, operating systems, devices or numerical libraries.

## 1. Synthetic checks

Open the extracted package and run:

```matlab
addpath(fullfile(pwd,'matlab'))
setup_reproduction
reproduction_smoke_test
```

These checks use temporary synthetic images and scores. They exercise duplicate linkage, leakage rejection, JPEG/JPEG2000 writing, paired endpoint arithmetic, weighted AUROC, published-threshold lookup and fixed decisions, map metrics and attribution replay guards. They do not train or score a real study image. Runtime outcomes for this release are recorded in the package validation report; inclusion of a test is not a claim that it has passed in every environment.

## 2. Saved-score analysis

```matlab
quick = run_saved_analysis('quick');
full = run_saved_analysis('full');
```

The quick run uses the first 100 supplied bootstrap draws; the full run uses all 2,000. Both read the complete held-out score arrays, fixed thresholds, original ordered group counts and saved one-scan-per-patient selections. They do not open source images, load networks, encode images or retrain a model. Output folders are created beneath `results/matlab_analysis` unless `paths.output_root` is configured.

`summary_ci.csv`, `truth_specific_ci.csv`, `direction_cluster_ci.csv`, `directions.csv`, `paired_events.csv` and additional sensitivity tables are regenerated. Estimates use fractions; multiply rates by 100 for percentages and accuracy differences by 100 for percentage points. Accuracy change is compressed minus reference. Seed means average metrics from the three fixed fits, not scores or patient counts. The supplied draws reproduce the original conditional, pointwise linked-group bootstrap analysis. The saved one-scan masks preserve the original outcome-independent selection.

The two portability hooks in `analysis/p1_analyze.m` accept the supplied draw counts and one-scan mask. The endpoint formulas, weighting rules, percentile convention and seed averaging are unchanged from the executed analysis.

## 3. Configure source images and checkpoints

Copy `config/study_paths.example.json` to `config/study_paths.json` and set:

| Key under `paths` | Expected contents |
| --- | --- |
| `octdl_images` | Root under which the OCTDL partition CSV's `RelativePath` values resolve |
| `kermany_images` | Root containing `CNV/`, `DME/`, `DRUSEN/` and `NORMAL/` source images |
| `olives_images` | Root under which the OLIVES partition CSV's `RelativePath` values resolve |
| `checkpoint_root` | External checkpoints arranged according to `config/checkpoints.csv` |
| `output_root` | Writable results directory; a relative path is resolved from the package root |

The fixed partitions in `data/partitions` are used directly. Original filename patient IDs, linked groups, split assignments, label order, file hashes and decoded-pixel hashes are verified. No patient or duplicate-linked group may cross partitions. The image loader rejects changed source files. Compressed artifacts are generated independently from each distributed reference at its native spatial dimensions, before network resizing.

Checkpoints are not bundled. The registry specifies each published checkpoint's SHA-256 and expected relative location, such as `kermany/resnet50_seed22/model.mat`. Frozen inference requires a matching checkpoint; it never starts training to replace one that is missing. Obtain the study's fitted checkpoints through the author or train the recipes below. A newly fitted model is a computational replication, not the same frozen object as the published checkpoint.

## 4. Frozen inference

```matlab
octdlQuick = run_image_experiment('octdl','infer','quick');
kermanyQuick = run_image_experiment('kermany','infer','quick');
olivesQuick = run_image_experiment('olives','infer','quick');
```

After inspecting source hashes, `status.json`, score arrays and inference controls:

```matlab
octdlFull = run_image_experiment('octdl','infer','full');
kermanyFull = run_image_experiment('kermany','infer','full');
olivesFull = run_image_experiment('olives','infer','full');
analysisFull = run_inference_analysis([octdlFull,kermanyFull,olivesFull],'full');
```

Quick mode evaluates a reduced mechanics cohort and one ResNet-18 seed. It preserves partition assignments but is not a publication estimate. Full mode retains all published rows, three training seeds, three architectures for OCTDL/Kermany and two for OLIVES. Fourteen image conditions are evaluated: the distributed reference, seven JPEG qualities and six JPEG2000 nominal ratios.

OCTDL uses its original `minibatchpredict` path and batch size 16. Kermany and OLIVES use their original singleton prediction path. They intentionally remain separate. The same preprocessing and model are used for reference and compressed images within each experiment. Frozen OLIVES inference loads the published validation-selected thresholds from the supplied score files, keyed by dataset, architecture, seed and biomarker. It never reselects thresholds on a quick validation subset. `Execution.ThresholdOrigin` and `validation_thresholds.mat` record `published_validation_frozen`; validation scores are empty in this inference branch because no validation selection is performed. Training retains the original validation-only F1 procedure and records `validation_F1`. Test images never select checkpoints, thresholds or normalization. The OLIVES head order is `ir_hrf`, `partially_attached_vitreous_face`, `fully_attached_vitreous_face`, `drt_me`, `fluid_irf`.

Full `N x K x L` class-score arrays, conditions, image/group IDs, source and encoded-file hashes, validation thresholds, rate/distortion measurements and canonical analysis structures are saved. Kermany/OLIVES retain their original repeated-reference, reverse-order and lossless-PNG controls with the unchanged 5e-6 absolute score tolerance and zero label changes. OCTDL adds repeated-original-order and lossless-original-order controls without changing its original batching. Earlier OCTDL singleton/subset comparisons showed small score sensitivity with unchanged labels; batch context must not be changed silently when comparing published scores.

## 5. Training replication

```matlab
octdlTrainQuick = run_image_experiment('octdl','train','quick');
kermanyTrainQuick = run_image_experiment('kermany','train','quick');
olivesTrainQuick = run_image_experiment('olives','train','quick');
```

Use `'full'` only after a successful mechanics run and inspection of the outputs. Full training performs nine OCTDL fits, nine Kermany fits and six OLIVES fits. The recipes use seeds 11, 22 and 33, Adam at 1e-4, batch size 16, no augmentation and the lowest-validation-loss checkpoint. OCTDL/Kermany allow 15 epochs; OLIVES allows eight. Networks are initialized from official ImageNet pretrained weights and all learnable layers are fine-tuned. OLIVES uses five sigmoid outputs and validation-only F1 thresholds; multiclass decisions use argmax.

Training and inference are sequential. Each invocation writes a new timestamped results folder. There is no automatic interrupted-training recovery; retain completed runs rather than deleting and repeating them. Training commands score the resulting networks and write canonical score outputs that can be passed to `run_inference_analysis`. The published saved-score reproduction remains independent of new training variability.

## 6. Controlled Grad-CAM

```matlab
camQuick = run_gradcam_reproduction(kermanyFull,olivesFull,'quick');
camFull = run_gradcam_reproduction(kermanyFull,olivesFull,'full');
```

This secondary analysis uses ResNet-50 seed 22 from the completed inference runs. The full run requires the previous quick run's mandatory controls and unchanged source/code hashes. Existing scored compressed files must remain available; missing scored artifacts are not regenerated by this stage. Selection and matching are frozen before map inference. Target logits and map comparisons remain fixed across compression conditions. Saved-score replay must satisfy the unchanged 5e-6 tolerance and label agreement before a pair is eligible.

Repeated-map, decoded-identical PNG and copied-network parameter-randomization diagnostics accompany the maps. `complete_parameter_review_required` means mandatory checks passed while at least one parameter diagnostic remained unresolved; it is not evidence of attribution faithfulness. Selected maps cannot establish lesion loss, human diagnostic difficulty or clinical harm.

## Source layout

`octdl/` retains the original OCTDL loader, split, codec and analysis helpers. `replication/` retains shared Kermany/OLIVES training, encoding and inference helpers. `analysis/` contains paired endpoints and weighted AUROC. `gradcam/` contains the controlled attribution implementation. The top-level MATLAB functions provide portable paths and locked-manifest adapters. `source_inventory.json` records the copied study-file hashes and the explicitly adapted files. Existing public datasets and MathWorks software are external dependencies with their own terms.
