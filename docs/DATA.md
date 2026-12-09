# Data inputs

## Cohorts

| Cohort | Training scans / IDs / groups | Validation scans / IDs / groups | Test scans / IDs / groups |
| --- | --- | --- | --- |
| OCTDL | 1,451 / 573 / 555 | 289 / 120 / 119 | 324 / 127 / 119 |
| Kermany | 2,766 / 549 / 549 | 659 / 126 / 126 | 861 / 167 / 167 |
| OLIVES | 6,464 / 61 / 61 | 1,323 / 13 / 13 | 1,372 / 13 / 13 |

A patient ID is the dataset's filename/metadata identifier. A linked group joins all scans from an ID and any other IDs connected by identical decoded images. In the retained OCTDL cohort some groups contain multiple IDs. Kermany and OLIVES retain one ID per group. Identical images and patient IDs do not cross partitions. These checks do not detect every transformed duplicate or verify global clinical identity.

`data/partitions/{octdl,kermany,olives}.csv` contains the final locked rows in the recorded order, public image identifiers, image-root-relative paths, patient and linked-group IDs, partition, labels, decoded-pixel and file hashes, source bytes, and carrier format. The Kermany exclusion table identifies 25 images from three quarantined groups with conflicting exact-pixel labels. The retained Kermany cohort is a capped sample, not the complete public dataset or an estimate of clinical prevalence. OLIVES reuses a previously explored patient split.

The five OLIVES network outputs are ordered as `ir_hrf`, `partially_attached_vitreous_face`, `fully_attached_vitreous_face`, `drt_me`, and `fluid_irf`. Explicit named columns and `Truth_1` through `Truth_5` preserve this order.

The Kermany selection used official training images, excluded previously allocated binary-development patient IDs and official-test patient IDs, and applied deterministic hash ranking with split seed 20261115. Selection was capped at 250 patients per class and four scans per patient per class before the pixel-conflict/protected-pixel screen. Of 4,311 selected scans from 845 IDs, 25 scans from three complete groups were quarantined, leaving the published 4,286-scan cohort. The supplied final manifests fix the exact selection and split; reproduction does not draw another sample or read outcomes from the earlier development experiment. OLIVES eligibility required readable, compression-eligible images with all five binary labels.

## Saved scores

`data/score_registry.csv` identifies 48 task/model/seed entries from 24 fitted networks. Each entry has both a MATLAB MAT file and a NumPy NPZ file. These contain the same double-precision scores without object-pickle dependencies.

| Field | Meaning |
| --- | --- |
| `Scores` | N x K x L class scores; the first condition is the distributed reference |
| `Truth`, `TruthIndex` | Label names and zero-based class indices; MATLAB uses label names |
| `ClassNames` | Explicit score-column order |
| `ImageID`, `PatientID`, `GroupID` | Ordered public identifiers |
| `PixelHash`, `Carrier` | Recorded decoded-pixel hash and payload format |
| `LevelsName`, `LevelsCodec`, `LevelsSetting` | Ordered reference/JPEG/JPEG2000 conditions |
| `BPP`, `Bytes`, `PSNR`, `SSIM` | N x L rate/distortion measurements at native image dimensions |
| `Threshold` | Frozen validation threshold for a binary OLIVES output; NaN for multiclass decisions |
| `OneScanPerPatientSelected` | Original outcome-independent one-scan sensitivity mask |
| `UniquePixelSelected`, `EqualPatientWeight` | Recorded sensitivity selections/weights |

All 48 exported score arrays were checked for exact equality with the completed master analysis. Patient counts are not multiplied by model, seed, compression setting, or biomarker count. Softmax/sigmoid scores are not claimed to be calibrated clinical probabilities.

## Bootstrap draws

`bootstrap_draws.npz` and `bootstrap_draws.mat` preserve the primary 2,000-draw linked-group counts. Each row contains the multiplicities of the ordered `GroupIDs`. All scans in a sampled group are retained with that multiplicity. `codec_bootstrap_draws.npz` preserves the separate recorded stream used by the later exploratory codec comparison and mean-curve intervals. Both streams use identical group identities; their count arrays differ. Counts are never silently exchanged or regenerated from another random-number implementation.

## Original images and weights

Download the exact dataset versions from the links in [NOTICE.md](../NOTICE.md). Extract archives before running MATLAB. Configure image roots so each partition CSV's `RelativePath` resolves beneath that root:

- OCTDL: a root containing `AMD/`, `DME/`, `ERM/`, `NO/`, `RAO/`, `RVO/`, and `VID/`.
- Kermany: the selected public training-image tree containing `CNV/`, `DME/`, `DRUSEN/`, and `NORMAL/`.
- OLIVES: the extracted root containing the paths beginning with `TREX DME/`.

The frozen MATLAB loader verifies file and decoded-pixel hashes, so a different release, renamed/re-encoded image, or different extraction should be investigated rather than silently accepted. Some OCTDL `.jpg` names contain PNG payloads. Payload format and unknown earlier compression history are separate facts.

The SHA-256 registry for the 24 fitted networks is `config/checkpoints.csv`. Checkpoints are not downloaded automatically or substituted with new fits. Existing copies can be arranged with `tools/collect_checkpoints.py`; otherwise obtain the study checkpoints from the author or run the separate training recipes. Source images and checkpoints are unnecessary for the supplied-score statistical reproduction.
