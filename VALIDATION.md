# Executed validation

Validation was performed on 7 December 2026. The recorded environment was Python 3.11.16 with the pinned requirements and MATLAB R2026a Update 4 on CPU. Machine-readable results are under `validation/`.

| Check | Executed result |
| --- | --- |
| Exported score arrays | All 48 arrays exactly equal the completed master analysis; no numeric conversion loss |
| Locked partitions | 15,509 image rows checked; no patient-ID, linked-group, or decoded-pixel overlap across partitions |
| Independent Q20 regression | All 144 Table 2 displayed values reproduced to published rounding; 96 unrounded Figure 6 values agree within 1e-10 percentage points |
| Full Python primary analysis | 2,000 draws; 83,664 summary, 53,424 truth-stratum, and 40,768 directional-CI rows reproduced; maximum estimate/interval difference below 4e-13 in source units |
| Additional codec analysis | All 108 paired contrasts and 182 curve rows reproduced; maximum checked difference below 2e-13 |
| Main figures | Figures 1-9 generated; underlying numerical values checked; native sample panels retained |
| MATLAB synthetic checks | Grouping, leakage rejection, codecs, endpoint identities, weighted AUROC, map/matching metrics, replay guards, and frozen-threshold lookup passed |
| MATLAB saved-score quick analysis | All 48 entries processed using 100 primary draws; overlapping Python estimates/intervals agree within 4e-13 |
| Checkpoint files | All 24 local study files matched the released SHA-256 registry; networks were not run by this check |

The full Python run completed in approximately 206 seconds on the validation machine. The quick run completed in approximately 10 seconds. These are observed validation times, not hardware-independent runtime promises. MATLAB's table-based analysis is slower and writes a full per-scan event CSV.

The final package includes tests for tied weighted AUROC, cancellation of introduced and corrected errors, wrong-to-different-wrong transitions, frozen binary thresholds, interpolation support, safe array loading, the two historical bootstrap streams, partition disjointness, and relocation. The independent Q20 test reconstructs its results directly from released scores and counts without importing the main analysis implementation.

The MATLAB quick comparison covers every regenerated Python primary, truth-specific, and directional-CI row available in that quick run. The complete weighted-sensitivity Python full run is additionally checked against the completed original MATLAB exports. Full MATLAB analysis with 2,000 draws was not rerun for this release.

The figure renderer reproduces the plotted data. Figures 1, 5, and 8 are assembled/redrawn from the supplied workflow definitions and existing decoded/attribution panels; no new attribution maps are calculated. Original available vector targets are supplied for comparison. Font metrics and image rendering can differ across systems.

No diagnostic network was retrained, no real OCT image was re-encoded or newly scored, and no fresh Grad-CAM map was computed during this validation. The image-inference, training, and fresh Grad-CAM entrypoints are supplied separately; they require source images, installed MathWorks packages, and the applicable checkpoints. Their complete end-to-end runtime was not repeated. A fresh online dependency installation was not tested.

Archive CRC/hash verification and extracted-package smoke/relocation checks are recorded separately in the release verification receipt. The main Python and MATLAB saved-score runners record status files. Failed or incomplete runs must not be treated as successful reproductions.
