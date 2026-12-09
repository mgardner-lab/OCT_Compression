# Source and development record

This release assembles the completed OCTDL study, native four-class Kermany replication, and five-output OLIVES replication. The original study files remain unchanged. The selected cohorts, class scores, validation thresholds, one-scan selections, image identifiers, and bootstrap counts are retained.

`validation/input_export.json` records the source fingerprints and exact score-array checks. Personal filesystem prefixes were removed from public image identifiers and metadata. `matlab/source_inventory.json` identifies the copied scientific functions and the portable adapters. Package SHA-256 values are recorded in `SHA256SUMS.csv`.

The Python implementation independently reconstructs the recorded MATLAB endpoint calculations. It uses the same class order, fixed thresholds, weighting definitions, draw multiplicities, and percentile convention. Published numerical exports are validation targets, not substitutes for recomputation. Figure-only rendering is separately identified in its receipt.

The primary and additional codec bootstrap streams were recovered from their respective recorded analyses. Both are included because they reproduce different historical analyses. An independent regression test verifies their identities and prevents substitution of one stream for the other.

Reproducibility packaging used AI-assisted development to convert human-written code into a package to be easily replicated by others.

No new diagnostic network was trained, no real study image was re-encoded or scored, and no fresh Grad-CAM map was calculated to assemble this release. The included training and image-inference commands are explicit separate stages.
