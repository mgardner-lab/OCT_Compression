# Analysis definitions

Each compressed prediction is paired with the same fitted network's prediction on the same scan's distributed reference. Multiclass decisions use argmax, with the first class resolving a tie. OLIVES decisions use the saved validation-selected presence threshold with `score >= threshold`. Thresholds remain fixed across compression conditions.

## Endpoints

All-scan switching is the sum of reference-correct to wrong, reference-wrong to correct, and wrong to a different wrong class. Accuracy change is wrong-to-correct minus correct-to-wrong, equivalently compressed accuracy minus reference accuracy. Conditional transition rates use the reference-correct or reference-wrong denominator and are labeled separately.

Group-any-switch is the fraction of observed linked groups with at least one switched scan. It depends on scans per group. Directional transition rates use reference-predicted classes as row denominators, rather than ground-truth strata. Wrong-to-different-wrong transitions are possible in multiclass tasks and leave accuracy unchanged.

Macro one-versus-rest AUROC uses weighted pairwise ranking with half credit for tied scores. The observed weighted cohort determines eligible classes. A bootstrap draw missing a required positive or negative class has undefined AUROC; the macro mean preserves that undefined value. Brier score is the sum of squared error across all K class columns, including both columns for binary tasks. Confidence is the maximum class score; for thresholded OLIVES decisions it is not necessarily the score of the predicted class. Margin is the difference between the largest and second-largest score.

Byte saving is `1 - sum(weight * compressed_bytes) / sum(weight * reference_bytes)`. It is not the average of per-image savings. BPP includes encoded-file headers and uses spatial pixels as the denominator. JPEG quality and JPEG2000 nominal ratio are not equivalent rates.

## Weighting and uncertainty

The main estimand weights image rows equally. Sensitivities use inverse scan count per patient, the first retained row per exact pixel hash, one originally selected scan per patient, and source-carrier subsets. Group-any-switch depends on the selected scans (`weight > 0`), not the magnitude of their positive weights. Duplicate rows remain in the primary estimand while linked groups control partitioning and resampling.

Each bootstrap draw samples linked groups with replacement and retains all their scans. The same dataset-specific count matrix is shared across models, training seeds, conditions, truth strata, and sensitivities within an analysis. Statistics are averaged across the three fixed fits in each architecture/task, including within each bootstrap draw. Scores are not ensembled. Linear/type-7 2.5th and 97.5th percentiles of finite replicates form the pointwise intervals. `ValidBootstrap` records the number of finite replicates; undefined results remain NaN.

Intervals condition on the fitted networks and selected training sample. They do not include all possible training-sample or architecture-selection uncertainty. The 13 OLIVES test patients limit precision, especially in sparse strata and one-scan sensitivities. An interval including zero does not establish equivalence.

## Additional contrasts and codec comparison

Architecture and truth-stratum differences are formed inside each common bootstrap draw before computing intervals. These post hoc contrasts are exploratory and pointwise, without multiplicity adjustment. JPEG Q20 is illustrative and was not a prespecified primary threshold.

The separate codec analysis averages three fits within architecture and weights the fixed architectures equally. Accuracy and switching are interpolated to common cohort-mean achieved BPP, within available support. Primary interpolation is linear in log BPP; ordinary-BPP interpolation is retained as a sensitivity. Interpolation is performed within architecture and within each bootstrap draw, including draw-specific mean bitrate, before architecture averaging. This is not a per-image matched-bit-budget experiment.

The 108 task/rate/endpoint/interpolation contrasts form the simultaneous-interval family. The adjustment uses the 95th quantile of the maximum absolute centered bootstrap deviation standardized by each contrast's bootstrap SD. It is an approximate maximum-deviation interval, not a fully studentized bootstrap-t procedure. Differences are JPEG2000 minus JPEG. A separate 24-contrast low-rate family is retained for transparency; headline simultaneous results use all 108. Figure 9's shaded bands are pointwise endpoint intervals, not paired codec-difference intervals.

The codec analysis uses its original additional-analysis draw stream, while the primary endpoints use the master-analysis stream. Reproducing these historical streams preserves the recorded results. Neither the architecture SD nor overlap of two marginal interval bands supplies a paired significance test.

## Validation targets

The full Python run compares every regenerated estimate and interval in `summary_ci.csv`, `truth_specific_ci.csv`, and `direction_cluster_ci.csv` with the recorded master exports. Codec points, simultaneous intervals, and mean-curve intervals have separate checks. Full reproduction stops on a mismatch. The reference tables are read only for these checks. The independent tests reconstruct Table 2 and Figure 6 endpoints directly from scores and group counts without importing the analysis implementation.
