"""Weighted endpoints and shared-group bootstrap intervals."""
from __future__ import annotations

import numpy as np

METRICS = (
    'Accuracy', 'AccuracyChange', 'SwitchRate', 'CorrectToWrong',
    'WrongToCorrect', 'WrongWrongSwitch', 'CorrectToWrongConditional',
    'WrongToCorrectConditional', 'MacroAUROC', 'Brier', 'Confidence',
    'Margin', 'BPP', 'ByteSaving', 'GroupAnySwitch',
    'TopSwitchDestinationShare', 'SwitchDestinationHHI', 'ReferencePredictionHHI',
)


def divide(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.asarray(a, dtype=float) / np.asarray(b, dtype=float)


def weighted_auc(y, score, weights):
    """Exact weighted AUROC with half credit for ties; one-class draws are NaN."""
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(score).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('AUROC requires finite scores and nonnegative finite weights.')
    order = np.argsort(score, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    positive = np.add.reduceat(weights[:, order] * y[order], starts, axis=1)
    negative = np.add.reduceat(weights[:, order] * ~y[order], starts, axis=1)
    numerator = (positive * (np.cumsum(negative, axis=1) - .5 * negative)).sum(axis=1)
    return divide(numerator, positive.sum(axis=1) * negative.sum(axis=1))


def predictions(entry):
    scores = entry['Scores']
    threshold = float(entry['Threshold'])
    if np.isfinite(threshold):
        return (scores[:, 1, :] >= threshold).astype(np.int16)
    return scores.argmax(axis=1)


def endpoint_arrays(entry, group_index, counts, base_weight):
    """Return (observed+bootstrap, level, metric), retaining the saved estimands."""
    y = entry['TruthIndex']
    score = entry['Scores']
    p = predictions(entry)
    n, k, levels = score.shape
    selected = np.asarray(base_weight) > 0
    gi = np.asarray(group_index)
    group_count = counts.shape[1]
    multiplicity = np.vstack([np.ones((1, group_count)), counts])
    active = np.flatnonzero(selected)
    weights = multiplicity[:, gi[active]] * np.asarray(base_weight)[active]
    denominator = weights.sum(axis=1)
    reference_correct = p[:, 0] == y
    correct = p == y[:, None]
    switched = p != p[:, :1]
    ctw = reference_correct[:, None] & ~correct
    wtc = ~reference_correct[:, None] & correct
    ww = ~reference_correct[:, None] & ~correct & switched
    if not np.array_equal(correct.astype(int)-reference_correct[:, None], wtc.astype(int)-ctw):
        raise AssertionError('Paired accuracy identity failed.')
    if not np.array_equal(switched, ctw | wtc | ww):
        raise AssertionError('Switch decomposition failed.')
    result = np.full((len(multiplicity), levels, len(METRICS)), np.nan)
    def average(v): return divide(weights @ np.asarray(v)[active], denominator[:, None])
    for j, v in enumerate([correct, correct.astype(int)-reference_correct[:, None], switched, ctw, wtc, ww]):
        result[:, :, j] = average(v)
    rc_den = weights @ reference_correct[active]
    rw_den = weights @ ~reference_correct[active]
    result[:, :, 6] = divide(weights @ ctw[active], rc_den[:, None])
    result[:, :, 7] = divide(weights @ wtc[active], rw_den[:, None])
    onehot = np.eye(k)[y]
    result[:, :, 9] = average(((score-onehot[:, :, None])**2).sum(axis=1))
    sorted_score = np.sort(score, axis=1)
    result[:, :, 10] = average(sorted_score[:, -1, :])
    result[:, :, 11] = average(sorted_score[:, -1, :]-sorted_score[:, -2, :])
    result[:, :, 12] = average(entry['BPP'])
    result[:, :, 13] = 1-divide(weights @ entry['Bytes'][active], (weights @ entry['Bytes'][active, 0])[:, None])
    present = np.bincount(gi, selected.astype(float), minlength=group_count) > 0
    group_denominator = multiplicity @ present
    reference_distribution = np.column_stack([divide(weights @ (p[active, 0] == j), denominator) for j in range(k)])
    result[:, :, 17] = (reference_distribution**2).sum(axis=1)[:, None]
    # Class eligibility is determined in the observed weighted cohort. A bootstrap
    # draw missing either class remains undefined, including in the macro mean.
    valid = [j for j in range(k) if np.any(selected & (y == j)) and np.any(selected & (y != j))]
    for level in range(levels):
        if valid:
            aucs = [weighted_auc(y[active] == j, score[active, j, level], weights) for j in valid]
            result[:, level, 8] = np.mean(aucs, axis=0)
        event = np.bincount(gi, (selected & switched[:, level]).astype(float), minlength=group_count) > 0
        result[:, level, 14] = divide(multiplicity @ event, group_denominator)
        dest = np.column_stack([weights @ (switched[active, level] & (p[active, level] == j)) for j in range(k)])
        dest = divide(dest, dest.sum(axis=1)[:, None])
        result[:, level, 15] = np.max(dest, axis=1)
        result[:, level, 16] = (dest**2).sum(axis=1)
    result[denominator == 0] = np.nan
    return result


def interval(values):
    """Linear/type-7 percentile intervals with finite-draw counts."""
    shape = values.shape[1:]
    low = np.full(shape, np.nan)
    high = np.full(shape, np.nan)
    count = np.isfinite(values).sum(axis=0)
    for index in np.ndindex(shape):
        v = values[(slice(None),)+index]
        v = v[np.isfinite(v)]
        if len(v): low[index], high[index] = np.quantile(v, [.025, .975], method='linear')
    return low, high, count
