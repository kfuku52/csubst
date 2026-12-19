"""Allocate raw N expectations over alignment sites while fixing every branch-pair total."""
import numpy as np
import pandas as pd

PREDICTIONS = 'site_predictions.tsv.gz'
SCORES = 'site_scores.tsv'


def allocate(b, y, active, z):
    """Return pairwise expectations and contributions to the conditional log score."""
    if (b.ndim != 2 or not b.shape[1] or b.shape != y.shape or active.shape != b.shape or active.dtype != bool
            or z.shape != (b.shape[1],)
            or not all(np.isfinite(v).all() for v in [b, y, z]) or (b < 0.).any() or (y < 0.).any()):
        raise ValueError('Invalid N profiles, support or site weights.')
    # Form probabilities before multiplying by a tilt to retain very small pair totals.
    total = b.sum(axis=1, keepdims=True)
    probs = np.divide(b, total, out=np.zeros_like(b, dtype=float), where=total > 0.)
    log_weight = np.where(active, z, 0.)
    log_weight -= log_weight.max(axis=1, keepdims=True)
    weights = np.exp(log_weight)
    norm = np.einsum('ij,ij->i', probs, weights)[:, None]
    norm[(total == 0.) | np.all(log_weight == 0., axis=1, keepdims=True)] = 1.
    factor = weights / norm
    if not np.isfinite(factor).all() or (factor <= 0.).any():
        raise ValueError('Invalid normalization of conditional site probabilities.')
    e = b * factor
    np.testing.assert_allclose(e.sum(axis=1), total[:, 0], rtol=1.e-12, atol=0.)
    contribution = y * (log_weight - np.log(norm))
    contribution[(b == 0.) & (y > 0.)] = np.nan
    return e, contribution


def tables(label, b, y, fold, weights, quartile):
    """Summarize expectation-weighted locations over the full set and the four distance bands."""
    if quartile.shape != (len(b),) or not np.isin(quartile, [1, 2, 3, 4]).all():
        raise ValueError('Invalid band assignments.')
    expected, scores = [], []
    for key in ['none', *(k for k in weights if k.startswith('site_'))]:
        name = key.removeprefix('site_')
        if key == 'none':
            e, gain = b, np.where((b == 0.) & (y > 0.), np.nan, 0.)
        else:
            beta = weights[key]
            e, gain = allocate(b, y, fold.active, fold.x[:, :len(beta)] @ beta)
        for band in range(5):
            use = slice(None) if not band else quartile == band
            meta = dict(baseline=label, predictor=name, quartile=str(band) if band else 'all')
            obs = y[use].sum(axis=0)
            pred = e[use].sum(axis=0)
            parts = gain[use].sum(axis=0)
            expected.append(pd.DataFrame(dict(**meta, site=np.arange(1, b.shape[1] + 1), observed_n=obs,
                                              expected_n=pred, log_contribution=parts)))
            value = parts.sum() / obs.sum() if obs.sum() else np.nan
            scores.append(dict(**meta, pairs=len(y[use]), observed_n=obs.sum(), expected_n=pred.sum(),
                               impossible_cells=np.isnan(gain[use]).sum(), allocation_gain=value))
    return pd.concat(expected, ignore_index=True), pd.DataFrame(scores)
