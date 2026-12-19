"""Reconstruct the matched taxon contrasts from the two archived sets of gene records."""
import numpy as np
import pandas as pd

from transfer_validation import BASES, PANEL, REGISTRY, SOURCE, effects, previous


def direct(genes, mammal, other, base, model, control, metric):
    def gain(data):
        key = 'varying_positions' if metric == 'site_after_raw' else 'varying_genes'
        table = data[key]
        table = table[table.baseline == base]
        if key == 'varying_positions':
            columns = table[table.metric == metric].set_index('dataset').loc[genes]
            return (columns[model] - columns[control]).to_numpy()
        columns = table.pivot(index='dataset', columns='model', values=metric).loc[genes]
        return (columns[control] - columns[model]).to_numpy()
    a, b = [gain(data) for data in (mammal, other)]
    return [a, b, b - a]


def main():
    data = {key: pd.read_table(REGISTRY / (key + '.tsv')) for key in [
        'varying_genes', 'varying_positions', 'varying_bands', 'margin_genes', 'margin_sites']}
    genes = sorted(data['varying_genes'].dataset.unique())
    earlier = previous(data, genes)
    reference = pd.read_table(REGISTRY / 'effects.tsv')
    flags = np.zeros((2, len(genes)), dtype=bool)
    current = pd.DataFrame(effects(genes, earlier, data, flags))
    keys = ['panel', 'baseline', 'subset', 'model', 'control', 'metric']
    fields = ['eligible', 'valid', 'wins', 'before', 'after', 'gain', 'low', 'high']
    pd.testing.assert_frame_equal(reference.set_index(keys)[fields], current.set_index(keys)[fields],
                                  check_exact=False, rtol=1.e-8, atol=1.e-9)
    subsets = reference.set_index(keys)
    if not subsets.index.is_unique:
        raise ValueError('Duplicate comparisons.')
    checks = 0
    for label in BASES:
        for model, other, metric in [('contact', 'none', 'abs_log_ratio'), ('capped', 'matched', 'abs_log_ratio'),
                                     ('pair_VAP', 'pair_VA', 'abs_log_ratio'), ('VAP', 'VA', 'site_after_raw'),
                                     ('VAP', 'matched', 'site_after_raw')]:
            gain = direct(genes, earlier, data, label, model, other, metric)
            for threshold in [0, 1, 5]:
                masks = []
                for panel in (earlier, data):
                    rows = panel['varying_bands']
                    keep = rows[rows.baseline == label].set_index('dataset').loc[genes]
                    counts = keep[['observed_n', 'observed_s', 'expected_n', 'expected_s']]
                    masks.append((counts.to_numpy().reshape(len(genes), 4, 4) >= threshold).all(axis=(1, 2)))
                subset = 'floor' + str(threshold) if threshold else 'all'
                for name, delta, mask in zip([SOURCE, PANEL, 'difference'], gain, [*masks, masks[0] & masks[1]],
                                             strict=True):
                    differences = delta[mask]
                    n = len(differences)
                    record = subsets.loc[name, label, subset, model, other, metric]
                    assert n == record.eligible == record.valid and record.wins == (differences > 0.).sum()
                    bounds = [np.nan, np.nan]
                    if n > 1:
                        draws = np.random.default_rng(91183).choice(differences, size=(10000, n))
                        bounds = np.quantile(draws.mean(axis=1), [.025, .975])
                    target = [differences.mean() if n else np.nan, *bounds]
                    np.testing.assert_allclose([record.gain, record.low, record.high], target, atol=1.e-9)
                    checks += 1
    print(len(reference), 'summaries and', checks, 'direct matched resampling comparisons verified.')


if __name__ == '__main__':
    main()
