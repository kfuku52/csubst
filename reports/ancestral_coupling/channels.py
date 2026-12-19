"""Decompose identical near/far ωC contrasts into their N and S channels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from simulation_scores import METHODS, collapse
from panel_score import bounds, frequencies, load_block, measures, summarize_one, weighted_mean, METHODS as DECAY, START

HERE = Path(__file__).resolve().parent
KEY = ['branch_id_1', 'branch_id_2']
COMPONENTS = ['OCN', 'OCS', 'ECN', 'ECS']


def decompose(counts, target):
    """Return signed log errors in N, S and ωC, using identical support for all three."""
    if counts.shape[-2:] != (4, 4):
        raise ValueError('Expected four bins and four count columns.')
    ends = counts[..., [0, 3], :]
    if (ends < 0).any():
        raise ValueError('Negative count in a distance bin.')
    logs = np.log(ends, where=ends > 0, out=np.full(ends.shape, np.nan))
    near, far = logs[..., 0, :], logs[..., 1, :]
    n = (near[..., 0] - near[..., 2]) - (far[..., 0] - far[..., 2]) - target
    s = (near[..., 1] - near[..., 3]) - (far[..., 1] - far[..., 3])
    valid = np.isfinite(n) & np.isfinite(s)
    result = np.stack([n, s, n - s], axis=-1)
    result[~valid] = np.nan
    np.testing.assert_allclose(result[..., 2], measures(counts)[..., 1] - target, rtol=1.e-10, atol=1.e-12)
    return result


def diagnostics(error):
    finite = np.isfinite(error).all(axis=-1)
    valid = error[finite]
    row = dict(samples=len(error), valid=len(valid), undefined=len(error) - len(valid))
    for i, name in enumerate(['n', 's', 'omega']):
        values = valid[:, i]
        row[name + '_mean'] = np.mean(values) if len(valid) else np.nan
        row[name + '_mean_abs'] = np.abs(values).mean() if len(valid) else np.nan
        row[name + '_rms'] = np.sqrt(np.square(values).mean()) if len(valid) else np.nan
    row['twice_product'] = 2 * (valid[:, 0] * valid[:, 1]).mean() if len(valid) else np.nan
    if len(valid):
        np.testing.assert_allclose(row['omega_rms']**2, row['n_rms']**2 + row['s_rms']**2 - row['twice_product'],
                                   rtol=1.e-10, atol=1.e-12)
    return row


def reductions(candidate, control, weights):
    ok = (np.isfinite(candidate) & np.isfinite(control)).all(axis=1)
    np.testing.assert_allclose(candidate[ok, 1], control[ok, 1], rtol=1.e-12, atol=1.e-13)
    delta = np.abs(control) - np.abs(candidate)
    sample = weighted_mean(weights, delta)
    row = dict(paired=ok.sum(), undefined=len(ok) - ok.sum())
    for j, label in [(0, 'n'), (2, 'omega')]:
        lo, hi = bounds(sample[:, j])
        row.update({label + '_reduction': sample[0, j], label + '_low': lo, label + '_high': hi,
                    label + '_wins': (delta[ok, j] > 1.e-12).sum(),
                    label + '_ties': (np.abs(delta[ok, j]) <= 1.e-12).sum()})
    win = delta[ok, 2] > 1.e-12
    row['both_better'] = (win & (delta[ok, 0] > 1.e-12)).sum()
    row['omega_better_n_worse'] = (win & (delta[ok, 0] < -1.e-12)).sum()
    row['omega_worse_n_better'] = ((delta[ok, 2] < -1.e-12) & (delta[ok, 0] > 1.e-12)).sum()
    return row


def comparisons(names):
    for key in names:
        base, _, effect = key.partition(':')
        if effect in ('decay_contact', 'bounded_contact'):
            yield key, base
            yield key, key.replace('_contact', '_global')
        if effect == 'decay_global+contact':
            yield key, base + ':decay_global'


def describe(tables, units, blocks, weights, **metadata):
    names = list(blocks[0])
    if any(list(b) != names for b in blocks) or len(units) != len(blocks):
        raise ValueError('Methods and units must be paired.')
    counts = np.stack([np.stack(list(block.values())) for block in blocks])
    target = (measures(counts[:, names.index('target')])[:, 1] if 'target' in names else np.zeros(len(units)))
    errors = decompose(counts, target[:, None])
    for col, name in enumerate(names):
        minimum = counts[:, col, [0, 3], :].min(axis=-1)
        row = dict(**metadata, method=name, near_sparse=(minimum[:, 0] < 1).sum(),
                   far_sparse=(minimum[:, 1] < 1).sum(), **diagnostics(errors[:, col]))
        tables['channels'].append(row)
        for unit, block, offset, diffs in zip(units, counts[:, col], target, errors[:, col], strict=True):
            detail = dict(**metadata, method=name, unit=unit, target=offset, n=diffs[0], s=diffs[1], omega=diffs[2])
            for index, band in enumerate(block, 1):
                detail.update({f'q{index}_{k}': v for k, v in zip(COMPONENTS, band, strict=True)})
            tables['counts'].append(detail)
    for a, b in comparisons(names):
        paired = reductions(errors[:, names.index(a)], errors[:, names.index(b)], weights)
        tables['reductions'].append(dict(**metadata, candidate=a, control=b, **paired))


def empirical_block(decay, coupled, terminal):
    same = [*KEY, 'dist_bl', 'terminal', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS', 'N_moment', 'codon']
    pd.testing.assert_frame_equal(decay[same], coupled[same], check_exact=True)
    rows = decay.terminal.to_numpy() if terminal else np.ones(len(decay), dtype=bool)
    distance = decay.dist_bl.to_numpy()[rows]
    band = np.searchsorted(np.quantile(distance, [.25, .5, .75]), distance)

    def totals(e, s='ECSany2spe'):
        data = [decay.OCNany2spe, decay.OCSany2spe, e, decay[s]]
        return np.stack([np.bincount(band, weights=v.to_numpy()[rows], minlength=4) for v in data], axis=1)

    result = {'empirical_all': totals(decay.ECNany2spe)}
    for base in ('N', 'N_moment', 'codon'):
        syn = 'codon_ECS' if base == 'codon' else 'ECSany2spe'
        result[base] = totals(decay[base], syn)
        for model in ('global', 'contact', 'global+contact'):
            result[f'{base}:decay_{model}'] = totals(decay[f'{base}:{model}'], syn)
        if base != 'N':
            for model in ('global', 'contact'):
                result[f'{base}:bounded_{model}'] = totals(coupled[f'{base}:{model}'], syn)
    return result


def observed(directory, coupled, controls, tables):
    if controls:
        genes = ['PEPC', 'PGK']
    else:
        manifest = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv')
        genes = list(manifest[manifest.status == 'included'].gene)
    subsets = {'all': [], 'terminal': []}
    for gene in genes:
        sub = gene + '-pred' if controls else gene
        a = pd.read_table(directory / sub / 'heldout.tsv.gz')
        b = pd.read_table(coupled / gene / 'regular.tsv.gz')
        for name, array in subsets.items():
            array.append(empirical_block(a, b, name == 'terminal'))
    if controls:
        for i, gene in enumerate(genes):
            for subset, blocks in subsets.items():
                describe(tables, [gene], [blocks[i]], np.ones((1, 1)), dataset=gene, subset=subset)
    else:
        weights = frequencies(len(genes), np.random.default_rng(39285), 5000)
        for subset, blocks in subsets.items():
            describe(tables, genes, blocks, weights, dataset='enzymes', subset=subset)


def simulated_block(raw, generating, four):
    if four:
        data = dict(zip(METHODS, collapse(raw, generating), strict=True))
    else:
        data = dict(zip(DECAY, summarize_one(raw, generating)[0], strict=True))
    result = {k: data[k] for k in ('target', 'true_endpoints', 'true_expectations', 'empirical_all',
                                   'N', 'N_moment', 'codon')}
    for key in ('contact', 'global', 'global_contact'):
        result['N_moment:decay_' + key.replace('_', '+')] = data[key]
    if four:
        result['N_internal'] = data['N_internal']
        for base in ('N_moment', 'codon', 'N_internal'):
            for key in ('contact', 'global'):
                result[f'{base}:bounded_{key}'] = data[f'{base}:{key}']
    return result


def simulated(directory, tables):
    config = json.loads((directory / 'panel.json').read_text())
    four = 'starts' in config
    for name in config['names']:
        start = config['starts'][name] if four else START[name] + config['offset']
        seeds = range(start, start + config['seeds'])
        cases = config['scenarios']
        weights = frequencies(len(seeds), np.random.default_rng(start + 3028), 5000)
        blocks = {(case, kind): [] for case in cases for kind in ('generating', 'fitted')}
        for seed in seeds:
            for case, raw in load_block(directory, name, cases, seed, config['model']).items():
                if four and str(raw['source']) != config['source']:
                    raise ValueError('Inconsistent source identifier.')
                for kind in ('fitted', 'generating'):
                    blocks[case, kind].append(simulated_block(raw, kind == 'generating', four))
        for (case, kind), data in blocks.items():
            describe(tables, seeds, data, weights, dataset=name, scenario=case, distance=kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Original holdouts or simulation panel.')
    parser.add_argument('out', type=Path)
    parser.add_argument('--coupled', type=Path, help='Paired holdouts for real data. Omit to analyze simulations.')
    parser.add_argument('--controls', action='store_true', help='Real PEPC and PGK development controls.')
    args = parser.parse_args()
    if args.controls and not args.coupled:
        parser.error('The control genes require --coupled.')
    tables = dict(counts=[], channels=[], reductions=[])
    if args.coupled:
        observed(args.directory, args.coupled, args.controls, tables)
    else:
        simulated(args.directory, tables)
    args.out.mkdir()
    for key, records in tables.items():
        frame = pd.DataFrame(records)
        frame.to_csv(args.out / f'{key}.tsv', sep='\t', index=False, na_rep='NA', float_format='%.12g')
        print(key, len(frame), 'rows')


if __name__ == '__main__':
    main()
