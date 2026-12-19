"""Measure the centered error of the full distance profile, retaining all four quartiles."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_coupling'))
from simulation_scores import METHODS as EXTENDED, collapse
from panel_score import METHODS, START, bounds, frequencies, load_block, log_omega, summarize_one, weighted_mean

QUARTILES = ['q1', 'q2', 'q3', 'q4']
RANK = np.array([3., 1., -1., -3.]) / np.sqrt(20.)
MEASURES = ['total', 'linear', 'remaining']


def dispersion(logs, reference=0.):
    """RMS of centered log residuals and its orthogonal components."""
    x = np.asarray(logs, dtype=float) - reference
    if x.shape[-1] != 4:
        raise ValueError('Each profile must have four bands.')
    x = np.where(np.isfinite(x), x, np.nan)
    x = x - x.mean(axis=-1, keepdims=True)
    linear = x @ RANK
    residual = x - linear[..., None] * RANK
    return np.stack([np.linalg.norm(x, axis=-1), np.abs(linear), np.linalg.norm(residual, axis=-1)], axis=-1) / 2.


def paired(candidate, control, weights):
    delta = control - candidate
    means = weighted_mean(weights, delta)
    for j, metric in enumerate(MEASURES):
        valid = np.isfinite(delta[:, j])
        n = valid.sum()
        lo, hi = bounds(means[:, j])
        yield dict(component=metric, valid=n, undefined=len(delta) - n,
                   candidate_mean=candidate[valid, j].mean() if n else np.nan,
                   control_mean=control[valid, j].mean() if n else np.nan,
                   gain=means[0, j], low=lo, high=hi, wins=(delta[:, j] > 0).sum(),
                   ties=(delta[:, j] == 0).sum())


def contrasts(kind):
    controls = ['none', 'global', 'sequence', 'shuffle']
    if kind == 'bounded':
        controls.append('constant')
    for control in controls:
        yield 'contact', control
    if kind == 'decay':
        yield 'global+contact', 'global'


def enzyme(frame, study, genes, weights):
    def columns(data):
        indexed = data.set_index('dataset')
        if not indexed.index.is_unique or set(indexed.index) != set(genes):
            raise ValueError('Each gene must supply exactly one distance profile per model.')
        values = indexed.loc[genes, QUARTILES].to_numpy()
        logs = np.log(values, out=np.full_like(values, np.nan, dtype=float), where=values > 0)
        return dispersion(logs)

    for subset in ['all', 'terminal']:
        scope = subset if study != 'standard' else ('non_sister' if subset == 'all' else 'terminal_non_sister')
        models = {'decay': ['N', 'N_moment'], 'bounded': ['N_moment'],
                  'standard': ['codon', 'empirical_all']}[study]
        for base in models:
            rows = frame[(frame.baseline == base) & (frame.subset == scope)]
            variants = {k: columns(v) for k, v in rows.groupby('model')}
            for kind in ['decay', 'bounded'] if study == 'standard' else [study]:
                prefix = kind + '_' if study == 'standard' else ''
                for a, b in contrasts(kind):
                    first, second = prefix + a, (prefix + b if b != 'none' else b)
                    for result in paired(variants[first], variants[second], weights):
                        yield dict(study=study, subset=scope, baseline=base, candidate=first, control=second, **result)


def empirical(args):
    meta = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    genes = ['PEPC', 'PGK'] if args.controls else sorted(meta[meta.status == 'included'].gene)
    weights = frequencies(len(genes), np.random.default_rng(91183), 10000)
    for study in ['decay', 'bounded', 'standard']:
        file = getattr(args, study)
        frame = pd.read_table(file)
        if set(frame.dataset) != set(genes):
            raise ValueError(f'Unexpected selection in {file}')
        yield from enzyme(frame, study, genes, weights)


def seed_blocks(folder):
    """Load per-seed, per-method four-count tables in matched order across arms."""
    settings = json.loads((folder / 'panel.json').read_text())
    extended = 'starts' in settings
    methods = EXTENDED if extended else METHODS
    rng = np.random.default_rng(39217 if extended else 75121)
    for name in settings['names']:
        n, cases = settings['seeds'], settings['scenarios']
        weights = frequencies(n, rng, 5000)
        start = settings['starts'][name] if extended else START[name] + settings['offset']
        blocks = {case: [] for case in cases}
        for seed in range(start, start + n):
            for case, raw in load_block(folder, name, cases, seed, settings['model']).items():
                if extended and str(raw['source']) != settings['source']:
                    raise ValueError('Unexpected fit identity.')
                counts = collapse(raw, False) if extended else summarize_one(raw)[0]
                blocks[case].append(counts)
        yield name, methods, {k: np.stack(v) for k, v in blocks.items()}, weights


def simulation(folder):
    for name, methods, blocks, weights in seed_blocks(folder):
        extended = methods == EXTENDED
        for case, counts in blocks.items():
            logs = log_omega(counts)
            rms = dispersion(logs, logs[:, [methods.index('target')]])
            for kind in (['decay', 'bounded'] if extended else ['decay']):
                for base in (['N_moment', 'codon', 'N_internal'] if kind == 'bounded' else ['N_moment']):
                    prefix = base + ':' if kind == 'bounded' else ''
                    for a, b in contrasts(kind):
                        first = prefix + a.replace('+', '_')
                        second = prefix + b if b != 'none' else base
                        for result in paired(rms[:, methods.index(first)], rms[:, methods.index(second)], weights):
                            yield dict(dataset=name, scenario=case, baseline=base, candidate=first,
                                       control=second, **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='source', required=True)
    sim = commands.add_parser('simulation')
    sim.add_argument('folder', type=Path, help='Complete panel from fit_panel.py or reconstruct.py')
    sim.add_argument('output', type=Path)
    real = commands.add_parser('empirical')
    for option in ['decay', 'bounded', 'standard', 'output']:
        real.add_argument(option, type=Path, help='Gene-level TSV' if option != 'output' else 'New summary TSV')
    real.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    rows = simulation(args.folder) if args.source == 'simulation' else empirical(args)
    table = pd.DataFrame(rows)
    table.to_csv(args.output, mode='x', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    print('Scored', len(table), 'paired profile comparisons.')
