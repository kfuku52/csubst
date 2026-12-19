"""Compare map-independent controls with and without packing and with matched coverage."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from all_sites import BASES, registry
from predict_all_sites import METHODS, OBJECTIVES, PANELS
from evaluate_composition import METRICS, QUARTILES, contrast, dispersion, validate

TESTS = [('global', 'none'), ('global', 'matched')]
for prefix in OBJECTIVES:
    TESTS.extend((prefix + '_VAP', key) for key in ['global', prefix + '_VA', prefix + '_VAS'])
    TESTS.append((prefix + '_VA', 'global'))
FULL = ['global', *METHODS]
MATCH = {'site': 'wide', 'pair': 'pair'}
CHECK = ['pairs', 'observed_n', 'observed_s', 'expected_n', 'expected_s', *QUARTILES,
         'count_gain', 'allocation_gain', 'odds_gain', 'abs_log_ratio']


def controls(table, previous, keys):
    for model, source in [('none', 'raw'), ('matched', 'global')]:
        current = table[table.model == model].set_index(keys).sort_index()
        old = previous[previous.model == source].set_index(keys).sort_index()
        pd.testing.assert_frame_equal(current[CHECK], old[CHECK], check_exact=False, rtol=1.e-9, atol=1.e-12)


def load(root, panel, previous, digest):
    folder = root / ('all-' + panel)
    if (folder / 'settings.txt').read_text() != panel + '\n' + digest + '\n':
        raise ValueError('Incompatible coefficients or panel.')
    genes, _ = registry(panel)
    frame = pd.concat([pd.read_table(folder / (gene + '.tsv')) for gene in genes], ignore_index=True)
    wanted = pd.MultiIndex.from_product([genes, BASES, ['none', 'matched', *FULL]])
    fields = ['dataset', 'baseline', 'model']
    if (frame.duplicated(fields).any() or set(frame.set_index(fields).index) != set(wanted)
            or set(frame.panel) != {panel}):
        raise ValueError('Incomplete all-site comparison.')
    validate(frame[frame.model.isin(FULL)], panel, genes, methods=FULL)
    for _, group in frame.groupby(fields[:2]):
        for k in ['pairs', 'observed_n', 'observed_s', 'expected_s']:
            np.testing.assert_allclose(group[k], group[k].iloc[0], rtol=1.e-12)
    controls(frame, previous, fields[:2])
    q = frame[QUARTILES].to_numpy()
    logs = np.log(q, out=np.full_like(q, np.nan), where=q > 0.)
    return genes, frame.assign(profile_rms=dispersion(logs)[:, 0])


def interactions(genes, frame, old):
    """Compare the gain from P at all sites to the gain from P on matched coverage."""
    old = old.assign(joint_gain=old.allocation_gain + old.count_gain)
    index = ['dataset', 'baseline']
    deltas = []
    for objective, previous in MATCH.items():
        for label, source, prefix in [('all', frame, objective), ('restricted', old, previous)]:
            left, right = [source[source.model == prefix + '_' + k].set_index(index)[METRICS] for k in ['VAP', 'VA']]
            if (not left.index.is_unique or not left.index.equals(right.index)
                    or len(left) != len(genes) * len(BASES)):
                raise ValueError('Mismatched assignments in the comparison of coverage.')
            delta = (left - right).reset_index()
            deltas.append(delta.assign(model=label + '_' + objective))
    pairs = [('all_' + key, 'restricted_' + key) for key in OBJECTIVES]
    output = pd.DataFrame(contrast(pd.concat(deltas), genes, pairs))
    for k in ['model_mean', 'control_mean']:
        output.loc[output.metric.isin(['abs_log_ratio', 'profile_rms']), k] *= -1.
    return output


def summarize(args):
    old = pd.read_table(args.overview)
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    tables = {'genes': [], 'contrasts': [], 'interactions': [], 'sensitivity': []}
    for panel in args.panels:
        previous = old[old.panel == panel]
        genes, frame = load(args.root, panel, previous, digest)
        tables['genes'].append(frame)
        tables['contrasts'].append(pd.DataFrame(contrast(frame, genes, TESTS)).assign(panel=panel))
        tables['interactions'].append(interactions(genes, frame, previous).assign(panel=panel))
        folder = Path(__file__).resolve().parents[1] / ('ancestral_' + panel)
        status = pd.read_table(folder / 'quality.tsv')
        if sorted(status.gene) != genes:
            raise ValueError('Wrong quality diagnostics.')
        keep = sorted(status.loc[status[['nonfinite', 'warning_lines']].eq(0).all(axis=1), 'gene'])
        if keep and len(keep) < len(genes):
            sample = frame[frame.dataset.isin(keep)]
            tables['sensitivity'].append(pd.DataFrame(contrast(sample, keep, TESTS)).assign(panel=panel))
    args.out.mkdir()
    for title, grouped in tables.items():
        if not grouped:
            continue
        table = pd.concat(grouped)
        table = table[['panel', *table.columns.drop('panel')]]
        table.to_csv(args.out / ('all_' + title + '.tsv'), sep='\t', index=False, float_format='%.10g',
                     na_rep='NA')
        print(title, len(table), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ['root', 'weights', 'overview', 'out']:
        parser.add_argument(field, type=Path)
    parser.add_argument('--panels', choices=PANELS, nargs='+', default=PANELS)
    summarize(parser.parse_args())
