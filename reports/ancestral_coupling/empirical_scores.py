"""Compute gene-level paired gains for capped structural agreement versus matched controls."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from apply_model import METHODS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from empirical import REGULAR, TERMINAL
from scores import paired, score

HERE = Path(__file__).resolve().parent
COMPARISONS = [(k, 'none') for k in METHODS] + [
    ('contact', k) for k in METHODS if k != 'contact'] + [('global', 'constant'), ('global', 'intercept')]


def gene_scores(root):
    regular = pd.read_table(root / 'regular.tsv.gz')
    strict = pd.read_table(root / 'strict.tsv.gz')
    terminal = regular[regular.terminal].reset_index(drop=True)
    common = ['branch_id_1', 'branch_id_2', 'dist_bl', 'OCNany2spe', 'OCSany2spe', 'ECSany2spe']
    pd.testing.assert_frame_equal(terminal[common], strict[common], check_exact=True)
    np.testing.assert_allclose(terminal.N_moment, strict.N_terminal, rtol=1.e-10, atol=1.e-13)
    for subset, bases, data in [('all', REGULAR, regular), ('terminal', REGULAR, terminal),
                                ('strict', TERMINAL, strict)]:
        band = np.searchsorted(data.dist_bl.quantile([.25, .5, .75]).to_numpy(), data.dist_bl)
        for base in bases:
            for method in ['none', *METHODS]:
                row = score(data, band, base, method)
                yield dict(dataset=root.name, subset=subset, **row)


def summarize(work, out, controls):
    out.mkdir()
    table = pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv')
    names = ['PEPC', 'PGK'] if controls else list(table[table.status == 'included'].gene)
    stats = pd.DataFrame([row for gene in names for row in gene_scores(work / gene)])
    stats.to_csv(out / 'genes.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    coefficients = pd.concat([pd.read_table(work / gene / 'coefficients.tsv') for gene in names])
    keys = ['gene', 'baseline', 'model']
    result = coefficients.groupby(keys).agg(splits=('test', 'size'), test=('test', 'sum'),
                                            mean=('coefficient', 'mean'), median=('coefficient', 'median'),
                                            scale=('scale', 'mean'))
    result = result.join(coefficients.groupby(keys + ['status']).size().unstack(fill_value=0))
    result.to_csv(out / 'coefficients.tsv', sep='\t', na_rep='NA', float_format='%.10g')
    if controls:
        print(stats[(stats.subset == 'all') & (stats.baseline == 'N_moment')][
            ['dataset', 'model', 'ratio', 'count_gain', 'allocation_gain']].round(6).to_string(index=False))
        return
    contrasts = pd.DataFrame(paired(stats, contrasts=COMPARISONS, baselines=[*REGULAR, *TERMINAL]))
    contrasts.to_csv(out / 'contrasts.tsv', sep='\t', index=False, na_rep='NA', float_format='%.10g')
    print(contrasts[(contrasts.subset == 'all') & (contrasts.candidate == 'contact') &
                    (contrasts.control == 'global')].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    summarize(args.work, args.out, args.controls)
