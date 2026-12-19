"""Recompute the two earlier studies' predictions through the enzyme-panel implementation."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from holdouts import BASES, KEY, MODELS, run
from evaluate import EXT, arguments

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'ancestral_neighborhood'


def setup(root):
    name = root.name
    source = HERE.parents[1] / 'csubst/dataset'
    root.mkdir()
    (root / 'iqtree').mkdir()
    shutil.copyfile(source / f'{name}.alignment.fa', root / 'tips.fa')
    shutil.copyfile(source / f'{name}.tree.nwk', root / 'tree.nwk')
    shutil.copyfile(PREVIOUS / (name + '.contacts.tsv'), root / 'contacts.tsv')
    for ext in EXT:
        shutil.copyfile(source / f'{name}.alignment.fa.{ext}', root / 'iqtree' / f'reference.{ext}')
    args = arguments(root / 'tips.fa', root / 'tree.nwk', root / 'iqtree/reference.iqtree')
    tables = []
    for method in ['urn', 'codon_model']:
        if method == 'codon_model':
            args[args.index('urn')] = method
            i = args.index('--asrv')
            del args[i:i+2]
        with (root / f'{method}.log').open('w') as log:
            subprocess.run([sys.executable, '-m', 'csubst', *args, '--outdir', method],
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        tables.append(pd.read_table(root / method / 'csubst_cb_2.tsv').sort_values(KEY))
    urn, codon = tables
    np.testing.assert_array_equal(urn[KEY], codon[KEY])
    cb = urn[KEY + ['dist_bl', 'OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe']].copy()
    cb['codon'] = codon.ECNany2spe.to_numpy()
    cb['codon_ECS'] = codon.ECSany2spe.to_numpy()
    cb.to_csv(root / 'counts.tsv', sep='\t', index=False)
    (root / 'complete').write_text('bundled\t892\n')


def compare(name, results):
    from scores import summarize_gene
    ref = pd.read_table(PREVIOUS / 'summary.tsv')
    expected = ref[(ref.dataset == name) & (ref.subset.isin(['all', 'terminal'])) &
                   ref.baseline.isin(BASES) & ref.model.isin(['none', *MODELS])]
    actual = pd.DataFrame(summarize_gene(name, results))
    key = ['dataset', 'subset', 'baseline', 'model']
    columns = ['pairs', 'q1', 'q2', 'q3', 'q4', 'ratio', 'count_gain', 'odds_gain', 'allocation_gain']
    x = expected.set_index(key).sort_index()[columns]
    y = actual.set_index(key).sort_index().loc[x.index, columns]
    assert len(x) == 2 * len(BASES) * (1 + len(MODELS))
    np.testing.assert_allclose(x.to_numpy(), y.to_numpy(), atol=1.e-10, rtol=1.e-9)
    print(name, len(x), 'earlier summary rows verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(exist_ok=args.compare_only)
    for protein in ['PGK', 'PEPC']:
        if not args.compare_only:
            setup(work / protein)
            run(work / protein, work / (protein + '-pred'))
    for protein in ['PGK', 'PEPC']:
        compare(protein, work / (protein + '-pred'))
