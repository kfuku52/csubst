"""Replay a within-clade evaluation through the research command on a real prefit and structure."""
import argparse
from contextlib import chdir, redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from audit_output import COUNTS, audit
from estimate import KEY, parser, run
from site_packing import BASES, COLUMNS, DIRECTIONS, SOURCE
from compose import data, registry
from predict_composition import proposed, selections
from traits import NAMES, expected
from evaluate_traits import coefficients
from apply_pairs import SOURCE as PAIR_SOURCE


def compare(root, models, gene, panel, out):
    genes, coords = registry(panel)
    if gene not in genes:
        raise ValueError('Gene missing from the selected panel.')
    root = root / gene
    out.mkdir()
    with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / 'background.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        cb, y, profiles, folds = data(root, coords)
    # The largest within-clade fold is determined by pair counts alone.
    target = cb[cb.fold_a == cb.fold_b].groupby('fold_a').size().idxmax()
    valid = (cb.fold_a != target) & (cb.fold_b != target)
    test = (cb.fold_a == target) & (cb.fold_b == target)
    group, = (f for f in folds if np.array_equal(f.ids, np.flatnonzero(test)))
    for key, keep in [('background', valid), ('focal', test)]:
        ids = np.unique(cb.loc[keep, KEY].to_numpy())
        np.savetxt(out / (key + '.txt'), ids, fmt='%d')
    seed = (root / 'complete').read_text().split()[1]
    report, = (root / 'iqtree').glob('*.iqtree')
    cif = models / (coords.loc[gene, 'pdb'] + '.cif.gz')
    omission = [] if panel == 'replication' else ['--packing_omit_gene', gene]
    result = out / 'result'
    cmd = parser().parse_args(['--alignment_file', str(root / 'tips.fa'),
                               '--rooted_tree_file', str(root / 'tree.nwk'),
                               '--iqtree_prefix', str(report.with_suffix('')), '--seed', seed,
                               '--structure_file', str(cif), '--reference_tip', 'hg38',
                               '--chain', coords.loc[gene, 'chain'], '--outdir', str(result),
                               '--focal', str(out / 'focal.txt'), '--background', str(out / 'background.txt'),
                               '--labels', 'branch_id', '--exclude_sister_pair', 'yes', '--pair_traits', *omission])
    info = run(cmd)
    assert info['iqtree']['provenance_checked'] and info['training_pairs'] == valid.sum()
    assert audit(result) == (test.sum(), 60)
    checked = pd.read_table(result / 'pairs.tsv.gz', converters={k: float for k in COUNTS})
    raw = pd.read_table(result / 'traits.tsv', converters={'mean_' + k: float for k in NAMES})
    table = pd.read_table(SOURCE, converters={k: float for k in COLUMNS})
    direct = pd.read_table(PAIR_SOURCE, converters={k: float for k in NAMES})
    index = cb.loc[test].set_index(KEY).index
    largest = 0.
    for base in BASES:
        pair_weights = dict(coefficients(direct, panel, gene, base))
        site_weights = dict(selections(table, panel, gene, base))
        b = profiles[base]
        x = expected(b[test], group.active, group.x[:, :4])
        measured = raw[raw.baseline == base].set_index(KEY).loc[index]
        np.testing.assert_allclose(measured[['mean_' + k for k in NAMES]], x, rtol=1.e-10, atol=1.e-13)
        baseline = b[test].sum(axis=1)
        expected_n = dict(decay_global=baseline)
        for name in DIRECTIONS:
            z = baseline * np.exp(x @ pair_weights[name])
            expected_n['pair_' + name] = z * (baseline.sum() / z.sum() if z.sum() else 1.)
            local = type(group)(np.arange(len(baseline)), group.x, group.active)
            expected_n['packing_' + name] = proposed(b[test], y[test], [local], site_weights[name])[0]
        s = cb.loc[test, 'codon_ECS' if base == 'codon' else 'ECSany2spe'].to_numpy()
        rows = checked[checked.baseline == base]
        for method, values in expected_n.items():
            current = rows[rows.adjustment == method].set_index(KEY).loc[index]
            np.testing.assert_allclose(current.ECNany2spe, values, rtol=1.e-10, atol=1.e-13)
            np.testing.assert_allclose(current.ECSany2spe, s, rtol=1.e-10, atol=1.e-13)
            np.testing.assert_allclose(current[['OCNany2spe', 'OCSany2spe']],
                                       cb.loc[test, ['OCNany2spe', 'OCSany2spe']], rtol=1.e-10, atol=1.e-13)
            largest = max(largest, np.max(np.abs(current.ECNany2spe - values)))
    print(gene, int(target), int(test.sum()), int(valid.sum()), 'pairs, 14 profiles, max N difference', largest)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ['fits', 'models', 'output']:
        cli.add_argument(key, type=Path)
    cli.add_argument('--panel', choices=['enzymes', 'replication'], default='enzymes')
    cli.add_argument('--gene', default='ALDOA')
    args = cli.parse_args()
    compare(args.fits.resolve(), args.models.resolve(), args.gene, args.panel, args.output.resolve())
