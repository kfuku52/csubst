"""Calibrate on non-focal clades and check the effect of using only internal edges for rate training."""
import argparse
from contextlib import chdir, redirect_stdout, redirect_stderr
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from apply_model import adjust, leaf_ids, profiles
from coupling import agreement

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_enzymes'))
from holdouts import KEY, features, projections, run as original

HERE = Path(__file__).resolve().parent
REGULAR = ('N_moment', 'codon')
TERMINAL = ('N_terminal', 'N_internal')


def estimate(root, joint=False):
    cb, y, codon, g, data, n, folds = projections(root, by_destination=True)
    pairs = cb[KEY].to_numpy()
    group = cb[['fold_a', 'fold_b']].to_numpy()
    ids = g['_asrv_training_ids']
    tips = leaf_ids(g['tree'])
    terminal = cb.terminal.to_numpy()
    edges = pd.read_table(root / 'contacts.tsv')
    if joint:
        from joint_context import conditional_agreement
        maps = conditional_agreement(g, data, pairs, edges)
    else:
        maps = agreement(features(data.aa_parent[data.aa_rows], pairs, edges))
    cb['support'] = maps['constant'].mean(axis=1)
    records, controls, coefficients = [], [], []
    for job in np.unique(group, axis=0):
        train = ids[(folds[ids] >= 0) & ~np.isin(folds[ids], job)]
        independent = np.setdiff1d(train, tips)
        use = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        assert np.isin(pairs[use], train).all() and not np.isin(pairs[test], train).any()
        assert not np.isin(pairs[terminal], independent).any()
        branch, moment, _ = profiles(g, data, n, train)
        for sensitivity, container in [(False, records), (True, controls)]:
            score = test & terminal if sensitivity else test
            if not score.any():
                continue
            background = use & terminal if sensitivity else use
            if not background.any():
                raise ValueError(f'Empty background on {job}')
            mask = background | score
            predictions = {}
            local_maps = {k: v[mask] for k, v in maps.items()}
            for label in TERMINAL if sensitivity else REGULAR:
                u, m = branch, moment
                if label == 'codon':
                    u, m = codon, None
                if label == 'N_internal':
                    u, m, _ = profiles(g, data, n, independent)
                col = 'codon_ECS' if label == 'codon' else 'ECSany2spe'
                values, allocation, fit = adjust(label, u, m, pairs[mask], y[mask], cb.OCSany2spe.to_numpy()[mask],
                                                 cb[col].to_numpy()[mask], local_maps, background[mask], score[mask])
                predictions.update(values)
                predictions.update({k + ':allocation': v for k, v in allocation.items()})
                coefficients.extend(dict(gene=root.name, fold_a=job[0], fold_b=job[1], train=background.sum(),
                                         test=score.sum(), **row) for row in fit)
            container.append(pd.DataFrame(predictions, index=np.flatnonzero(score)))
    ordinary = pd.concat(records, verify_integrity=True).sort_index()
    stricter = pd.concat(controls, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(ordinary.index, cb.index)
    np.testing.assert_array_equal(stricter.index, cb.index[terminal])
    np.testing.assert_allclose(ordinary.codon, cb.codon, rtol=1.e-10, atol=1.e-13)
    np.testing.assert_allclose(stricter.N_terminal, ordinary.N_moment[terminal], rtol=1.e-10, atol=1.e-13)
    output = cb.drop(columns='codon')
    return (pd.concat([output, ordinary], axis=1),
            pd.concat([output.loc[terminal], stricter], axis=1), pd.DataFrame(coefficients))


def run(root, out, reference, joint=False):
    if not (root / 'complete').is_file():
        raise ValueError(f'Incomplete fit in {root}')
    if not reference.is_dir():
        original(root, reference)
    logfile = root / ('coupled_joint.log' if joint else 'coupled.log')
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp), logfile.open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        results, control, slopes = estimate(root, joint=joint)
    expected = pd.read_table(reference / 'heldout.tsv.gz')
    np.testing.assert_array_equal(results[KEY], expected[KEY])
    common = ['OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'codon_ECS', 'codon', 'N_moment', 'support']
    np.testing.assert_allclose(results[common], expected[common], rtol=1.e-9, atol=1.e-12)
    out.mkdir()
    for file, frame in [('regular', results), ('strict', control)]:
        frame.to_csv(out / f'{file}.tsv.gz', sep='\t', index=False, na_rep='NA', compression='gzip')
    slopes['context'] = 'joint' if joint else 'overlap'
    slopes.to_csv(out / 'coefficients.tsv', sep='\t', index=False)
    print(root.name, len(results), 'paired rows and', len(control), 'terminal controls', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true', help='Use the check_replay.py fits on PEPC and PGK.')
    parser.add_argument('--joint-context', action='store_true', help='Infer ancestral agreement on the tree.')
    parser.add_argument('--available', action='store_true', help='Evaluate completed fits, skipping already scored genes.')
    args = parser.parse_args()
    source = pd.read_table(HERE.parent / 'ancestral_enzymes' / 'manifest.tsv')
    names = ['PEPC', 'PGK'] if args.controls else source[source.status == 'included'].gene.to_list()
    args.reference.mkdir(exist_ok=True)
    args.out.mkdir(exist_ok=True)
    for gene in names:
        fit = args.fits.resolve() / gene
        dest = args.out.resolve() / gene
        if (dest / 'coefficients.tsv').is_file():
            done = pd.read_table(dest / 'coefficients.tsv', nrows=1)
            previous = 'context' in done and done.context.iloc[0] == 'joint'
            if previous != args.joint_context:
                raise ValueError('Use separate output directories for the two context estimators.')
            continue
        if args.available and not (fit / 'complete').is_file():
            continue
        reference = args.reference.resolve() / (gene + '-pred' if args.controls else gene)
        run(fit, dest, reference, joint=args.joint_context)


if __name__ == '__main__':
    main()
