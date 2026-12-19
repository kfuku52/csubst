"""Test whether IQ-TREE's marginal probabilities or site-rate summaries enter these joint analyses."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from holdouts import projections
from evaluate import KEY, arguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_coupling'))
from reconstruct import MODEL, build_inputs, evaluate, prepare, refit, sim, simulate

EXAMPLE = 'FBP1'
SEED = 320029
CASE = 'contact_signal'


def examine(root):
    report, = (root / 'iqtree').glob('*.iqtree')
    text = report.with_suffix('.log').read_text()
    lines = text.splitlines()
    best, = [i for i, v in enumerate(lines) if 'BEST SCORE FOUND' in v]
    warnings = [i for i, v in enumerate(lines) if 'Numerical underflow' in v]
    state = pd.read_table(report.with_suffix('.state'), comment='#')
    prob = state.filter(regex='^p_').to_numpy()
    rate = pd.read_table(report.with_suffix('.rate'), comment='#')
    if prob.shape[1] != 61 or not np.isfinite(rate.to_numpy()).all():
        raise ValueError('Unexpected codon or rate table.')
    invalid = ~np.isfinite(prob).all(axis=1)
    return dict(states=len(state), nonfinite=invalid.sum(), bad_sites=state.Site[invalid].nunique(),
                warning_lines=len(warnings), before_score=sum(pos < best for pos in warnings))


def perturb(folder, kind):
    """Only called on a private copy of the external fit, retaining its headers and input metadata."""
    report, = (folder / 'iqtree').glob('*.iqtree')
    if kind == 'states':
        path = report.with_suffix('.state')
        state = pd.read_table(path, comment='#')
        columns = list(state.filter(regex='^p_'))
        state[columns] = 0.
        state[columns[0]] = 1.
        state['State'] = columns[0].removeprefix('p_')
        table = state
    else:
        path = report.with_suffix('.rate')
        table = pd.read_table(path, comment='#')
        use = [k for k in table if k != 'Site']
        values = table[use].to_numpy()
        assert not np.array_equal(values, values[::-1])
        table[use] = table[use].iloc[::-1].reset_index(drop=True)
    headers = [line for line in path.read_text().splitlines() if line.startswith('#')]
    with path.open('w') as f:
        f.write('\n'.join(headers) + '\n')
        table.to_csv(f, index=False, sep='\t')


def search(src, variant, tree, seed):
    report, = (variant / 'iqtree').glob('*.iqtree')
    args = arguments(variant / 'tips.fa', tree, report)
    args[args.index('--random_seed')+1] = str(seed)
    lengths = []
    for method in ['urn', 'codon']:
        if method == 'codon':
            args[args.index('urn')] = 'codon_model'
            i = args.index('--asrv')
            del args[i:i+2]
        with (variant / (method + '.log')).open('w') as log:
            subprocess.run([sys.executable, '-m', 'csubst', *args, '--outdir', method], cwd=variant,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        output = variant / method
        assert json.loads((output / 'csubst_search_run.json').read_text())['status'] == 'complete'
        assert 'internal posteriors will be recomputed' in (variant / (method + '.log')).read_text()
        expected, actual = [pd.read_table(d / 'csubst_cb_2.tsv').sort_values(KEY).reset_index(drop=True)
                            for d in (src / method, output)]
        pd.testing.assert_frame_equal(expected, actual, check_exact=True)
        lengths.append(len(actual))
    assert lengths[0] == lengths[1]
    return lengths[0]


def project(root):
    with TemporaryDirectory(dir=root) as tmp, chdir(tmp), (root / 'verify.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        _, obs, codon, _, data, n, _ = projections(root, by_destination=True)
        return dict(observed=obs, codon=codon, parents=data.aa_parent, counts=n)


def verify(work, src, name, panel=None):
    sc = None
    if panel is not None:
        build_inputs(work, 'PGK')
        sc = prepare(work, 'PGK')
        src = work / 'original'
        src.mkdir()
        tips, _ = simulate(sc, CASE, SEED)
        sim.write_fasta({v: ''.join(sc.codons[tips[k]]) for k, v in sc.tips.items()}, src / 'tips.fa')
        tree, seed = sc.tree, SEED
        refit(src, sc, seed, MODEL)
        reference = evaluate(src, sc, seed)
        with np.load(panel / 'PGK' / f'{seed}-{CASE}.npz', allow_pickle=False) as original:
            for k, value in reference.items():
                np.testing.assert_array_equal(value, original[k], err_msg=k)
    else:
        seed = int((src / 'complete').read_text().split()[1])
        tree = src / 'tree.nwk'
        copy = work / 'original'
        copy.mkdir()
        for file in ['complete', 'counts.tsv', 'tree.nwk', 'tips.fa']:
            shutil.copyfile(src / file, copy / file)
        shutil.copytree(src / 'iqtree', copy / 'iqtree')
        reference = project(copy)
    info = examine(src)
    print(name, info, flush=True)
    for mode in ['states', 'rates']:
        variant = work / mode
        variant.mkdir()
        shutil.copytree(src / 'iqtree', variant / 'iqtree')
        shutil.copyfile(src / 'tips.fa', variant / 'tips.fa')
        perturb(variant, mode)
        rows = search(src, variant, tree, seed)
        if sc is None:
            for file in ['complete', 'counts.tsv', 'tree.nwk']:
                shutil.copyfile(src / file, variant / file)
            data = project(variant)
        else:
            data = evaluate(variant, sc, seed)
        assert set(data) == set(reference)
        for k, value in reference.items():
            np.testing.assert_array_equal(data[k], value, err_msg=k)
        print(name, mode, rows, 'pairs in both searches and', len(data), 'projected arrays unchanged.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('--gene', default=EXAMPLE)
    parser.add_argument('--panel', type=Path, help='Also replay the R4 PGK simulation and compare stored results.')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        verify(Path(tmp).resolve(), args.fits.resolve() / args.gene, args.gene)
    if args.panel:
        with TemporaryDirectory() as tmp:
            verify(Path(tmp).resolve(), None, f'PGK {SEED} {CASE}', args.panel.resolve())
