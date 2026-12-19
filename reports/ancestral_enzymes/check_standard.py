"""Check holdout isolation and optionally build independent CSUBST reference tables."""
import argparse
from itertools import combinations
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from standard import KEY, agreement, predict, sisters
from evaluate import arguments


def calibration_inputs():
    rng = np.random.default_rng(8964)
    pairs = np.array(list(combinations(range(10), 2)))
    group = pairs // 2
    cb = pd.DataFrame(pairs, columns=KEY)
    cb[['fold_a', 'fold_b']] = group
    cb['OCSany2spe'] = cb['ECSany2spe'] = .5
    parents = np.array([11, 11, 12, 13, 14, 14, 15, 16, 17, 17])
    allowed = ~sisters(pairs, parents)
    assert pairs[~allowed].tolist() == [[0, 1], [4, 5], [8, 9]]
    shape = len(pairs), 9
    base = rng.uniform(.01, .1, shape)
    gap = rng.uniform(.12, .25, shape)
    x = {key: rng.random(shape) for key in ['contact', 'global', 'shuffle', 'sequence']}
    maps = agreement(x)
    y = base * (1. + maps['contact'])
    label = 'empirical_all'

    def run(which, obs):
        return predict(cb, which, label, base, gap, obs, maps, x, weights=[])

    full = np.ones(len(cb), dtype=bool)
    original = run(allowed, y)
    np.testing.assert_array_equal(original.index, np.flatnonzero(allowed))
    # Extreme counts at sibling pairs must not change any result after filtering.
    changed = y.copy()
    changed[~allowed] *= 100.
    pd.testing.assert_frame_equal(original, run(allowed, changed), check_exact=True)
    column = label + ':bounded_contact'
    assert (run(full, changed).loc[original.index, column] > original[column]).any()
    # Withheld clades cannot inform the fitted predictions, even via other pairs.
    changed = y.copy()
    withheld = np.isin(group, [0, 1]).any(axis=1)
    changed[withheld, 0] *= 60.
    job = cb.index[(group == [0, 1]).all(axis=1)]
    prediction = [k for k in original if not k.endswith(':allocation')]
    assert len(prediction) == 20
    ordinary = predict(cb, allowed, label, base, gap, y, maps, x)
    pd.testing.assert_frame_equal(ordinary, original[ordinary.columns], check_exact=True)
    pd.testing.assert_frame_equal(original.loc[job, prediction], run(allowed, changed).loc[job, prediction],
                                  check_exact=True)
    print('Both fitted adjustments exclude the withheld clades and filtered pairs.', flush=True)


def reference(src, dest):
    dest.mkdir(parents=True)
    for name in ['PGK', 'PEPC']:
        folder = dest / name
        folder.mkdir()
        shutil.copytree(src / name / 'iqtree', folder / 'iqtree')
        for filename in ['tips.fa', 'tree.nwk']:
            shutil.copyfile(src / name / filename, folder / filename)
        args = arguments(folder / 'tips.fa', folder / 'tree.nwk', folder / 'iqtree/reference.iqtree')
        # Exercise production defaults for both the pair filter and the site rates.
        for option in ['--exclude_sister_pair', '--asrv']:
            index = args.index(option)
            del args[index:index+2]
        for method in ['urn', 'codon_model']:
            args[args.index('--expectation_method') + 1] = method
            with (folder / (method + '.log')).open('w') as log:
                subprocess.run([sys.executable, '-m', 'csubst', *args, '--outdir', method],
                               cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(name, method, 'completed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', nargs=2, type=Path, metavar=('CONTROLS', 'OUT'))
    options = parser.parse_args()
    calibration_inputs()
    if options.reference:
        reference(*(p.resolve() for p in options.reference))
