"""Audit exact targets and paired controls, independently of fitting ancestors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.linalg import expm

from generator import (FOCAL, SCENARIOS, build_inputs, kernel_means, model, prepare,
                       shared_kernel, sim, simulate)


def check_integral(sc):
    path = sc.tree.parent / 'inputs' / f'{sc.tree.parent.name}.alignment.fa.iqtree'
    _, pi, aa, generators = model(path)
    d = np.array([0., .02, .1, .5, 2.])
    for q, t in zip(generators, sc.transition[sim.TERMINAL_LENGTH], strict=True):
        n, s = sim.feature_kernel(t, aa)
        kernels = np.stack([n @ n.T, s @ s.T, shared_kernel(n), aa[:, None] == aa])
        direct = np.array([(kernels * (pi[:, None] * expm(q * dist))).sum(axis=(1, 2)) for dist in d])
        np.testing.assert_allclose(kernel_means(pi, q, aa, t, d), direct, atol=1.e-14, rtol=1.e-11)
    for choices in sc.neighbors.values():
        for i, neighbors in enumerate(choices):
            assert (np.abs(neighbors - i) > 2).all()
    np.testing.assert_array_equal(sc.truth['signal'][:, 3], sc.truth['drift'][:, 1])
    np.testing.assert_allclose(sc.truth['contact_signal'][:, 3] - sc.truth['contact'][:, 1],
                               sc.truth['drift'][:, 1] - sc.truth['rates'][:, 1], atol=1.e-14)
    for label in SCENARIOS:
        if label not in ('signal', 'contact_signal', 'contact_uniform'):
            np.testing.assert_array_equal(sc.truth[label][:, 1], sc.truth[label][:, 3])


def block(job):
    work, name, seeds = job
    sc = prepare(work, name)
    check_integral(sc)
    rows = []
    for seed in seeds:
        counts = {}
        for scenario in SCENARIOS:
            tips, counts[scenario] = simulate(sc, scenario, int(seed))
            if scenario == 'drift':
                background = tips
            if scenario == 'signal':
                for i in sc.focal:
                    np.testing.assert_array_equal(tips[i], background[i])
                np.testing.assert_array_equal(counts['drift'], counts['signal'])
            if scenario not in ('flat', 'rates', 'common'):
                np.testing.assert_array_equal(counts[scenario][:, 1], counts['rates'][:, 1])
            truth = sc.truth[scenario]
            band = np.searchsorted(np.quantile(truth[:, 0], [.25, .50, .75]), truth[:, 0])
            for group in range(4):
                use = band == group
                n, s = counts[scenario][use].sum(axis=0)
                null, syn, gen = truth[use, 1:].sum(axis=0)
                rows.append((name, seed, scenario, group, n, s, null, syn, gen))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--seeds', type=int, default=512, choices=range(2, 1025), metavar='2-1024')
    args = parser.parse_args()
    jobs = []
    with TemporaryDirectory() as tmp:
        for i, name in enumerate(FOCAL):
            build_inputs(Path(tmp), name)
            seeds = 100000 + 2000 * i + np.arange(args.seeds)
            jobs.extend((Path(tmp), name, chunk) for chunk in np.array_split(seeds, min(args.seeds, args.jobs)))
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = [r for batch in pool.map(block, jobs) for r in batch]
    raw = pd.DataFrame(rows, columns=['name', 'seed', 'scenario', 'quartile', 'N', 'S', 'null', 'syn', 'gen'])
    grouped = raw.groupby(['name', 'scenario', 'quartile'])
    out = grouped[['N', 'S', 'null', 'syn', 'gen']].mean()
    out['replicates'] = grouped.seed.size()
    for label, truth in [('N', 'gen'), ('S', 'syn')]:
        out[label + '_se'] = grouped[label].sem()
        out[label + '_z'] = (out[label] - out[truth]) / out[label + '_se']
    out.to_csv(args.output, sep='\t', float_format='%.10g', mode='x')
    print(out[['N_z', 'S_z']].abs().max())


if __name__ == '__main__':
    main()
