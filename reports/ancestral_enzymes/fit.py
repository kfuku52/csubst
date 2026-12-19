"""Refit the selected mammalian alignments in fresh directories and verify paired search outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from fit_panel import MODELS, refit
from evaluate import KEY


def fit_one(source, work, model, seed):
    root = work / source.name
    root.mkdir()
    shutil.copyfile(source / 'alignment.fa', root / 'tips.fa')
    for filename in ('tree.nwk', 'contacts.tsv', 'coordinates.npz'):
        shutil.copyfile(source / filename, root / filename)
    refit(root, SimpleNamespace(tree=root / 'tree.nwk'), seed, model)
    urn, codon = [pd.read_table(root / method / 'csubst_cb_2.tsv').sort_values(KEY)
                  for method in ('urn', 'codon')]
    np.testing.assert_array_equal(urn[KEY], codon[KEY])
    same = ['dist_bl', 'OCNany2spe', 'OCSany2spe']
    np.testing.assert_allclose(urn[same], codon[same], rtol=1.e-10, atol=1.e-13)
    np.testing.assert_array_equal(urn.dist_bl, urn.dist_parent_bl)
    cb = urn[KEY + same + ['ECNany2spe', 'ECSany2spe']].copy()
    cb['codon'] = codon.ECNany2spe.to_numpy()
    cb['codon_ECS'] = codon.ECSany2spe.to_numpy()
    cb.to_csv(root / 'counts.tsv', sep='\t', index=False)
    (root / 'complete').write_text(f'{model}\t{seed}\n')
    print('Verified', source.name, len(cb), 'pairs', flush=True)


def fit(source, work, name, model, resume, jobs, *, first_seed=147101, seed_order=None):
    if name:
        selected = [name]
    else:
        table = pd.read_table(source / 'manifest.tsv')
        selected = table[table.status == 'included'].gene.to_list()
    genes = (pd.read_table(Path(__file__).with_name('enzymes.tsv')).gene.to_list()
             if seed_order is None else list(seed_order))
    if len(set(genes)) != len(genes) or not set(selected).issubset(genes):
        raise ValueError('Missing or duplicated genes in the seed order.')
    work.mkdir(exist_ok=resume)
    queue = []
    for gene in selected:
        seed = first_seed + genes.index(gene)
        done = work / gene / 'complete'
        if resume and done.is_file():
            if done.read_text() != f'{model}\t{seed}\n':
                raise ValueError(f'Changed settings for {gene}.')
            for f, target in [('alignment.fa', 'tips.fa'), ('tree.nwk', 'tree.nwk'),
                              ('contacts.tsv', 'contacts.tsv'), ('coordinates.npz', 'coordinates.npz')]:
                if (source / gene / f).read_bytes() != (work / gene / target).read_bytes():
                    raise ValueError(f'Input changed for {gene}.')
            continue
        queue.append((source / gene, work, model, seed))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda job: fit_one(*job), queue))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--gene')
    parser.add_argument('--model', choices=MODELS, default=MODELS[1])
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    fit(args.source.resolve(), args.work.resolve(), args.gene, args.model, args.resume, args.jobs)
