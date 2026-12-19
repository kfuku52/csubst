"""Recover unformatted pair counts and test the effect of filtering very short edges."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import ete, tree
from holdouts import KEY, arguments, load, matches
from standard import BASES, agreement, components, features, predict, score, sisters, urn_profiles
from unrounded import OBS, URN, codon_projections, projections

HERE = Path(__file__).resolve().parent
PRIMARY = ['none', 'contact', 'global', 'global+contact']
ADDED = ['bounded_global', 'bounded_contact', 'odds_decay_global', 'odds_decay_global+contact',
         'odds_bounded_global', 'odds_bounded_global+contact']
STANDARD = ['none', *['decay_' + v for v in PRIMARY[1:]], *ADDED]


def raw(root, data):
    pairs = data[KEY].to_numpy()
    report, = (root / 'iqtree').glob('*.iqtree')
    args = arguments(root / 'tips.fa', root / 'tree.nwk', report)
    args[args.index('--random_seed')+1] = (root / 'complete').read_text().split()[1]
    args.extend(['--max_arity', '3'])
    expected_n, expected_s = codon_projections(args)
    g, info, rates, n = load(args)
    train = g['_asrv_training_ids']
    if not np.isin(pairs, train).all() or data.duplicated(KEY).any():
        raise ValueError('Unexpected held-out branch IDs.')
    projected, y, codon = projections(g, n, pairs, expected_n, expected_s)
    s = projected[OBS[1]]
    empirical = urn_profiles(g, info, train, rates.n_rate)
    np.testing.assert_allclose(matches(empirical, pairs).sum(axis=1), projected[URN[0]], rtol=1.e-9, atol=1.e-12)
    audit = {}
    for column, updated in projected.items():
        original = data[column].to_numpy()
        np.testing.assert_allclose(updated, original, rtol=1.e-9, atol=1.e-12, err_msg=column)
        if not np.isfinite(updated).all() or (updated < 0).any():
            raise ValueError(f'Invalid unformatted {column}')
        audit['max_abs_' + column] = np.max(np.abs(original - updated))
        audit['positive_at_zero_' + column] = ((original == 0.) & (updated > 0.)).sum()
    observed = data[OBS[1]].to_numpy()
    expected = data[URN[1]].to_numpy()
    bad = (observed > 0) & (expected == 0)
    audit.update(printed_conflicts=bad.sum(), raw_conflicts=((s > 0) & (projected[URN[1]] == 0)).sum(),
                 printed_obs_at_conflict=observed[bad].sum(), raw_obs_at_conflict=s[bad].sum(),
                 raw_exp_at_conflict=projected[URN[1]][bad].sum())
    frame = data.assign(**projected)
    nodes = {int(ete.get_prop(v, 'numerical_label')): v for v in g['tree'].traverse()}
    lengths = np.array([nodes[i].dist or 0. for i in range(len(nodes))])
    check = np.arange(0, len(pairs), max(1, len(pairs) // 20))
    d = [tree.parent_distance(nodes[a], nodes[b]) for a, b in pairs[check]]
    np.testing.assert_allclose(d, frame.dist_bl.to_numpy()[check], atol=1.e-10, rtol=1.e-9)
    frame['sister'] = sisters(pairs, info.parents)
    frame['adequate'] = (lengths[pairs] >= 1. / n.shape[1]).all(axis=1)
    audit.update(pairs=len(pairs), sisters=frame.sister.sum(), at_least_one=((~frame.sister) & frame.adequate).sum())
    return frame, y, codon, empirical, info, audit


def summarize(frame, label, models, name, subset):
    band = np.searchsorted(frame.dist_bl.quantile([.25, .50, .75]).to_numpy(), frame.dist_bl)
    for model in models:
        yield dict(dataset=name, subset=subset, **score(frame, band, label, model))


def estimate(root, prior):
    frame, y, codon, empirical, info, audit = raw(root, prior)
    pairs = frame[KEY].to_numpy()
    rows = list(summarize(frame, 'N', PRIMARY, root.name, 'all'))
    x = features(info.aa_parent[info.aa_rows], pairs, pd.read_table(root / 'contacts.tsv'))
    maps = agreement(x)
    for label, u in zip(BASES, [codon, empirical], strict=True):
        base, gap = components(u, pairs)
        frame[label] = base.sum(axis=1)
        for subset in ['non_sister', 'at_least_one']:
            allowed = ~frame.sister.to_numpy()
            if subset == 'at_least_one':
                allowed &= frame.adequate.to_numpy()
            pred = predict(frame, allowed, label, base, gap, y, maps, x, weights=[])
            block = pd.concat([frame[allowed], pred], axis=1, verify_integrity=True)
            rows.extend(summarize(block, label, STANDARD, root.name, subset))
    return pd.DataFrame(rows), dict(dataset=root.name, **audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--gene', nargs='+')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    panel = pd.read_table(HERE / 'manifest.tsv')
    genes = args.gene or list(panel.loc[panel.status == 'included', 'gene'])
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    frames, audits = [], []
    for gene in genes:
        root = args.fits.resolve() / gene
        dest = out / (gene + '.tsv')
        status = out / (gene + '.audit.tsv')
        if not dest.exists():
            previous = pd.read_table(args.predictions / gene / 'heldout.tsv.gz')
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                result, audit = estimate(root, previous)
                pd.DataFrame([audit]).to_csv(status, sep='\t', index=False, float_format='%.17g')
                partial = Path(tmp) / dest.name
                result.to_csv(partial, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                partial.replace(dest)
        checks = pd.read_table(status)
        scores = pd.read_table(dest)
        assert list(checks.dataset) == [gene] and (scores.dataset == gene).all()
        assert len(scores) == len(PRIMARY) + len(STANDARD) * 4
        frames.append(scores)
        audits.append(checks)
        print(gene, 'conflicts from', checks.printed_conflicts.item(), 'to', checks.raw_conflicts.item(),
              'pairs remaining after both filters', checks.at_least_one.item(), flush=True)
    if not args.gene:
        for key, data in [('genes', frames), ('precision', audits)]:
            pd.concat(data).to_csv(out / (key + '.tsv'), sep='\t', index=False, na_rep='NA', float_format='%.12g')


if __name__ == '__main__':
    main()
