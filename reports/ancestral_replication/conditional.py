"""Evaluate the fixed structural tilt within site strata and with one normalizer per test fold."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_sidechain'))
from smooth import background, coordinates
from scores import score
from site_background import GAMMA, contrasts, tilt
from coupling import allocation_gain

HERE = Path(__file__).resolve().parent
PANELS = ('enzymes', 'taxa', 'replication')
MAPS = ('matched', 'variability', 'packing', 'joint', 'degree', 'fine', 'sequence')


def geometry(xyz):
    d = cdist(xyz, xyz)
    idx = np.arange(len(xyz))
    ok = np.isfinite(d) & (np.abs(idx[:, None] - idx) > 2)
    if (d[ok] <= 0.).any():
        raise ValueError('A nonlocal residue has zero separation.')
    wcn = np.divide(1., d**2, out=np.zeros_like(d), where=ok).sum(axis=1)
    degree = (ok & (d <= 8.)).sum(axis=1)
    return wcn, degree


def groups(tv, valid, train, available, wcn, degree):
    count = valid[train].sum(axis=0)
    total = np.einsum('pi,p->i', np.where(valid, tv, 0.), train.astype(float))
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    if np.any(available & (count == 0)):
        raise ValueError('A site with offsets must have parent support.')
    # The sequence-only control averages the available neighbors within
    # two alignment positions. It does not require structural mapping.
    kernel = np.array([1., 1., 0., 1., 1.])
    size = np.convolve(np.pad((count > 0).astype(float), 2), kernel, mode='valid')
    local = np.convolve(np.pad(mean, 2), kernel, mode='valid')
    local = np.divide(local, size, out=np.zeros_like(mean), where=size > 0)

    def bins(a, n, mask=available):
        if not mask.any():
            return np.zeros(len(a), dtype=int)
        cuts = np.quantile(a[mask], np.arange(1, n) / n)
        return np.searchsorted(cuts, a)

    variability, packing = bins(mean, 4), bins(wcn, 4)
    combined = 4 * variability + packing
    sequence = np.where(size > 0, bins(local, 4, available & (size > 0)), 4)
    return dict(matched=np.zeros_like(variability), variability=variability, packing=packing, joint=combined,
                degree=4 * variability + bins(degree, 4), fine=8 * bins(mean, 8) + bins(wcn, 8),
                sequence=5 * combined + sequence)


def conditioned(obs, base, means, support, partition):
    """Allocation log gains for both orientations and mass with at least two choices."""
    if partition.shape != (base.shape[1],) or support.shape != base.shape or means.shape != (2, base.shape[1]):
        raise ValueError('Incompatible conditional allocation dimensions.')
    stride = int(partition.max()) + 1
    groups = (np.arange(len(base))[:, None] * stride + partition).ravel()

    def grouped(a):
        return np.bincount(groups, weights=a.ravel(), minlength=stride * len(base))

    e, y = np.where(support, base, 0.), np.where(support, obs, 0.)
    masses, observed, choices = grouped(e), grouped(y), grouped(e > 0.)
    active = observed > 0.
    informative = observed[choices >= 2].sum()
    if ((base <= 0.) & (obs > 0.)).any():
        return np.full(2, np.nan), informative
    gain = GAMMA * means @ y.sum(axis=0)
    for i, mean in enumerate(means):
        weighted = grouped(e * np.exp(GAMMA * mean))
        gain[i] -= observed[active] @ np.log(weighted[active] / masses[active])
    return gain, informative


def evaluate(cb, y, profiles, tv, valid, xyz):
    field = contrasts(tv, valid, xyz)
    wcn, degree = geometry(xyz)
    group = cb[['fold_a', 'fold_b']].to_numpy()
    factors = np.ones_like(field.effect)
    fold_scale = {base: np.ones((2, len(cb))) for base in profiles}
    gain = {base: np.zeros((len(MAPS), 2)) for base in profiles}
    informative = {base: np.zeros(len(MAPS)) for base in profiles}
    supported = np.zeros(y.shape, dtype=bool)
    for job in np.unique(group, axis=0):
        train = ~np.isin(group, job).any(axis=1)
        test = (group == job).all(axis=1)
        means, count = field.training(train)
        mask = field.support[test] & (count > 0)
        supported[test] = mask
        parts = groups(tv, valid, train, count > 0, wcn, degree)
        factors[:, test] = np.where(mask[None, :, :], np.exp(GAMMA * means[:, None, :]), 1.)
        for label, profile in profiles.items():
            base, obs = profile[test], y[test]
            for i, mean in enumerate(means):
                _, fold_scale[label][i, test] = tilt(base, mean, mask)
            for j, kind in enumerate(MAPS):
                values, matched = conditioned(obs, base, means, mask, parts[kind])
                gain[label][j] += values
                informative[label][j] += matched

    band = np.searchsorted(cb.dist_bl.quantile([.25, .5, .75]).to_numpy(), cb.dist_bl)
    rows, conditional = [], []
    mass = y.sum()
    for label, profile in profiles.items():
        total = profile.sum()
        for j, kind in enumerate(MAPS):
            score_gain = gain[label][j] / mass if mass else [np.nan, np.nan]
            conditional.append(dict(baseline=label, condition=kind, pairs=len(cb), observed_n=mass,
                                    supported=y[supported].sum() / mass if mass else np.nan,
                                    informative=informative[label][j] / mass if mass else np.nan,
                                    actual=score_gain[0], swap=score_gain[1]))
        data = cb.copy()
        data[label] = profile.sum(axis=1)
        rows.append(score(data, band, label, 'none'))
        for i, suffix in enumerate(['', '_swap']):
            proposal = profile * factors[i]
            gene_factor = total / proposal.sum() if total > 0. else 1.
            reference = allocation_gain(y, profile, proposal)
            for name, scale in [('gene', gene_factor), ('fold', fold_scale[label][i, :, None])]:
                key = label + ':' + name + suffix
                new = proposal * scale
                data[key] = new.sum(axis=1)
                data[key + ':allocation'] = allocation_gain(y, profile, new)
                np.testing.assert_allclose(data[key + ':allocation'], reference, rtol=1.e-10, atol=1.e-12)
                np.testing.assert_allclose(data[key].sum(), total, rtol=1.e-12, atol=1.e-13)
                if name == 'fold':
                    for job in np.unique(group, axis=0):
                        use = (group == job).all(axis=1)
                        np.testing.assert_allclose(data.loc[use, key].sum(), profile[use].sum(),
                                                   rtol=1.e-12, atol=1.e-13)
                rows.append(score(data, band, label, name + suffix))
    return pd.DataFrame(rows), pd.DataFrame(conditional)


def study(fits, folder, panel, available):
    registry = pd.read_table(HERE.parent / ('ancestral_' + panel) / 'manifest.tsv').set_index('gene')
    coords = registry if panel != 'taxa' else pd.read_table(HERE.parent / 'ancestral_enzymes/manifest.tsv').set_index('gene')
    for gene in sorted(registry.index[registry.status == 'included']):
        root = fits / gene
        if available and not (root / 'complete').exists():
            continue
        target = folder / (gene + '.tsv')
        if not target.exists():
            with TemporaryDirectory(dir=folder) as tmp, chdir(tmp), (folder / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                cb, obs, predictions, tv, valid = background(root)
                xyz = coordinates(root, coords, obs.shape[1])
                scores, conditioned = evaluate(cb, obs, predictions, tv, valid, xyz)
                partial = Path(tmp) / target.name
                for output, data in [(folder / (gene + '.conditional.tsv'), conditioned), (partial, scores)]:
                    data.assign(dataset=gene, panel=panel).to_csv(output, sep='\t', index=False,
                                                                 na_rep='NA', float_format='%.17g')
                partial.replace(target)
        print(gene, 'conditional comparisons ready', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', choices=PANELS)
    parser.add_argument('fits', type=Path)
    parser.add_argument('folder', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--available', action='store_true')
    mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=args.resume or args.available)
    study(args.fits.resolve(), args.folder.resolve(), args.panel, args.available)
