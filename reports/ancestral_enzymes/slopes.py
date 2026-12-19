"""Check local decay with and without an increase in total allowable slope."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from holdouts import KEY, features, projections
from standard import BASES, components, score, sisters, urn, urn_profiles
from calibration import Fit, calibrate
from coupling import allocation_gain

HERE = Path(__file__).resolve().parent
LIMIT = np.log(100.)
TERMS = ['contact', 'sequence', 'shuffle']
SCHEMES = ['free', 'common', 'fixed']


def along_line(y, e, x, initial, direction, end):
    """Minimize the conditional loss for beta = initial + t * direction, 0 <= t <= end."""
    initial, direction = np.asarray(initial), np.asarray(direction)
    keep = x[0] >= 0.
    exposure = np.where(keep, e, 0.)
    total = exposure.sum(axis=0)
    data = np.where(keep & (total > 0.), y, 0.)
    site_mass = data.sum(axis=0)
    v = sum(a * b for a, b in zip(direction, x, strict=True))
    offset = sum(a * b for a, b in zip(initial, x, strict=True))
    weights = exposure * np.exp(-offset)
    observed = np.einsum('ij,ij->', data, v)

    def derivative(t):
        terms = weights * np.exp(-t * v)
        denominator = terms.sum(axis=0)
        means = np.divide(site_mass, denominator, out=np.zeros_like(total), where=denominator > 0.)
        return observed - np.einsum('ij,ij->j', terms, v) @ means

    if end == 0. or derivative(0.) >= 0.:
        step = 0.
    elif derivative(end) <= 0.:
        step = end
    else:
        step = brentq(derivative, 0., end)
    den = (weights * np.exp(-step * v)).sum(axis=0)
    center = np.divide(den, total, out=np.zeros_like(total), where=total > 0.)
    return Fit(initial + step * direction, center)


def fixed_sum(y, e, x, strength):
    return along_line(y, e, x, [strength, 0.], [-1., 1.], strength)


def fit_models(y, e, x):
    global_x = x['global']
    global_model = calibrate(y, e, [global_x])
    strength = global_model.beta[0]
    doubled = calibrate(y, e, [global_x, global_x])
    direct = along_line(y, e, [global_x], [0.], [1.], 2. * LIMIT)
    # Verify equality of the conditional objective rather than uniqueness
    # of a slope on weakly informative features.
    cells = (global_x >= 0.) & (direct.center > 0.)
    a = doubled.factors([global_x, global_x])
    b = direct.factors([global_x])
    loss = np.sum(y[cells] * np.log(b[cells] / a[cells])) / max(1., y[cells].sum())
    if abs(loss) > 1.e-9:
        raise ArithmeticError(f'Duplicate feature and direct likelihood differ by {loss}.')
    yield 'global', ['global'], global_model
    yield 'twice', ['global', 'global'], doubled
    for term in TERMS:
        keys = ['global', term]
        features = [global_x, x[term]]
        fit = calibrate(y, e, features)
        bound = fixed_sum(y, e, features, LIMIT) if fit.beta.sum() > LIMIT else fit
        fixed = bound if fit.beta.sum() > LIMIT and strength == LIMIT else fixed_sum(y, e, features, strength)
        for scheme, model in zip(SCHEMES, [fit, bound, fixed], strict=True):
            yield scheme + '_' + term, keys, model


def trial(frame, allowed, base, y, x, label, slopes, *, global_sites=None):
    groups = frame[['fold_a', 'fold_b']].to_numpy()
    ids = frame[KEY].to_numpy()
    rows = []
    for job in np.unique(groups[allowed], axis=0):
        train = allowed & ~np.isin(groups, job).any(axis=1)
        test = allowed & (groups == job).all(axis=1)
        assert train.any() and test.any() and not np.isin(ids[test], ids[train]).any()
        observed, original = y[test], base[test]
        maps = {k: v[train] for k, v in x.items()}
        values = {}
        for name, keys, fit in fit_models(y[train], base[train], maps):
            terms = [x[k][test] for k in keys]
            pred = original * fit.factors(terms)
            if name == 'global' and global_sites is not None:
                global_sites[test] = pred
            prefix = label + ':' + name
            values[prefix] = pred.sum(axis=1)
            values[prefix + ':allocation'] = allocation_gain(observed, original, pred)
            slopes.append(dict(fold_a=job[0], fold_b=job[1], baseline=label, model=name, train=train.sum(),
                               test=test.sum(), total=fit.beta.sum(), first=fit.beta[0],
                               second=fit.beta[-1] if len(keys) == 2 else 0.))
        rows.append(pd.DataFrame(values, index=np.flatnonzero(test)))
    fitted = pd.concat(rows, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(fitted.index, frame.index[allowed])
    return fitted


def estimate(root, standard):
    cb, y, codon, g, data, _, _ = projections(root, by_destination=True)
    pairs = cb[KEY].to_numpy()
    x = features(data.aa_parent[data.aa_rows], pairs, pd.read_table(root / 'contacts.tsv'))
    train = g['_asrv_training_ids']
    empirical = urn_profiles(g, data, train, urn._fit(data, train).n_rate)
    allowed = ~sisters(pairs, data.parents)
    out, slopes = [], []
    for label, u in zip(BASES, [codon, empirical], strict=True):
        base, _ = components(u, pairs)
        cb[label] = base.sum(axis=1)
        predictions = trial(cb, allowed, base, y, x, label, slopes)
        frame = pd.concat([cb[allowed], predictions], axis=1, verify_integrity=True)
        models = ['none', 'global', 'twice', *[s + '_' + t for s in SCHEMES for t in TERMS]]
        for subset, block in [('non_sister', frame), ('terminal_non_sister', frame[frame.terminal])]:
            band = np.searchsorted(block.dist_bl.quantile([.25, .5, .75]).to_numpy(), block.dist_bl)
            for model in models:
                out.append(dict(dataset=root.name, subset=subset, **score(block, band, label, model)))
    frame = pd.DataFrame(out)
    keys = ['baseline', 'subset', 'model']
    names = {'none': 'none', 'global': 'decay_global', 'free_contact': 'decay_global+contact'}
    old = pd.read_table(standard).set_index(keys)
    part = frame[frame.model.isin(names)].copy()
    part['model'] = part.model.map(names)
    part = part.set_index(keys)
    check = ['pairs', 'expected_n', 'ratio', 'q1', 'q2', 'q3', 'q4', 'count_gain', 'allocation_gain', 'odds_gain']
    np.testing.assert_allclose(part[check], old.loc[part.index, check], rtol=1.e-9, atol=1.e-12, equal_nan=True)
    return frame, pd.DataFrame(slopes).assign(dataset=root.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path)
    parser.add_argument('standard', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    panel = pd.read_table(HERE / 'manifest.tsv')
    genes = ['PEPC', 'PGK'] if args.controls else list(panel[panel.status == 'included'].gene)
    out = args.out.resolve()
    out.mkdir(exist_ok=args.resume)
    frames, fits = [], []
    for gene in genes:
        root = args.fits.resolve() / gene
        source = args.standard.resolve() / (gene + '.tsv')
        dest = out / (gene + '.tsv')
        coefs = out / (gene + '.slopes.tsv')
        if not dest.exists():
            with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / (gene + '.log')).open('w') as log, \
                    redirect_stdout(log), redirect_stderr(log):
                result, fitted = estimate(root, source)
                fitted.to_csv(coefs, sep='\t', index=False, float_format='%.17g')
                partial = Path(tmp) / dest.name
                result.to_csv(partial, sep='\t', index=False, na_rep='NA', float_format='%.17g')
                partial.replace(dest)
        frame, fit = pd.read_table(dest), pd.read_table(coefs)
        if len(frame) != 48 or set(frame.dataset) != {gene} or len(fit) != 330 or set(fit.dataset) != {gene}:
            raise ValueError(f'Unexpected score or fit count for {gene}.')
        frames.append(frame)
        fits.append(fit)
        print(gene, len(fit), 'fits, original results verified.', flush=True)
    for key, dfs in [('genes', frames), ('fits', fits)]:
        pd.concat(dfs).to_csv(out / (key + '.tsv'), index=False, sep='\t', float_format='%.17g', na_rep='NA')


if __name__ == '__main__':
    main()
