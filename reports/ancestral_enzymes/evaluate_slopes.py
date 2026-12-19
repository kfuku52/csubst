"""Paired gene-level comparisons with matched coefficient constraints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from slopes import BASES, LIMIT, SCHEMES, TERMS
from scores import paired
from distance_profile import QUARTILES, dispersion

CONTRASTS = [('twice', 'global'), ('free_contact', 'twice'), ('fixed_contact', 'free_contact'),
             ('common_contact', 'free_contact')]
for scheme in SCHEMES:
    for control in ['global', scheme + '_sequence', scheme + '_shuffle']:
        CONTRASTS.append((scheme + '_contact', control))


def binding(fit):
    keys = ['dataset', 'baseline', 'fold_a', 'fold_b']
    rows = []
    slopes = fit.pivot(index=keys, columns='model', values='total')
    if not np.isfinite(slopes).all().all() or not (slopes >= 0.).all().all():
        raise ValueError('Invalid or missing slope.')
    for term in TERMS:
        np.testing.assert_allclose(slopes['fixed_' + term], slopes['global'], rtol=0., atol=1.e-13)
        np.testing.assert_allclose(slopes['common_' + term], np.minimum(LIMIT, slopes['free_' + term]),
                                   rtol=0., atol=1.e-13)
    for (base, name), group in fit.groupby(['baseline', 'model']):
        maximum = 2. * LIMIT if name == 'twice' or name.startswith('free_') else LIMIT
        if (group.total > maximum + 1.e-12).any():
            raise ValueError('Upper limit exceeded.')
        rows.append(dict(baseline=base, model=name, fits=len(group), mean_total=group.total.mean(),
                         mean_local=group.second.mean() if '_' in name else 0.,
                         zero=(group.total == 0.).sum(),
                         at_limit=np.isclose(group.total, maximum, rtol=0., atol=1.e-12).sum(),
                         above_single_limit=(group.total > LIMIT + 1.e-12).sum()))
    return pd.DataFrame(rows)


def compare(data):
    if data.duplicated(['dataset', 'subset', 'baseline', 'model']).any():
        raise ValueError('Unexpected duplicate score.')
    values = pd.DataFrame(paired(data, contrasts=CONTRASTS, baselines=BASES))
    more = data.copy()
    w = data[QUARTILES].to_numpy()
    logs = np.log(w, out=np.full_like(w, np.nan), where=w > 0.)
    more['abs_log_ratio'] = dispersion(logs)[:, 0]
    # Use the same paired reductions, with the RMS as the loss.
    rms = pd.DataFrame(paired(more, contrasts=CONTRASTS, baselines=BASES))
    rms = rms[rms.metric == 'abs_log_ratio'].assign(metric='profile_rms')
    return pd.concat([values, rms], ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    frame = pd.read_table(args.root / 'genes.tsv')
    slopes = pd.read_table(args.root / 'fits.tsv')
    panel = pd.read_table(Path(__file__).with_name('manifest.tsv'))
    genes = {'PEPC', 'PGK'} if args.controls else set(panel.loc[panel.status == 'included', 'gene'])
    if set(frame.dataset) != genes or set(slopes.dataset) != genes:
        raise ValueError('Unexpected set of proteins.')
    stats = binding(slopes)
    if not (stats.fits == len(genes) * 15).all():
        raise ValueError('Incomplete slope fits.')
    args.out.mkdir()
    tables = dict(binding=stats, genes=frame)
    if not args.controls:
        tables['contrasts'] = compare(frame)
    for k, v in tables.items():
        v.to_csv(args.out / (k + '.tsv'), sep='\t', index=False, float_format='%.10g', na_rep='NA')
        print(k, len(v), 'rows')
