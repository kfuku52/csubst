"""Check one exported comparison from the four counts, independently of the estimation code."""
import argparse
from bisect import bisect_left
import csv
import gzip
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import quantiles

COUNTS = ['OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe']
FILES = {'pairs.tsv.gz', 'summary.tsv', 'contrast.tsv', 'branches.tsv', 'contacts.tsv', 'coefficients.tsv'}
SITE_METHODS = ['site_background', 'site_background_swap']


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f, delimiter='\t')


def indexed(data, fields):
    result = {}
    for row in data:
        key = tuple(row[col] for col in fields)
        if key in result:
            raise ValueError(f'Duplicate key {key}')
        result[key] = row
    return result


def number(text):
    return math.nan if text == 'NA' else float(text)


def check(row, field, expected):
    value = number(row[field])
    if math.isnan(value) and math.isnan(expected):
        return
    if not math.isclose(value, expected, rel_tol=1.e-10, abs_tol=1.e-13):
        raise ValueError(f'Inconsistent {field} at {row.get("baseline")} {row.get("adjustment")}')


def divide(a, b, tolerance):
    if a < tolerance:
        return 0.
    if math.isnan(a):
        return math.nan
    if b == 0.:
        return math.inf
    return a / b


def audit_sites(root, manifest, totals):
    """Check support and column sums independently of the numerical implementation."""
    info = manifest['site_background']
    if (info['width'], info['gamma'], info['swap_seed']) != (8., -4., 73129):
        raise ValueError('Unexpected frozen site settings.')
    if not manifest.get('include_decay') or not manifest.get('unrounded_counts'):
        raise ValueError('Missing site background prerequisites.')
    data = indexed(rows(root / 'sites.tsv'), ['baseline', 'site'])
    bases = {k[0] for k in totals}
    sites = range(1, manifest['structure']['sites'] + 1)
    for base in bases:
        block = [data.pop((base, str(i))) for i in sites]
        global_sum = totals[base, 'decay_global', 'all']
        check(global_sum, 'OCNany2spe', math.fsum(number(row['observed_n']) for row in block))
        for method in ['decay_global', *SITE_METHODS]:
            projected = [number(row[method]) for row in block]
            if any(x < 0. or not math.isfinite(x) for x in projected):
                raise ValueError('Invalid site prediction.')
            value = math.fsum(projected)
            check(totals[base, method, 'all'], 'ECNany2spe', value)
            check(global_sum, 'ECNany2spe', value)
        if sum(int(row['focal_pairs']) for row in block) != info['supported_cells']:
            raise ValueError('Inconsistent site support.')
        for row in block:
            count, focal = int(row['background_pairs']), int(row['focal_pairs'])
            if not 0 <= count <= manifest['training_pairs'] or not 0 <= focal <= manifest['focal_pairs']:
                raise ValueError('Invalid pair count in sites.tsv.')
            for method in SITE_METHODS:
                value = number(row[method + '_mean'])
                if not abs(value) <= 1. or (count == 0 and (value != 0. or focal != 0)):
                    raise ValueError('Invalid background mean or unsupported focal site.')
    if data:
        raise ValueError('Unexpected sites.')


def audit_packing(root, manifest, totals):
    info = manifest['site_packing']
    if (info['directions'] != ['VA', 'VAP', 'VAS'] or info['shuffle_seed'] != 5083
            or info['training_genes'] != (37 if info['omitted'] is None else 36)
            or len(manifest['inputs'].get('packing_weights', '')) != 64):
        raise ValueError('Unexpected packing settings.')
    data = indexed(rows(root / 'packing.tsv'), ['baseline', 'model', 'site'])
    weights = indexed((r for r in rows(root / 'coefficients.tsv') if r['model'].startswith('packing_')),
                      ['baseline', 'model'])
    original = indexed(rows(root / 'sites.tsv'), ['baseline', 'site'])
    sites = range(1, manifest['structure']['sites'] + 1)
    for base in ['codon', 'empirical_all']:
        for direction in info['directions']:
            name = 'packing_' + direction
            fit = weights.pop((base, name))
            beta = {k: number(fit['packing_' + k]) for k in 'VAPS'}
            if (fit['status'] != 'frozen' or any(not abs(v) <= math.log(4.) + 1.e-13
                    or (k not in direction and v != 0.) for k, v in beta.items())):
                raise ValueError('Invalid packing coefficient.')
            block = [data.pop((base, name, str(i))) for i in sites]
            for row in block:
                ranks = {k: number(row['rank_' + k]) for k in beta}
                if any(not abs(x) <= .5 for x in ranks.values()):
                    raise ValueError('Invalid packing rank.')
                check(row, 'log_tilt', math.fsum(beta[k] * x for k, x in ranks.items()))
                source = original[base, row['site']]
                check(row, 'supported_pairs', int(source['focal_pairs']))
                for col in ['observed_n', 'decay_global']:
                    check(row, col, number(source[col]))
                if source['background_pairs'] == '0' and any(ranks.values()):
                    raise ValueError('Nonzero packing rank without training support.')
            for field in ['pooled_n', 'fixed_pair_n']:
                values = [number(row[field]) for row in block]
                if any(v < 0. or not math.isfinite(v) for v in values):
                    raise ValueError('Invalid packing prediction.')
                for method in [name, 'decay_global']:
                    check(totals[base, method, 'all'], 'ECNany2spe', math.fsum(values))
    if data or weights:
        raise ValueError('Unexpected packing records.')
    return 2 * len(info['directions'])


def trait_predictions(root, manifest):
    """Recompute all pair expectations independently from the four exported means."""
    if len(manifest['inputs'].get('pair_weights', '')) != 64:
        raise ValueError('Missing pair coefficients.')
    raw = indexed(rows(root / 'traits.tsv'), ['baseline', 'branch_id_1', 'branch_id_2'])
    fits = indexed((r for r in rows(root / 'coefficients.tsv') if r['model'].startswith('pair_')),
                   ['baseline', 'model'])
    result = {}
    for base in ['codon', 'empirical_all']:
        pairs = [pair for label, *pair in raw if label == base]
        original, x = {}, {}
        for a, b in pairs:
            row = raw.pop((base, a, b))
            original[a, b] = number(row['decay_global'])
            x[a, b] = {k: number(row['mean_' + k]) for k in 'VAPS'}
            if (not 0. <= original[a, b] < math.inf or any(not abs(v) <= .5 + 1.e-13 for v in x[a, b].values())
                    or (original[a, b] == 0. and any(x[a, b].values()))):
                raise ValueError('Invalid pair trait.')
        result[base, 'decay_global'] = original
        for direction in manifest['site_packing']['directions']:
            key = base, 'pair_' + direction
            model = fits.pop(key)
            beta = {k: number(model['packing_' + k]) for k in 'VAPS'}
            if model['status'] != 'direct' or any(not abs(v) <= math.log(100.) + 1.e-13 or
                                                 (k not in direction and v != 0.) for k, v in beta.items()):
                raise ValueError('Invalid pair coefficient.')
            proposed = {p: v * math.exp(math.fsum(x[p][k] * t for k, t in beta.items()))
                        for p, v in original.items()}
            total = math.fsum(proposed.values())
            scale = math.fsum(original.values()) / total if total else 1.
            result[key] = {p: v * scale for p, v in proposed.items()}
    if raw or fits:
        raise ValueError('Unexpected pair trait records.')
    return result


def audit(root):
    manifest = json.loads((root / 'run.json').read_text())
    files = manifest['outputs']
    spatial = 'site_background' in manifest
    packing = 'site_packing' in manifest
    direct = manifest.get('pair_traits', False)
    choices = (FILES | {'mapping.tsv', 'sites.tsv'},) if spatial else (FILES, FILES | {'mapping.tsv'})
    if packing and spatial:
        choices = (choices[0] | {'packing.tsv'},)
    elif packing:
        raise ValueError('Missing packing prerequisites.')
    if direct:
        if not packing:
            raise ValueError('Missing pair trait prerequisites.')
        choices = (choices[0] | {'traits.tsv'},)
    if manifest['status'] != 'complete' or set(files) not in choices:
        raise ValueError('Missing or unexpected result files.')
    for name, expected in files.items():
        with (root / name).open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                raise ValueError(f'Changed output {name}')
    branches = indexed(rows(root / 'branches.tsv'), ['branch_id'])
    focal = {k[0] for k, v in branches.items() if v['focal'] == 'True'}
    training = {k[0] for k, v in branches.items() if v['n_training'] == 'True'}
    background = {k[0] for k, v in branches.items() if v['background'] == 'True'}
    if focal & (training | background) or len(training) != manifest['n_training_branches']:
        raise ValueError('Unexpected training branches.')
    groups = ['baseline', 'adjustment']
    totals = indexed(rows(root / 'summary.tsv'), groups + ['quartile'])
    contrasts = indexed(rows(root / 'contrast.tsv'), groups)
    count = len(contrasts)
    n_bases = 5 if manifest.get('joint_codon') else 3
    n_families = 2 if manifest.get('include_decay') else 1
    expected = n_bases * (9 + (n_families - 1) * 5 + (5 * n_families if manifest.get('profile_odds') else 0))
    if spatial:
        expected += n_bases * len(SITE_METHODS)
        audit_sites(root, manifest, totals)
    if packing:
        expected += audit_packing(root, manifest, totals)
    predictions = trait_predictions(root, manifest) if direct else {}
    if direct:
        expected += len(predictions) - 2
    if count != expected:
        raise ValueError('Wrong comparison count for the requested estimators.')
    return audit_counts(root, manifest, focal, totals, contrasts, predictions)


def audit_counts(root, manifest, focal, totals, contrasts, predictions):
    """Recompute the four pooled counts and distance comparisons for each series of pair estimates."""
    count = len(contrasts)
    tol = manifest['float_tolerance']
    first, references, unadjusted = None, {}, {}
    iterator = groupby(rows(root / 'pairs.tsv.gz'), key=lambda row: (row['baseline'], row['adjustment']))
    for key, batch in iterator:
        base, method = key
        data = indexed(batch, ['branch_id_1', 'branch_id_2'])
        distances = {pair: number(v['dist_bl']) for pair, v in data.items()}
        if first is None:
            first = distances
            d = list(first.values())
            cuts = quantiles(d, method='inclusive') if len(d) > 1 else d * 3
        if distances != first or len(data) != manifest['focal_pairs']:
            raise ValueError(f'Mismatched pairs in {key}.')
        if key in predictions:
            proposed = predictions.pop(key)
            if proposed.keys() != data.keys():
                raise ValueError('Mismatched pairs in traits.tsv.')
            for pair, value in proposed.items():
                check(data[pair], 'ECNany2spe', value)
        if method == 'none':
            references[base] = {pair: tuple(v[c] for c in COUNTS if c != 'ECNany2spe')
                                for pair, v in data.items()}
        bins = {q: [] for q in ['all', '1', '2', '3', '4']}
        for pair, row in data.items():
            band = str(1 + bisect_left(cuts, distances[pair]))
            if not set(pair) <= focal or pair[0] == pair[1] or row['quartile'] != band:
                raise ValueError(f'Invalid pair or distance band at {pair}.')
            if tuple(row[c] for c in COUNTS if c != 'ECNany2spe') != references[base][pair]:
                raise ValueError(f'Unexpected change of observations or S expectation in {key}.')
            n, s, e, es = [number(row[c]) for c in COUNTS]
            estimate = divide(divide(n, e, tol), divide(s, es, tol), tol)
            check(row, 'omegaCany2spe', estimate)
            bins[band].append((n, s, e, es))
            bins['all'].append((n, s, e, es))
        omega = {}
        for q, part in bins.items():
            record = totals.pop((*key, q))
            sums = [math.fsum(v[j] for v in part) for j in range(4)]
            check(record, 'pairs', len(part))
            for col, value in zip(COUNTS, sums, strict=True):
                check(record, col, value)
            n, s, e, es = sums
            omega[q] = (n / e) / (s / es) if s > 0. and e > 0. and es > 0. else math.nan
            check(record, 'omegaCany2spe', omega[q])
        near, far = omega['1'], omega['4']
        ratio = near / far if near > 0. and far > 0. else math.nan
        log_ratio = math.log(ratio)
        if method == 'none':
            unadjusted[base] = abs(log_ratio)
        contrast = contrasts.pop(key)
        for field, expected in [('pooled', omega['all']), ('near', near), ('far', far), ('near_over_far', ratio),
                                ('log_ratio', log_ratio), ('abs_log_reduction', unadjusted[base] - abs(log_ratio))]:
            check(contrast, field, expected)
    if totals or contrasts or predictions or not first:
        raise ValueError('Missing comparison groups.')
    return len(first), count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    for directory in parser.parse_args().directories:
        pairs, models = audit(directory)
        print(directory.name, pairs, 'focal pairs and', models, 'comparisons verified.')
