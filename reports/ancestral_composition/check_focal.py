"""Audit all-site exports and replay a real clade from independent count projections."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import check_conditional_sites as placement
from focal import BASES, KEY, NAMES, WEIGHTS, common, load_weights, parser, prepare, run
import check_focal_distance as distance
from audit_output import COUNTS, audit_counts, indexed, rows
from all_sites import counts, divergence, parent_distance, structural, unmasked_fold
from check_estimate import PDB, REPO, invalid
from predict_shrinkage import coordinates, setup

FILES = {'pairs.tsv.gz', 'branches.tsv', 'coefficients.tsv', 'calibration.tsv', 'contrast.tsv',
         'summary.tsv', 'scores.tsv', 'sites.tsv'}
GROUP = ['baseline', 'adjustment']


def audit(root):
    info = json.loads((root / 'run.json').read_text())
    mapped = info['structure']['coordinates']
    required = FILES | ({'mapping.tsv'} if mapped else set())
    conditional = info.get('site_predictions') == 'fixed_raw_pair_totals'
    if conditional:
        required.update([placement.PREDICTIONS, placement.SCORES])
    elif 'site_predictions' in info:
        raise ValueError('Unknown site prediction method.')
    if 'distance_diagnostics' in info:
        required.update(distance.files(info))
    if info['status'] != 'complete' or not info['unrounded_counts'] or set(info['outputs']) != required:
        raise ValueError('Unexpected result files or manifest.')
    for name in required:
        if info['outputs'][name] != common.digest(root / name):
            raise ValueError(f'Changed output {name}.')
    if info['inputs']['weights'] != common.digest(WEIGHTS):
        raise ValueError('Unexpected coefficient source.')
    weights = load_weights(WEIGHTS, info['omitted'], sequence_only=not mapped)
    branches = indexed(rows(root / 'branches.tsv'), ['branch_id'])
    focal, training = [{k[0] for k, row in branches.items() if row[col] == 'True'}
                       for col in ['focal', 'background']]
    if min(len(focal), len(training)) < 2 or focal & training:
        raise ValueError('Invalid branch partition.')
    curve = indexed(rows(root / 'contrast.tsv'), GROUP)
    pooled = indexed(rows(root / 'summary.tsv'), [*GROUP, 'quartile'])
    coefficients = pd.read_table(root / 'coefficients.tsv').set_index(GROUP)
    scores = pd.read_table(root / 'scores.tsv').set_index(GROUP)
    params = pd.read_table(root / 'calibration.tsv').set_index('baseline')
    if any(not frame.index.is_unique for frame in [params, coefficients, scores]):
        raise ValueError('Duplicate coefficient or score.')
    if set(params.index) != set(BASES):
        raise ValueError('Invalid background fits.')
    expected = set()
    for label in BASES:
        p = params.loc[label]
        if not (0. <= p.slope <= p.raw_slope <= np.log(100.) + 1.e-12
                and all(0. <= t <= 1. for t in [p.t, p.r_site, p.r_global, p.h])):
            raise ValueError('Invalid strength.')
        np.testing.assert_allclose([p.t * p.r_site, p.r_global * p.raw_slope], [p.h, p.slope], atol=1.e-13)
        for method in ['none', 'global', *weights[label]]:
            for prefix, factor, slope in [('', 1., p.raw_slope), ('damped_', p.h, p.slope)]:
                if prefix and method == 'none':
                    continue
                name = prefix + method
                key = label, name
                expected.add(key)
                beta = factor * weights[label].get(method, np.zeros(len(NAMES)))
                target = np.r_[0. if method == 'none' else slope, beta]
                np.testing.assert_allclose(coefficients.loc[key, ['slope', *NAMES]], target, atol=1.e-13)
                if method in weights[label]:
                    prior = label, prefix + 'global'
                    np.testing.assert_allclose(float(pooled[key + ('all',)]['ECNany2spe']),
                                               float(pooled[prior + ('all',)]['ECNany2spe']), rtol=1.e-12)
                    if method.startswith('pair_'):
                        np.testing.assert_allclose(scores.at[key, 'allocation_gain'],
                                                   scores.at[prior, 'allocation_gain'], equal_nan=True)
    if any(set(index) != expected for index in [curve, coefficients.index, scores.index]):
        raise ValueError('Unexpected estimator list.')
    sites = pd.read_table(root / 'sites.tsv', converters={'observed_n': float})
    np.testing.assert_array_equal(sites.site, np.arange(1, info['structure']['sites']+1))
    if (not (sites[['rank_' + k for k in NAMES]].abs() <= .5).all().all()
            or not sites.background_pairs.between(0, info['training_pairs']).all()
            or not sites.supported_focal_pairs.between(0, info['focal_pairs']).all()):
        raise ValueError('Invalid site ranks or support.')
    if not mapped:
        np.testing.assert_array_equal(sites[['rank_P', 'rank_S']].to_numpy(), 0.)
    for label in BASES:
        np.testing.assert_allclose(sites.observed_n.sum(), float(pooled[label, 'none', 'all']['OCNany2spe']))
    result = audit_counts(root, info, focal, pooled.copy(), curve, {})
    if conditional:
        placement.audit(root, weights, pooled, sites.observed_n)
    if 'distance_diagnostics' in info:
        distance.audit(root, info, expected)
    return result


def compare(sequence, structure):
    for folder, count in [(sequence, 14), (structure, 30)]:
        n, total = audit(folder)
        assert total == count
    for file in ['branches.tsv', 'calibration.tsv']:
        assert (sequence / file).read_bytes() == (structure / file).read_bytes()
    files = ['pairs.tsv.gz', 'coefficients.tsv', 'scores.tsv', 'summary.tsv', 'contrast.tsv']
    has_sites = (sequence / placement.PREDICTIONS).exists()
    if has_sites != (structure / placement.PREDICTIONS).exists():
        raise ValueError('Supply the same site prediction option in each run.')
    if has_sites:
        files.extend([placement.PREDICTIONS, placement.SCORES])
    has_distance = (sequence / distance.SUMMARY).exists()
    if has_distance != (structure / distance.SUMMARY).exists():
        raise ValueError('Supply the same distance option in each run.')
    if has_distance:
        files.extend([distance.SUMMARY, distance.EFFECTS])
    for file in files:
        # Check the exported decimal strings. In the sequence-only
        # coefficient file P and S contain only literal zeros.
        a, b = [pd.read_table(root / file, dtype=str, keep_default_na=False) for root in (sequence, structure)]
        column = 'adjustment' if 'adjustment' in a else 'predictor'
        b = b[b[column].isin(a[column])].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    with TemporaryDirectory() as tmp:
        copied = Path(tmp) / 'copy'
        shutil.copytree(sequence, copied)
        path = copied / 'summary.tsv'
        # Change the first band's total independently of the pooled
        # site sum so only the check of the four raw sums can detect it.
        lines = path.read_text().splitlines()
        row = lines[2].split('\t')
        row[lines[0].split('\t').index('OCNany2spe')] = '9999999'
        lines[2] = '\t'.join(row)
        path.write_text('\n'.join(lines) + '\n')
        invalid(lambda: audit(copied), 'Changed output')
        meta = copied / 'run.json'
        edited = json.loads(meta.read_text())
        edited['outputs'][path.name] = common.digest(path)
        meta.write_text(json.dumps(edited))
        invalid(lambda: audit(copied), 'Inconsistent OCNany2spe')
        if has_distance:
            shutil.copyfile(sequence / path.name, path)
            edited['outputs'][path.name] = common.digest(path)
            path = copied / distance.SUMMARY
            data = pd.read_table(path, dtype=str, keep_default_na=False)
            data.loc[0, 'rank_slope'] = '9999999'
            data.to_csv(path, sep='\t', index=False)
            edited['outputs'][path.name] = common.digest(path)
            meta.write_text(json.dumps(edited))
            invalid(lambda: audit(copied), 'Incorrect distance slope' if data.loc[0, 'rank_status'] == 'ok'
                    else 'Inconsistent rank_slope')
        if has_sites:
            shutil.copyfile(sequence / path.name, path)
            edited['outputs'][path.name] = common.digest(path)
            path = copied / placement.PREDICTIONS
            data = pd.read_table(path, dtype=str, keep_default_na=False)
            data.loc[0, 'expected_n'] = '-1'
            data.to_csv(path, sep='\t', index=False)
            edited['outputs'][path.name] = common.digest(path)
            meta.write_text(json.dumps(edited))
            invalid(lambda: audit(copied), 'Invalid site allocation')
    print(sequence.name, n, 'focal pairs, 14 sequence-only and 30 structure-enabled comparisons verified.')


def checks(tmp):
    placement.checks(invalid)
    pair = np.array([[1, 2]])
    for model in ['urn', 'codon']:
        directory = tmp / model
        directory.mkdir()
        table = directory / 'csubst_cb_2.tsv'
        repeated = pd.DataFrame(np.repeat(pair, 2, axis=0), columns=KEY)
        repeated.to_csv(table, sep='\t', index=False)
        invalid(lambda: common.counts(tmp, pair), 'Duplicate branch pair in the ' + model)
        repeated.iloc[:1].to_csv(table, sep='\t', index=False)
    focal = tmp / 'tips'
    focal.write_text('a\nb\n')
    aln = tmp / 'tips.fa'
    aln.write_text('>a\nATG\n>b\nATG\n')
    tree = tmp / 'tree.nwk'
    tree.write_text('(a:0.2,b:0.1);\n')
    dest = tmp / 'out'
    fixed = ['--alignment_file', str(aln), '--rooted_tree_file', str(tree), '--focal', str(focal)]

    def command(*options):
        return parser().parse_args([*fixed, '--outdir', str(dest), *options])

    assert prepare(command())[4]['sites'] == 1
    for argv, msg in [(['--omit_gene', 'none'], 'Unknown'), (['--labels', 'branch_id'], '--background'),
                      (['--chain', 'A'], '--structure_file'), (['--structure_file', str(PDB)], '--reference_tip'),
                      (['--background', str(focal)], 'overlap'), (['--seed', '0'], 'positive seed')]:
        invalid(lambda: run(command(*argv)), msg)
    invalid(lambda: run(command('--outdir', str(aln))), 'new output', FileExistsError)
    assert not dest.exists()
    for file in (REPO / 'csubst/dataset').glob('PGK.alignment.fa*'):
        shutil.copyfile(file, tmp / file.name)
    path = tmp / 'PGK.alignment.fa'
    path.with_suffix('.fa.state.csubst-manifest.json').write_text('{}')
    invalid(lambda: prepare(command('--alignment_file', str(path), '--iqtree_prefix', str(path))),
            'provenance conflict')
    print('Input, disjointness, seed, destination and prefit checks passed.')


def single_pair(tmp):
    """A fresh IQ-TREE fit with no structure or prior reconstruction and three empty bands."""
    from Bio import Phylo
    tree = REPO / 'csubst/dataset/PGK.tree.nwk'
    aln = REPO / 'csubst/dataset/PGK.alignment.fa'
    phy = Phylo.read(tree, 'newick')
    eligible = [v for v in phy.get_terminals() if len(phy.get_path(v)) > 1]
    a = eligible[0]
    b = next(v for v in reversed(eligible) if phy.get_path(a)[-2] != phy.get_path(v)[-2])
    path = tmp / 'labels.txt'
    path.write_text(a.name + '\n' + b.name + '\n')
    dest = tmp / 'single'
    args = parser().parse_args(['--alignment_file', str(aln), '--rooted_tree_file', str(tree),
                                '--focal', str(path), '--outdir', str(dest), '--iqtree_model', 'ECMK07+F',
                                '--site_predictions', '--distance_diagnostics'])
    before = {k: common.digest(p) for k, p in common.filenames(args).items()}
    result = run(args)
    assert before == {k: common.digest(p) for k, p in common.filenames(args).items()}
    assert result['iqtree']['mode'] == 'new' and result['iqtree']['model'] == 'ECMK07+F'
    assert any('empty' in message for message in result['warnings'])
    assert audit(dest) == (1, 14)
    _, site_scores = placement.read(dest)
    assert site_scores.allocation_gain[site_scores.pairs == 0].isna().sum() == 12
    assert pd.read_table(dest / 'contrast.tsv').near_over_far.isna().all()
    diagnostic = pd.read_table(dest / distance.SUMMARY)
    assert (diagnostic.bands == 1).all() and diagnostic[['rank_slope', 'path_slope']].isna().all().all()
    invalid(lambda: run(args), 'new output', FileExistsError)
    print('Verified a new fit, unmodified inputs and a single focal pair with no far band.')


def clade(fits, models, panel, gene, out):
    genes, coords = setup(panel)
    if gene not in genes:
        raise ValueError('Gene missing in panel.')
    root = fits / gene
    out.mkdir()
    with TemporaryDirectory(dir=out) as tmp, chdir(tmp), (out / 'projection.log').open('w') as log, \
            redirect_stdout(log), redirect_stderr(log):
        cb, y, primary, parent = counts(root)
    target = cb[cb.fold_a == cb.fold_b].groupby('fold_a').size().idxmax()
    train = ((cb.fold_a != target) & (cb.fold_b != target)).to_numpy()
    test = ((cb.fold_a == target) & (cb.fold_b == target)).to_numpy()
    for key, keep in [('background', train), ('focal', test)]:
        np.savetxt(out / (key + '.txt'), np.unique(cb.loc[keep, KEY].to_numpy()), fmt='%d')
    report, = (root / 'iqtree').glob('*.iqtree')
    omission = [] if panel == 'replication' else ['--omit_gene', gene]
    cif = models / (coords.loc[gene, 'pdb'] + '.cif.gz')
    dest = out / 'focal'
    args = parser().parse_args(['--alignment_file', str(root / 'tips.fa'), '--rooted_tree_file', str(root / 'tree.nwk'),
                                '--iqtree_prefix', str(report.with_suffix('')), '--outdir', str(dest),
                                '--seed', (root / 'complete').read_text().split()[1], '--labels', 'branch_id',
                                '--focal', str(out / 'focal.txt'), '--background', str(out / 'background.txt'),
                                '--structure_file', str(cif), '--chain', coords.loc[gene, 'chain'],
                                '--reference_tip', 'hg38', '--site_predictions', '--distance_diagnostics', *omission])
    info = run(args)
    assert info['iqtree']['provenance_checked'] and info['training_pairs'] == train.sum()
    assert audit(dest) == (test.sum(), 30)
    tv, valid = parent_distance(parent, cb[KEY].to_numpy())
    g = divergence(tv, valid)
    mapping = structural(coordinates(root, coords, y.shape[1]))
    fold = unmasked_fold(tv, valid, train, test, mapping)
    ranks = fold.x[:, :len(NAMES)]
    sites = pd.read_table(dest / 'sites.tsv')
    np.testing.assert_allclose(sites[['rank_' + k for k in NAMES]], ranks, atol=1.e-14)
    data = pd.read_table(dest / 'pairs.tsv.gz', converters={k: float for k in COUNTS})
    coefs = pd.read_table(dest / 'coefficients.tsv')
    reference = cb[test].set_index(KEY)
    worst = 0.
    for row in coefs.itertuples():
        label = row.baseline
        b = primary[label]
        # Compute per-site normalizers and both expectations directly,
        # independently of the vectorized projection and prediction code.
        profile = b[test].copy()
        for i in range(b.shape[1]):
            use = train & (g[:, i] >= 0.)
            focal = g[test, i] >= 0.
            if b[use, i].sum():
                denom = np.average(np.exp(-row.slope*g[use, i]), weights=b[use, i])
                profile[focal, i] *= np.exp(-row.slope*g[test, i][focal]) / denom
        z = fold.active * (ranks @ np.array([getattr(row, k) for k in NAMES]))
        if 'pair_' in row.adjustment:
            e = np.array([r.sum() * np.exp(np.average(k, weights=r)) if r.sum() else 0.
                          for r, k in zip(profile, z, strict=True)])
        else:
            e = (profile * np.exp(z)).sum(axis=1)
        if e.sum():
            e *= profile.sum() / e.sum()
        rows_now = data[(data.adjustment == row.adjustment) & (data.baseline == label)].set_index(KEY)
        rows_now = rows_now.loc[reference.index]
        s = reference['codon_ECS' if label == 'codon' else 'ECSany2spe']
        np.testing.assert_allclose(rows_now[COUNTS], np.column_stack([reference[COUNTS[:2]], e, s]),
                                   rtol=1.e-10, atol=1.e-13)
        worst = max(worst, np.max(np.abs(rows_now.ECNany2spe - e)))
    site_error = placement.independent(dest, primary, test, y, fold, ranks, coefs,
                                       rows_now.quartile.to_numpy(), NAMES)
    distance.independent(root, dest, cb, primary, y, parent, train, test)
    print(gene, int(test.sum()), int(train.sum()), 'pairs, 30 profiles, largest N difference', worst,
          'largest site difference', site_error)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--compare', type=Path, nargs=2, metavar=('SEQUENCE', 'STRUCTURE'))
    cli.add_argument('--fresh', action='store_true', help='Fit the PGK example from the tips on one test pair.')
    cli.add_argument('--clade', type=Path, nargs=3, metavar=('FITS', 'MODELS', 'OUTPUT'))
    cli.add_argument('--panel', choices=['replication', 'enzymes'], default='enzymes')
    cli.add_argument('--gene', default='ALDOA')
    cli.add_argument('directories', nargs='*', type=Path)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        checks(Path(tmp))
    if args.compare:
        compare(*args.compare)
    if args.fresh:
        with TemporaryDirectory() as tmp:
            single_pair(Path(tmp))
    if args.clade:
        fits, models, out = [p.resolve() for p in args.clade]
        clade(fits, models, args.panel, args.gene, out)
    for directory in args.directories:
        print(directory.name, audit(directory), 'verified.')
