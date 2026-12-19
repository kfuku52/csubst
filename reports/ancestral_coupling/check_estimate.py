"""Test inputs, sparse bands, provenance and optional end-to-end PGK recovery."""
import argparse
from contextlib import chdir
from itertools import combinations
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess

import numpy as np
import pandas as pd
from Bio import Phylo, SeqIO

from audit_output import audit
from estimate import (KEY, cautions, compare, digest, filenames, parser, read_labels, run, search_checked,
                      selected, summarize, validate_prefit)
from reference import validate
from unrounded import checked_reference

REPO = Path(__file__).resolve().parents[2]
CONTACTS = REPO / 'reports/ancestral_neighborhood/PGK.contacts.tsv'
PDB = REPO / 'reports/3di_pilot_20260910/references/PGK_2X15_A/reference.pdb'


def invalid(fn, pattern, error=ValueError):
    try:
        fn()
    except error as exc:
        assert pattern in str(exc), str(exc)
    else:
        raise AssertionError(f'Missing diagnostic {pattern!r}')


def sparse():
    # All ties, no near-band S and three empty bands.
    frame = pd.DataFrame(dict(baseline='codon', adjustment='none', quartile=1,
                              OCNany2spe=[.01, .5], OCSany2spe=[0., 0.], ECNany2spe=1., ECSany2spe=3.))
    summary = summarize(frame)
    assert len(cautions(summary)) == 3
    assert summary.pairs.tolist() == [2, 2, 0, 0, 0]
    assert summary.omegaCany2spe.isna().all() and compare(summary).log_ratio.isna().all()
    frame['quartile'] = [1, 4]
    frame['OCSany2spe'] = [2., 6.]
    frame['ECNany2spe'] = [1., 2.]
    frame['OCNany2spe'] = [3., 3.]
    scaled = frame.assign(adjustment='contact', ECNany2spe=[3., 2.])
    result = compare(summarize(pd.concat([frame, scaled]))).set_index('adjustment')
    np.testing.assert_allclose(result.loc['none', ['pooled', 'near_over_far']].astype(float), [1.5, 6.])
    np.testing.assert_allclose(result.loc['contact', 'abs_log_reduction'], np.log(3.))
    original = {k: np.array([0., 1.]) for k in ['obs_n', 'obs_s', 'empirical_all', 'ecs', 'codon', 'codon_ecs']}
    original['distance'] = np.array([.3, .4])
    projected = {k: np.array([1.e-20, 1.]) for k in
                 ['OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe', 'codon', 'codon_ECS']}
    values, recovered = checked_reference(original, projected)
    assert values['ecs'][0] == 1.e-20 and original['ecs'][0] == 0. and sum(recovered.values()) == 6
    np.testing.assert_array_equal(values['distance'], original['distance'])
    for invalid_value in [np.nan, -1.e-21, .2]:
        projected['ECSany2spe'][0] = invalid_value
        invalid(lambda: checked_reference(original, projected), 'ECSany2spe')


def tiny_counts(fits, gene):
    """Verify recovery of a rounded S expectation from an actual empirical fit."""
    folder = fits / gene
    data = pd.read_table(folder / 'counts.tsv')
    data = data[data.ECSany2spe.notna()]
    bad = data[(data.OCSany2spe > 0.) & (data.ECSany2spe == 0.)]
    if bad.empty:
        raise ValueError(f'Expected a positive observation at a rounded S expectation in {gene}.')
    a, b = map(int, bad[KEY].iloc[0])
    labels = sorted(set(data[KEY].to_numpy().ravel()) - {a, b})
    target = Path(gene + '-focal.txt')
    control = Path(gene + '-background.txt')
    target.write_text(''.join(f'{j}\n' for j in [a, b, *labels[:6]]))
    control.write_text(''.join(f'{j}\n' for j in labels[6:]))
    report, = (folder / 'iqtree').glob('*.iqtree')
    seed = (folder / 'complete').read_text().split()[1]
    args = parser().parse_args(['--alignment_file', str(folder / 'tips.fa'),
                               '--rooted_tree_file', str(folder / 'tree.nwk'),
                               '--contact_file', str(folder / 'contacts.tsv'),
                               '--iqtree_prefix', str(report.with_suffix('')), '--seed', seed,
                               '--focal', str(target), '--background', str(control), '--labels', 'branch_id',
                               '--unrounded_counts', '--include_decay', '--profile_odds', '--outdir', gene])
    info = run(args)
    assert info['unrounded_counts'] and info['positive_at_printed_zero']['ECSany2spe'] > 0
    assert info['iqtree']['provenance_checked']
    assert audit(Path(gene)) == (info['focal_pairs'], 72)
    output = pd.read_table(Path(gene) / 'pairs.tsv.gz')
    pair = output[(output.branch_id_1 == a) & (output.branch_id_2 == b) & (output.baseline == 'empirical_all')]
    assert len(pair) == 24 and (pair.OCSany2spe > 0.).all()
    assert ((pair.ECSany2spe > 0.) & (pair.ECSany2spe < 5.e-18)).all()
    print(gene, a, b, 'recovered', pair.ECSany2spe.iloc[0], 'for all 24 urn adjustments.', flush=True)


def inputs(tmp):
    columns = ['site_a', 'site_b', 'angstrom']
    for row, pattern in [([0, 6, 3.], '1-based'), ([1, 5.3, 3.], '1-based'), ([1, 7, 3.], '1-based'),
                         ([3, 1, 4.], 'Invalid'), ([1, 1, 6.], 'Invalid'), ([1, 3, 5.], 'No 8'),
                         ([1, 6, 8.01], 'Invalid'), ([1, 6, 0.], 'Invalid'), ([1, 6, np.nan], 'finite')]:
        invalid(lambda: validate(pd.DataFrame([row], columns=columns), 6), pattern)
    invalid(lambda: validate(pd.DataFrame([[1, 6, 8.]] * 2, columns=columns), 6), 'Duplicate')
    mapping = validate(pd.DataFrame([[1, 6, 8.], [1, 2, 3.]], columns=columns), 6)
    assert mapping.site_b.tolist() == [2, 6]
    focal = tmp / 'focal.txt'
    focal.write_text('a\na\n')
    invalid(lambda: read_labels(focal), 'Duplicate')
    focal.write_text('a\n')
    invalid(lambda: read_labels(focal), 'At least two')
    focal.write_text('a\nb\n')
    invalid(lambda: selected(focal, {'a': 3, 'b': 7}, [3]), 'ineligible')
    invalid(lambda: selected(focal, {'a': 3}, [3, 7]), 'Unknown')
    np.testing.assert_array_equal(selected(focal, {'a': 7, 'b': 3}, [3, 7]), [3, 7])
    with patch('estimate.search', side_effect=subprocess.CalledProcessError(2, 'search')):
        (tmp / 'urn.log').write_text('underlying search error\n')
        invalid(lambda: search_checked(tmp, None, {}), 'underlying search error', RuntimeError)


def audit_failures(path):
    with TemporaryDirectory() as tmp:
        bad = Path(tmp) / 'edited'
        shutil.copytree(path, bad)
        file = bad / 'summary.tsv'
        table = file.read_text().splitlines()
        fields = table[1].split('\t')
        fields[table[0].split('\t').index('OCNany2spe')] = '999999'
        table[1] = '\t'.join(fields)
        file.write_text('\n'.join(table) + '\n')
        invalid(lambda: audit(bad), 'Changed output')
        # Even a matching digest cannot make inconsistent sums pass.
        manifest = bad / 'run.json'
        state = json.loads(manifest.read_text())
        state['outputs'][file.name] = digest(file)
        manifest.write_text(json.dumps(state))
        invalid(lambda: audit(bad), 'Inconsistent OCNany2spe')


def pgk(tmp, full, extended):
    for source in (REPO / 'csubst/dataset').glob('PGK.alignment.fa*'):
        shutil.copyfile(source, tmp / source.name)
    shutil.copyfile(REPO / 'csubst/dataset/PGK.tree.nwk', tmp / 'PGK.tree.nwk')
    aln = 'PGK.alignment.fa'
    tips = [s.id for s in SeqIO.parse(aln, 'fasta')]
    Path('focal.txt').write_text('\n'.join(tips[:12]) + '\n')
    fixed = ['--alignment_file', aln, '--rooted_tree_file', 'PGK.tree.nwk', '--iqtree_prefix', aln]
    labels = ['--focal', 'focal.txt']
    direct = ['--structure_file', str(PDB), '--reference_tip', 'Homo_sapiens_ENSG00000102144']
    edge = ['--contact_file', str(CONTACTS)]
    cli = parser()
    cmd = cli.parse_args([*fixed, *labels, *edge, '--outdir', 'table'])
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', aln])), 'new output', FileExistsError)
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'tmp', '--background', 'focal.txt'])),
            'overlap')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *direct[:2], '--outdir', 'tmp'])), '--reference_tip')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'tmp', '--site_background'])),
            '--structure_file')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'tmp', '--site_packing'])),
            '--site_packing requires --structure_file')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'tmp', '--pair_traits'])),
            '--structure_file')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *direct, '--outdir', 'tmp', '--packing_omit_gene', 'bad'])),
            'Unknown training gene')
    invalid(lambda: run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'tmp', '--labels', 'branch_id'])),
            '--background')
    assert not Path('tmp').exists()
    sidecar = Path(aln + '.state.csubst-manifest.json')
    assert not sidecar.exists()
    sidecar.write_text('{}')
    invalid(lambda: validate_prefit(cmd, filenames(cmd)), 'provenance conflict')
    sidecar.unlink()
    if not full:
        return
    before = {p: digest(p) for p in filenames(cmd).values()}
    one = run(cmd)
    assert (one['training_pairs'], one['focal_pairs']) == (210, 66)
    assert one['n_training_branches'] > 0 and not one['iqtree']['provenance_checked']
    assert before == {p: digest(p) for p in before}
    invalid(lambda: run(cmd), 'new output', FileExistsError)
    branches = pd.read_table('table/branches.tsv')
    assert not (branches.focal & (branches.background | branches.n_training)).any()
    for group in ('focal', 'background'):
        np.savetxt(group + '.ids', branches.branch_id[branches[group]], fmt='%d')
    by_id = ['--labels', 'branch_id', '--focal', 'focal.ids', '--background', 'background.ids']
    two = run(cli.parse_args([*fixed, *by_id, *direct, '--outdir', 'mapped']))
    assert two['structure']['mapped'] == 408 and two['structure']['identity'] == 1.
    for key, path in [(one, Path('table')), (two, Path('mapped'))]:
        assert key == json.loads((path / 'run.json').read_text())
        assert audit(path) == (66, 27)
        for filename, expected in key['outputs'].items():
            assert digest(path / filename) == expected
    # Both invocation styles must reproduce the same pairs and results, byte for byte.
    for name in ('branches.tsv', 'summary.tsv', 'pairs.tsv.gz', 'contrast.tsv', 'coefficients.tsv'):
        assert one['outputs'][name] == two['outputs'][name], name
    np.testing.assert_allclose(pd.read_table('table/contacts.tsv'), pd.read_table('mapped/contacts.tsv'),
                               rtol=0., atol=5.e-9)
    pairs = pd.read_table('mapped/pairs.tsv.gz')
    audit_failures(Path('mapped'))
    assert len(pairs) == 66 * 3 * 9
    assert not pairs.duplicated(KEY + ['baseline', 'adjustment']).any()
    assert np.isin(pairs[KEY], branches.branch_id[branches.focal]).all()
    for _, data in pairs.groupby('baseline'):
        ref = data[data.adjustment == 'none'].set_index(KEY)
        for method, part in data.groupby('adjustment'):
            part = part.set_index(KEY)
            common = ['OCNany2spe', 'OCSany2spe', 'ECSany2spe', 'dist_bl', 'quartile']
            pd.testing.assert_frame_equal(part[common], ref[common])
            if method.startswith('preserved_'):
                np.testing.assert_allclose(part.ECNany2spe.sum(), ref.ECNany2spe.sum(), rtol=1.e-12)
            elif method not in ('intercept', 'none'):
                assert (part.ECNany2spe >= ref.ECNany2spe - 1.e-14).all()
    if not extended:
        return
    extra = run(cli.parse_args([*fixed, *labels, *edge, '--outdir', 'extra', '--include_decay', '--joint_codon',
                                '--profile_odds']))
    assert extra['include_decay'] and extra['joint_codon'] and extra['profile_odds']
    frame = pd.read_table('extra/pairs.tsv.gz')
    assert audit(Path('extra')) == (66, 120)
    assert len(frame) == 66 * 5 * 24
    scaled = frame[frame.adjustment.str.startswith('odds_')]
    assert len(scaled) == 66 * 5 * 10 and np.isfinite(scaled.ECNany2spe).all()
    coefs = pd.read_table('extra/coefficients.tsv')
    weights = coefs[coefs.model.str.startswith('odds_')]
    assert len(weights) == 50 and weights.coefficient.between(0., 1.).all()
    prior = frame[frame.baseline.isin(pairs.baseline) & frame.adjustment.isin(pairs.adjustment)]
    pd.testing.assert_frame_equal(prior.reset_index(drop=True),
                                  pd.read_table('mapped/pairs.tsv.gz'),
                                  check_exact=True)
    raw = frame[frame.adjustment == 'none']
    joint_a = raw[raw.baseline == 'codon_joint_observed'].set_index(KEY)
    joint_b = raw[raw.baseline == 'codon_joint_both'].set_index(KEY)
    original = raw[raw.baseline == 'codon'].set_index(KEY)
    counts = ['OCNany2spe', 'OCSany2spe']
    expected = ['ECNany2spe', 'ECSany2spe']
    pd.testing.assert_frame_equal(original[expected], joint_a[expected], check_exact=True)
    pd.testing.assert_frame_equal(joint_a[counts], joint_b[counts], check_exact=True)
    assert (np.abs(original[counts] - joint_a[counts]) > 1.e-5).any().any()
    assert (np.abs(joint_b[expected] - joint_a[expected]) > 1.e-5).any().any()
    assert frame[frame.adjustment.str.startswith('decay_')].ECNany2spe.notna().all()
    # Compute immediate parents independently from the original Newick.
    phylogeny = Phylo.read('PGK.tree.nwk', 'newick')
    parents = {child.name: parent for parent in phylogeny.find_clades() for child in parent.clades
               if child.is_terminal()}

    def eligible(group):
        data = branches[branches[group]].set_index('branch_id')
        return {(a, b) for a, b in combinations(sorted(data.index), 2)
                if parents[data.tip[a]] is not parents[data.tip[b]]}

    target, training = eligible('focal'), eligible('background')
    assert len(target) < 66 and len(training) < 210
    filtered = run(cli.parse_args([*fixed, *labels, *edge, '--exclude_sister_pair', 'yes', '--profile_odds',
                                   '--outdir', 'nosisters']))
    assert one['exclude_sister_pair'] == 'no' and filtered['exclude_sister_pair'] == 'yes'
    assert (filtered['training_pairs'], filtered['focal_pairs']) == (len(training), len(target))
    focal = pd.read_table('nosisters/pairs.tsv.gz')
    assert audit(Path('nosisters')) == (len(target), 42)
    assert len(focal) == len(target) * 3 * 14
    for label, data in focal[focal.adjustment == 'none'].groupby('baseline'):
        ref = raw[raw.baseline == label].set_index(KEY).loc[sorted(target)].sort_index()
        observed = data.set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(observed[[*counts, *expected, 'dist_bl']],
                                      ref[[*counts, *expected, 'dist_bl']], check_exact=True)
        cut = ref.dist_bl.quantile([.25, .5, .75])
        np.testing.assert_array_equal(1 + np.searchsorted(cut, ref.dist_bl), observed.quartile)

    spatial = run(cli.parse_args([*fixed, *labels, *direct, '--exclude_sister_pair', 'yes', '--site_background',
                                  '--outdir', 'spatial']))
    assert spatial['site_background']['supported_cells'] > 0
    assert audit(Path('spatial')) == (len(target), 48)
    raw_sites = pd.read_table('spatial/sites.tsv')
    assert len(raw_sites) == spatial['structure']['sites'] * 3
    configs = pd.read_table('spatial/coefficients.tsv')
    selected_sites = configs[configs.model.str.startswith('site_background')]
    assert len(selected_sites) == 6 and selected_sites.coefficient.eq(-4.).all()
    assert np.isfinite(selected_sites[['count_gain_global', 'allocation_gain_global']]).all().all()
    assert not np.array_equal(raw_sites.site_background, raw_sites.site_background_swap)
    packed = run(cli.parse_args([*fixed, *labels, *direct, '--exclude_sister_pair', 'yes',
                                 '--packing_omit_gene', 'ALDOA', '--outdir', 'packed']))
    assert audit(Path('packed')) == (len(target), 54)
    assert packed['site_packing']['training_genes'] == 36 and packed['site_packing']['omitted'] == 'ALDOA'
    assert packed['site_background'] == spatial['site_background']
    assert packed['outputs']['sites.tsv'] == spatial['outputs']['sites.tsv']
    original = pd.read_table('spatial/pairs.tsv.gz')
    expanded = pd.read_table('packed/pairs.tsv.gz')
    keep = ~expanded.adjustment.str.startswith('packing_')
    pd.testing.assert_frame_equal(original, expanded[keep].reset_index(drop=True), check_exact=True)
    assert set(expanded.loc[~keep, 'baseline']) == {'codon', 'empirical_all'}
    count_model = run(cli.parse_args([*fixed, *labels, *direct, '--exclude_sister_pair', 'yes',
                                      '--pair_traits', '--packing_omit_gene', 'ALDOA', '--outdir', 'traits']))
    assert audit(Path('traits')) == (len(target), 60)
    assert count_model['site_packing'] == packed['site_packing'] and count_model['pair_traits']
    assert count_model['outputs']['packing.tsv'] == packed['outputs']['packing.tsv']
    extended = pd.read_table('traits/pairs.tsv.gz')
    keep = ~extended.adjustment.str.startswith('pair_')
    pd.testing.assert_frame_equal(expanded, extended[keep].reset_index(drop=True), check_exact=True)
    file = Path('traits/traits.tsv')
    altered = pd.read_table(file)
    positive = altered.index[altered.decay_global > 0.][0]
    altered.loc[positive, 'mean_V'] = -.41
    altered.to_csv(file, sep='\t', index=False)
    count_model['outputs'][file.name] = digest(file)
    Path('traits/run.json').write_text(json.dumps(count_model))
    invalid(lambda: audit(Path('traits')), 'Inconsistent ECNany2spe')
    file = Path('packed/packing.tsv')
    altered = pd.read_table(file)
    altered.loc[0, 'log_tilt'] += 1.
    altered.to_csv(file, sep='\t', index=False)
    packed['outputs'][file.name] = digest(file)
    Path('packed/run.json').write_text(json.dumps(packed))
    invalid(lambda: audit(Path('packed')), 'Inconsistent log_tilt')
    # Check an independently combined route using joint ancestral distances,
    # a separate coding model, and the odds and site comparisons at once.
    combined = run(cli.parse_args([*fixed, *labels, *direct, '--site_packing', '--joint_codon', '--context', 'joint',
                                   '--profile_odds', '--outdir', 'joint_sites']))
    assert any('Packing weights' in w for w in combined['structure']['warnings'])
    assert audit(Path('joint_sites')) == (66, 136)
    # An edited site sum must be caught even if the digest has been replaced.
    file = Path('spatial/sites.tsv')
    raw_sites.loc[0, 'site_background'] += 1.
    raw_sites.to_csv(file, sep='\t', index=False)
    spatial['outputs'][file.name] = digest(file)
    Path('spatial/run.json').write_text(json.dumps(spatial))
    invalid(lambda: audit(Path('spatial')), 'Inconsistent ECNany2spe')


if __name__ == '__main__':
    check = argparse.ArgumentParser(description=__doc__)
    check.add_argument('--full', action='store_true', help='Also run both prefit routes with CSUBST on PGK.')
    check.add_argument('--extended', action='store_true', help='Include the full checks and the optional estimators.')
    check.add_argument('--tiny-counts', type=Path, help='Verify tiny S expectations using the 37 enzyme fits.')
    options = check.parse_args()
    fits = options.tiny_counts.resolve() if options.tiny_counts else None
    sparse()
    with TemporaryDirectory() as work, chdir(work):
        root = Path.cwd()
        inputs(root)
        pgk(root, options.full or options.extended, options.extended)
        if fits:
            for gene in ['IDH1', 'GLUL', 'RPE']:
                tiny_counts(fits, gene)
    print('Estimator checks passed' + (' including PGK.' if options.full or options.extended else '.'))
