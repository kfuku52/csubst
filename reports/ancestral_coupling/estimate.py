"""Experimental pairwise any2spe ωC with a disjoint set of background branches."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from csubst import __version__, ete, parser_iqtree, tree
from csubst.omega_statistics import _calc_raw_omega, _calc_raw_rate
from apply_model import leaf_ids, profiles
from coupling import agreement, allocation_gain, calibrate as fit_bound, components
from odds import PROPOSALS, mixtures
from reference import read_contacts
from rescale import preserve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_transfer'))
from fit_panel import MODELS, refit
from generator import sim
from prediction import counts
from calibration import calibrate, features
from evaluate import EXT, KEY, arguments
from prepare import codon_profiles, load, matches, urn_profiles
import unrounded


def add_inputs(cli, *, exclude_sisters):
    cli.add_argument('--alignment_file', type=Path, required=True, help='Aligned coding FASTA. Standard genetic code.')
    cli.add_argument('--rooted_tree_file', type=Path, required=True, help='Rooted Newick matching the alignment.')
    cli.add_argument('--outdir', type=Path, required=True, help='New directory to create.')
    cli.add_argument('--focal', type=Path, required=True, help='Focal labels, one per line.')
    cli.add_argument('--background', type=Path, help='One label per line. In tip mode omitted means other eligible tips.')
    cli.add_argument('--labels', choices=('tip', 'branch_id'), default='tip',
                     help='How to interpret both group files. Branch IDs require explicit background labels.')
    cli.add_argument('--exclude_sister_pair', choices=('yes', 'no'), default=exclude_sisters,
                     help='Omit pairs sharing an immediate parent from calibration and scoring.')
    options = cli.add_mutually_exclusive_group()
    options.add_argument('--iqtree_prefix', type=Path, help='Complete IQ-TREE fit prefix, before .iqtree etc.')
    options.add_argument('--iqtree_model', choices=MODELS, help='Model for a new fit (default ECMK07+F+R4).')


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    add_inputs(cli, exclude_sisters='no')
    structures = cli.add_mutually_exclusive_group(required=True)
    structures.add_argument('--contact_file', type=Path, help='TSV of site_a, site_b and angstrom for all contacts ≤8 Å.')
    structures.add_argument('--structure_file', type=Path, help='PDB or mmCIF, optionally gzipped.')
    cli.add_argument('--chain', default='A')
    cli.add_argument('--reference_tip', help='FASTA identifier for mapping structure coordinates.')
    cli.add_argument('--context', choices=['overlap', 'joint'], default='overlap')
    cli.add_argument('--include_decay', action='store_true',
                     help='Also fit site-conditioned decay with the same background pairs and neighborhoods.')
    cli.add_argument('--site_background', action='store_true',
                     help='Add the fixed 8 Å background site effect and its swap control. Requires coordinates '
                          'and enables --include_decay and --unrounded_counts.')
    cli.add_argument('--site_packing', action='store_true',
                     help='Compare frozen variability and packing models for codon and empirical_all. '
                          'Enables --site_background and writes packing.tsv with pair-preserving site estimates.')
    cli.add_argument('--pair_traits', action='store_true',
                     help='Predict pair totals directly from expected site properties. '
                          'Enables --site_packing and writes traits.tsv with the four predictors per pair.')
    cli.add_argument('--packing_omit_gene', metavar='SYMBOL',
                     help='Apply the frozen coefficients excluding this training gene. Enables --site_packing.')
    cli.add_argument('--profile_odds', action='store_true',
                     help='Limit changes of shape using conditional N/S odds in background pairs.')
    cli.add_argument('--unrounded_counts', action='store_true',
                     help='Use N and S projections before fixed-decimal output, including very small positive counts.')
    cli.add_argument('--joint_codon', action='store_true',
                     help='Also integrate the shared ancestor and category for codon counts. Uses more memory.')
    cli.add_argument('--n_training', choices=['nonfocal', 'background', 'internal'], default='nonfocal',
                     help='Which eligible branches train the research N-only urn.')
    cli.add_argument('--seed', type=int, default=892)
    return cli


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def filenames(args):
    sources = {k: v for k, v in vars(args).items()
               if isinstance(v, Path) and k not in ('outdir', 'iqtree_prefix')}
    if args.iqtree_prefix:
        for suffix in [*EXT, 'ckp.gz', 'state.csubst-manifest.json']:
            path = Path(str(args.iqtree_prefix) + '.' + suffix)
            if suffix in EXT or path.is_file():
                sources['fit.' + suffix] = path
    for path in sources.values():
        if not path.is_file():
            raise ValueError(f'Missing input file: {path}')
    return sources


def fit_info(report):
    lines = report.read_text().splitlines()
    models = [s.split(':', 1)[1].strip() for s in lines if s.startswith('Model of substitution:')]
    if len(models) != 1:
        raise ValueError('Expected one codon model in the IQ-TREE report.')
    return dict(version=lines[0].strip(), model=models[0])


def validate_prefit(args, sources):
    """Honor the optional CSUBST provenance file even with explicit IQ-TREE inputs."""
    info = fit_info(sources['fit.iqtree'])
    key = 'fit.state.csubst-manifest.json'
    if key in sources:
        with redirect_stdout(io.StringIO()):
            g = tree.read_treefile(dict(rooted_tree_file=args.rooted_tree_file))
        expected = parser_iqtree._build_portable_iqtree_manifest_context(
            args.alignment_file, g['rooted_tree'], info['model'], 1)
        if json.loads(sources[key].read_text()) != expected:
            raise ValueError('IQ-TREE provenance conflict. Verify the alignment, rooted tree, model and genetic code.')
    return {**info, 'mode': 'prefit', 'provenance_checked': key in sources}


def search_checked(root, args, sources):
    try:
        return search(root, args, sources)
    except subprocess.CalledProcessError as exc:
        # Show the underlying failure before deleting the private workspace.
        logs = [p for p in (root / 'codon.log', root / 'urn.log') if p.is_file()]
        tail = '\n'.join(logs[0].read_text(errors='replace').splitlines()[-18:]) if logs else ''
        raise RuntimeError(f'CSUBST search failed (exit {exc.returncode}).\n{tail}') from exc


def search(root, args, sources):
    alignment = root / 'tips.fa'
    tree = root / 'tree.nwk'
    shutil.copyfile(args.alignment_file, alignment)
    shutil.copyfile(args.rooted_tree_file, tree)
    if not args.iqtree_prefix:
        return refit(root, SimpleNamespace(tree=tree), args.seed, args.iqtree_model or MODELS[-1])
    fit = root / 'iqtree'
    fit.mkdir()
    for name, path in sources.items():
        if name.startswith('fit.'):
            shutil.copyfile(path, fit / name)
    options = arguments(alignment, tree, fit / 'fit.iqtree')
    options[options.index('--random_seed')+1] = str(args.seed)
    for name in ('urn', 'codon'):
        opts = options.copy()
        if name == 'codon':
            opts[opts.index('urn')] = 'codon_model'
            index = opts.index('--asrv')
            del opts[index:index+2]
        sim.run_cli(root, name + '.log', [*opts, '--outdir', name])
        manifest = json.loads((root / name / 'csubst_search_run.json').read_text())
        if manifest['status'] != 'complete':
            raise RuntimeError(f'Incomplete {name} search.')
    return options


def read_labels(path):
    labels = [v.strip() for v in path.read_text().splitlines() if v.strip()]
    if len(labels) < 2:
        raise ValueError(f'At least two labels are required in {path}.')
    if len(labels) != len(set(labels)):
        raise ValueError(f'Duplicate label in {path}.')
    return labels


def selected(path, lookup, eligible):
    labels = read_labels(path)
    unknown = [v for v in labels if v not in lookup or lookup[v] not in eligible]
    if unknown:
        raise ValueError(f'Unknown or ineligible branches in {path}: {unknown[:5]}')
    return np.sort(np.array([lookup[v] for v in labels], dtype=int))


def holdout(root, args, g, parents):
    eligible = g['_asrv_training_ids']
    tree = g['tree']
    tips = leaf_ids(tree)
    names = {int(ete.get_prop(t, 'numerical_label')): t.name for t in ete.iter_leaves(tree)}
    lookup = {name: i for i, name in names.items()} if args.labels == 'tip' else {str(i): i for i in eligible}
    focal = selected(args.focal, lookup, eligible)
    background = (selected(args.background, lookup, eligible) if args.background else
                  np.setdiff1d(np.intersect1d(tips, eligible), focal))
    if args.n_training == 'nonfocal':
        train = np.setdiff1d(eligible, focal)
    elif args.n_training == 'background':
        train = background
    else:
        train = np.setdiff1d(eligible, np.r_[tips, focal, background])
    cb = pd.read_table(root / 'urn/csubst_cb_2.tsv', usecols=KEY).sort_values(KEY)
    pairs = cb[KEY].to_numpy()
    if args.exclude_sister_pair == 'yes':
        pairs = pairs[parents[pairs[:, 0]] != parents[pairs[:, 1]]]
    use = np.isin(pairs, background).all(axis=1)
    test = np.isin(pairs, focal).all(axis=1)
    if not test.any() or not use.any():
        raise ValueError('Each group must contain at least one eligible CSUBST pair.')
    if not train.size:
        raise ValueError('No branches available to estimate the N-only urn.')
    labels = pd.DataFrame(dict(branch_id=eligible, tip=[names.get(i, '') for i in eligible],
                               focal=np.isin(eligible, focal), background=np.isin(eligible, background),
                               n_training=np.isin(eligible, train)))
    return pairs[use | test], test[use | test], train, labels


def omega(n, s, e, es, tol):
    return _calc_raw_omega(_calc_raw_rate(n, e, tol), _calc_raw_rate(s, es, tol), tol)


def summarize(frame):
    records = []
    for (baseline, model), data in frame.groupby(['baseline', 'adjustment'], sort=False):
        for band in range(5):
            selected = data if not band else data[data.quartile == band]
            counts = ['OCNany2spe', 'OCSany2spe', 'ECNany2spe', 'ECSany2spe']
            # Keep a zero denominator undefined. A pooled mean is always computed from the four sums.
            n, s, e, es = selected[counts].to_numpy().sum(axis=0)
            finite = np.isfinite([n, s, e, es]).all()
            pooled = (n / e) / (s / es) if finite and min(s, e, es) > 0. else np.nan
            records.append(dict(baseline=baseline, adjustment=model, quartile=str(band) if band else 'all',
                                pairs=len(selected), OCNany2spe=n, OCSany2spe=s, ECNany2spe=e, ECSany2spe=es,
                                omegaCany2spe=pooled, any_count_below_one=min(n, s, e, es) < 1.))
    return pd.DataFrame(records)


def compare(summary):
    """Compare pooled quartiles without treating ties or missing denominators as evidence."""
    result = summary.pivot(index=['baseline', 'adjustment'], columns='quartile', values='omegaCany2spe')
    result = result[['all', '1', '4']].rename(columns={'all': 'pooled', '1': 'near', '4': 'far'})
    ok = (result.near > 0) & (result.far > 0) & np.isfinite(result.near) & np.isfinite(result.far)
    result['near_over_far'] = (result.near / result.far).where(ok)
    result['log_ratio'] = np.log(result.near_over_far)
    absolute = result.log_ratio.abs()
    baseline = absolute.xs('none', level='adjustment')
    result['abs_log_reduction'] = baseline.reindex(result.index, level='baseline') - absolute
    return result.reset_index()


def cautions(summary):
    messages = []
    if (summary.pairs == 0).any():
        messages.append('Some distance bands are empty. Ties in distance stay in the same band.')
    if (summary.any_count_below_one & (summary.pairs > 0)).any():
        messages.append('At least one pooled N or S count is below one. Inspect summary.tsv before interpreting ratios.')
    if not np.isfinite(summary.omegaCany2spe).all():
        messages.append('Some pooled estimates are undefined. No pseudocounts were added.')
    return messages


def publish(root, outdir, tables, info):
    """Stage complete tables privately, create outputs exclusively and publish the manifest last."""
    ready = root / 'output'
    ready.mkdir()
    for name, table in tables.items():
        compression = {'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None
        table.to_csv(ready / name, sep='\t', index=False, na_rep='NA', float_format='%.17g', compression=compression)
    metadata = dict(info, outputs={name: digest(ready / name) for name in tables})
    manifest_text = json.dumps(metadata, indent=2, allow_nan=False) + '\n'
    outdir.mkdir(parents=True, exist_ok=False)
    for name in tables:
        with (ready / name).open('rb') as src, (outdir / name).open('xb') as dst:
            shutil.copyfileobj(src, dst)
    with (outdir / 'run.json').open('x') as manifest:
        manifest.write(manifest_text)
    return metadata


def adjust(label, base, gap, y, s, es, maps, x, test, *, allocation=None, profile_odds=False,
           site_model=None, site_tables=None, packing=None):
    """Fit the same controls for ordinary profiles and the integrated double-event marginals."""
    scale, fitted = fit_bound(base, gap, maps, ~test, (y.sum(axis=1), s, es))
    b = base[test]
    expected = b.sum(axis=1)
    values = {'none': expected, 'intercept': expected * scale}
    coefficients, full = [], {}
    rows = slice(None) if profile_odds else test

    def record(key, prediction):
        total = prediction.sum(axis=1)
        if profile_odds:
            full[key] = total
            total, prediction = total[test], prediction[test]
        values[key] = total
        if allocation is not None:
            allocation[key] = allocation_gain(y[test], b, prediction)

    for key, fit in fitted.items():
        record(key, base[rows] + fit.value * gap[rows] * maps[key][rows])
        coefficients.append(dict(baseline=label, model=key, coefficient=fit.value, status=fit.status,
                                 scale=scale, target=fit.target))
    for name in ('contact', 'global'):
        values['preserved_' + name] = preserve(expected, values[name], np.zeros(test.sum(), dtype=int))
    if x is not None:
        for name in ('global', 'contact', 'sequence', 'shuffle', 'global+contact'):
            key = 'decay_' + name
            features = [x[k] for k in name.split('+')]
            decay = calibrate(y[~test], base[~test], [v[~test] for v in features])
            prediction = base[rows] * decay.factors([v[rows] for v in features])
            record(key, prediction)
            coefficients.append(dict(baseline=label, model=key, coefficient=decay.beta[0], status='decay',
                                     second=decay.beta[1] if len(features) > 1 else np.nan))
            if site_model is not None and name == 'global':
                focal = prediction[test] if profile_odds else prediction
                new, settings, table = site_model.apply(label, focal, y[test])
                values.update(new)
                coefficients.extend(settings)
                site_tables.append(table)
                if packing is not None:
                    extra, config = packing.apply(label, focal, y[test])
                    values.update(extra)
                    coefficients.extend(config)
    if profile_odds:
        for kind in (['bounded', 'decay'] if x is not None else ['bounded']):
            prefix = 'decay_' if kind == 'decay' else ''
            proposed = {name: full[prefix + name] for name in PROPOSALS}
            updated, weights = mixtures(base.sum(axis=1), proposed, es, ~test, y.sum(axis=1), s)
            for name, weight in weights.items():
                key = f'odds_{kind}_{name}'
                values[key] = updated[name][test]
                if allocation is not None:
                    # This step only changes the pair total. Site proportions stay at baseline.
                    allocation[key] = np.zeros_like(expected)
                coefficients.append(dict(baseline=label, model=key, coefficient=weight.value,
                                         status=weight.status, log_scale=weight.log_scale,
                                         nuisance_intercept=weight.intercept))
    return values, coefficients


def joint_projection(g, data, pairs):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ancestral_joint'))
    from messages import joint_sites
    from projection import setup
    model, tips, amino, missing = setup(g)
    np.testing.assert_array_equal(g['_endpoint_tensors']['S'].eligible, data.eligible)
    return joint_sites(model, tips, amino, pairs, missing=missing, eligible=data.eligible)


def estimate(root, args, options, edges, *, xyz=None, site_tables=None, transfer=None):
    projection_args = [*options, '--max_arity', '3']
    g, data, pooled, n = load(projection_args)
    pairs, test, training, branches = holdout(root, args, g, data.parents)
    reference = counts(root, pairs)

    def reshape(matrix):
        return matrix.reshape(len(n), -1, n.shape[1]).transpose(0, 2, 1)

    if args.unrounded_counts:
        projected, y, codon = unrounded.projections(g, n, pairs, *unrounded.codon_projections(projection_args))
        reference, recovered = unrounded.checked_reference(reference, projected)
    else:
        observed = g['_endpoint_tensors']['N'].project('any2spe').toarray()
        y = matches(reshape(observed), pairs)
        np.testing.assert_allclose(y.sum(axis=1), reference['obs_n'], rtol=1.e-9, atol=1.e-12)
    site_model, packing = None, None
    if args.context == 'joint':
        from joint_context import conditional_agreement
        if xyz is None:
            maps = conditional_agreement(g, data, pairs, edges)
        else:
            maps, distance, valid = conditional_agreement(g, data, pairs, edges, return_distance=True)
        x = ({k: np.where(maps['constant'] > 0, 1. - m, -1.) for k, m in maps.items()}
             if args.include_decay else None)
    else:
        x = features(data.aa_parent[data.aa_rows], pairs, edges)
        maps = agreement(x)
        if xyz is not None:
            from calibration import parent_distance
            distance, valid = parent_distance(data.aa_parent[data.aa_rows], pairs)
        if not args.include_decay:
            x = None
    if xyz is not None:
        from site_background import Background
        site_model = Background.fit(distance, valid, xyz, test)
        if transfer is not None:
            from site_packing import Packing
            packing = Packing.fit(distance, valid, xyz, test, site_model, transfer)
        del distance, valid
    out = pd.DataFrame(pairs[test], columns=KEY)
    out['dist_bl'] = reference['distance'][test]
    out['quartile'] = 1 + np.searchsorted(out.dist_bl.quantile([.25, .5, .75]).to_numpy(), out.dist_bl)
    out['OCNany2spe'] = reference['obs_n'][test]
    out['OCSany2spe'] = reference['obs_s'][test]
    out['supported_fraction'] = maps['constant'][test].mean(axis=1)
    estimates, coefficients = [], []
    diagnostics = dict(training_pairs=int((~test).sum()), focal_pairs=int(test.sum()),
                       n_training_branches=len(training), float_tolerance=float(g['float_tol']),
                       background_ocn=float(reference['obs_n'][~test].sum()),
                       background_ocs=float(reference['obs_s'][~test].sum()))
    if args.unrounded_counts:
        diagnostics['unrounded_counts'] = True
        diagnostics['positive_at_printed_zero'] = recovered
    if site_model is not None:
        from site_background import GAMMA, SWAP_SEED, WIDTH
        diagnostics['site_background'] = dict(gamma=GAMMA, width=WIDTH, swap_seed=SWAP_SEED,
                                               supported_cells=int(site_model.eligible.sum()))

    def collect(label, base, gap, observed_n, observed_s, syn):
        values, fit = adjust(label, base, gap, observed_n, observed_s, syn, maps, x, test,
                             profile_odds=args.profile_odds, site_model=site_model, site_tables=site_tables,
                             packing=packing)
        coefficients.extend(fit)
        for method, e in values.items():
            result = out.copy()
            if label.startswith('codon_joint'):
                result['OCNany2spe'] = observed_n[test].sum(axis=1)
                result['OCSany2spe'] = observed_s[test]
            result['baseline'] = label
            result['adjustment'] = method
            result['ECNany2spe'] = e
            result['ECSany2spe'] = syn[test]
            result['omegaCany2spe'] = omega(result.OCNany2spe, result.OCSany2spe, e, syn[test], g['float_tol'])
            estimates.append(result)

    for label in ['codon', 'empirical_all', 'N_moment']:
        factor = None
        if label == 'codon':
            u = codon if args.unrounded_counts else reshape(codon_profiles(projection_args, root))
        elif label == 'empirical_all':
            u = urn_profiles(g, data, g['_asrv_training_ids'], pooled.n_rate)
        else:
            u, factor, weight = profiles(g, data, n, training)
            diagnostics['n_rate_weight'] = float(weight)
        base, gap = components(u, pairs, factor)
        syn = reference['codon_ecs' if label == 'codon' else 'ecs']
        if label != 'N_moment':
            np.testing.assert_allclose(base.sum(axis=1), reference[label], rtol=1.e-9, atol=1.e-12)
        collect(label, base, gap, y, reference['obs_s'], syn)
        if args.joint_codon and label == 'codon':
            joint = joint_projection(g, data, pairs)
            yn = joint['observed_n']
            ys = joint['observed_s'].sum(axis=1)
            diagnostics['joint_background_ocn'] = float(yn[~test].sum())
            diagnostics['joint_background_ocs'] = float(ys[~test].sum())
            collect('codon_joint_observed', base, gap, yn, ys, syn)
            joint_base = joint['expected_n']
            collect('codon_joint_both', joint_base, joint['maximum_n'] - joint_base, yn, ys,
                    joint['expected_s'].sum(axis=1))
            del joint, yn, joint_base
    if transfer is not None:
        for frame in transfer.traits:
            frame[KEY] = pairs[test]
    return pd.concat(estimates, ignore_index=True), pd.DataFrame(coefficients), branches, diagnostics


def run(args):
    if args.outdir.exists() or args.outdir.is_symlink():
        raise FileExistsError(f'Choose a new output directory: {args.outdir}')
    if args.labels == 'branch_id' and not args.background:
        raise ValueError('Branch IDs require an explicit --background file.')
    if args.structure_file is not None and not args.reference_tip:
        raise ValueError('Coordinate mapping requires --reference_tip.')
    if args.contact_file is not None and args.reference_tip:
        raise ValueError('Supply --reference_tip only when mapping a structure.')
    if args.packing_omit_gene is not None or args.pair_traits:
        args.site_packing = True
    if args.site_packing:
        args.site_background = True
    if args.site_background:
        if args.structure_file is None:
            option = '--site_packing' if args.site_packing else '--site_background'
            raise ValueError(f'{option} requires --structure_file with full coordinates.')
        args.include_decay = True
        args.unrounded_counts = True
    if args.seed < 1:
        raise ValueError('Use a positive seed.')
    sources = filenames(args)
    transfer = None
    if args.site_packing:
        from site_packing import SOURCE, Transfer, frozen
        sources['packing_weights'] = SOURCE
        if args.pair_traits:
            from apply_pairs import SOURCE as PAIR_SOURCE, frozen_pairs
            sources['pair_weights'] = PAIR_SOURCE
    inputs = {key: digest(path) for key, path in sources.items()}
    if args.site_packing:
        packing_weights, packing_info = frozen(args.packing_omit_gene)
        transfer = Transfer(packing_weights, frozen_pairs(args.packing_omit_gene) if args.pair_traits else None)
    focal = read_labels(args.focal)
    if args.background and set(focal).intersection(read_labels(args.background)):
        raise ValueError('The focal and background branches overlap.')
    fit = validate_prefit(args, sources) if args.iqtree_prefix else None
    edges, mapping, diagnostics = read_contacts(args)
    xyz, site_tables = None, []
    if args.site_background:
        xyz = np.full((diagnostics['sites'], 3), np.nan)
        xyz[mapping.site.to_numpy() - 1] = mapping[['ca_x', 'ca_y', 'ca_z']].to_numpy()
    # Resolve before changing directories for CSUBST's disposable projection context.
    args.focal = args.focal.resolve()
    if args.background:
        args.background = args.background.resolve()
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        options = search_checked(root, args, sources)
        if fit is None:
            report, = (root / 'iqtree').glob('*.iqtree')
            fit = {**fit_info(report), 'mode': 'new'}
        (root / 'projection').mkdir()
        with chdir(root / 'projection'), (root / 'projection.log').open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            result, coefs, branches, analysis = estimate(root, args, options, edges, xyz=xyz, site_tables=site_tables,
                                                         transfer=transfer)
        if inputs != {key: digest(path) for key, path in sources.items()}:
            raise ValueError('An input changed during estimation.')
        summary = summarize(result)
        tables = {'pairs.tsv.gz': result, 'summary.tsv': summary, 'contrast.tsv': compare(summary),
                  'coefficients.tsv': coefs,
                  'branches.tsv': branches, 'contacts.tsv': edges}
        if mapping is not None:
            tables['mapping.tsv'] = mapping
        if args.site_background:
            tables['sites.tsv'] = pd.concat(site_tables, ignore_index=True)
            if not analysis['site_background']['supported_cells']:
                diagnostics['warnings'].append('No shared mirrored sites. Site adjustments equal global decay.')
        if args.site_packing:
            tables['packing.tsv'] = pd.concat(transfer.sites, ignore_index=True)
            analysis['site_packing'] = packing_info
            if args.pair_traits:
                tables['traits.tsv'] = pd.concat(transfer.traits, ignore_index=True)
                analysis['pair_traits'] = True
            if args.context != 'overlap' or args.exclude_sister_pair != 'yes':
                diagnostics['warnings'].append('Packing weights were trained with overlap context and no sister pairs.')
        info = dict(status='complete', csubst=__version__, seed=args.seed, context=args.context,
                    inputs=inputs, labels=args.labels, n_training=args.n_training,
                    structure=diagnostics, warnings=cautions(summary), iqtree=fit, genetic_code=1,
                    include_decay=args.include_decay, joint_codon=args.joint_codon, profile_odds=args.profile_odds,
                    exclude_sister_pair=args.exclude_sister_pair, **analysis)
        return publish(root, args.outdir, tables, info)


if __name__ == '__main__':
    cmd = parser()
    try:
        status = run(cmd.parse_args())
    except (ValueError, OSError, RuntimeError) as exc:
        cmd.error(str(exc))
    for message in status['structure']['warnings'] + status['warnings']:
        print('Warning:', message, file=sys.stderr)
    print('Scored', status['focal_pairs'], 'focal pairs using', status['training_pairs'], 'background pairs.')
