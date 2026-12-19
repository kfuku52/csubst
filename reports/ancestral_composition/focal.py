"""Compare all-site ωC estimators for one group of branches, with optional Cα coordinates."""
import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from csubst import __version__
from predict_shrinkage import BASES, HERE, KEY, load_weights, predictions
from all_sites import NAMES, divergence, parent_distance, structural, unmasked_fold
import conditional_sites
import estimate as common
from reference import map_structure, read_alignment, validate
from scores import score
from unrounded import checked_reference, codon_projections, projections

WEIGHTS = HERE / 'all_weights.tsv'


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    common.add_inputs(cli, exclude_sisters='yes')
    cli.add_argument('--structure_file', type=Path, help='Optional PDB or mmCIF for the packing comparison.')
    cli.add_argument('--chain', help='Author chain ID (default A).')
    cli.add_argument('--reference_tip', help='FASTA identifier matching the mapped chain.')
    cli.add_argument('--omit_gene', help='Exclude one of the 37 training genes from the frozen coefficients.')
    cli.add_argument('--site_predictions', action='store_true',
                     help='Also allocate raw N expectations over sites without changing any pair total or omegaC.')
    cli.add_argument('--distance_diagnostics', action='store_true',
                     help='Compare quartiles and distance slopes. With a structure, include matched 8 Å controls.')
    cli.add_argument('--seed', type=int, default=892)
    # The branch partition here has no N-only urn. Use the background
    # group for validation and discard the corresponding extra column.
    cli.set_defaults(n_training='background')
    return cli


def prepare(args, *, include_edges=False):
    if args.outdir.exists() or args.outdir.is_symlink():
        raise FileExistsError(f'Choose a new output directory: {args.outdir}')
    if args.labels == 'branch_id' and args.background is None:
        raise ValueError('Branch IDs require an explicit --background file.')
    if args.seed < 1:
        raise ValueError('Use a positive seed.')
    if args.structure_file is None and (args.reference_tip or args.chain is not None):
        raise ValueError('Supply --chain and --reference_tip only with --structure_file.')
    if args.structure_file is not None and not args.reference_tip:
        raise ValueError('Coordinate mapping requires --reference_tip.')
    sources = common.filenames(args)
    sources['weights'] = WEIGHTS
    inputs = {name: common.digest(path) for name, path in sources.items()}
    genes = sorted(set(pd.read_table(WEIGHTS, usecols=['heldout']).heldout) - {'none'})
    if args.omit_gene is not None and args.omit_gene not in genes:
        raise ValueError('Unknown --omit_gene. Choose from ' + ', '.join(genes))
    weights = load_weights(WEIGHTS, args.omit_gene, sequence_only=args.structure_file is None)
    focal = common.read_labels(args.focal)
    if args.background and set(focal).intersection(common.read_labels(args.background)):
        raise ValueError('The focal and background branches overlap.')
    fit = common.validate_prefit(args, sources) if args.iqtree_prefix else None
    records, sites = read_alignment(args.alignment_file)
    info = dict(sites=sites, warnings=[], coordinates=args.structure_file is not None)
    xyz, mapped, edges = None, None, None
    if args.structure_file is not None:
        args.chain = 'A' if args.chain is None else args.chain
        edges, mapped = map_structure(args, records, info, include_coordinates=True)
        if args.distance_diagnostics:
            edges = validate(edges, sites)
            info['nonlocal_contacts'] = int((edges.site_b - edges.site_a > 2).sum())
        xyz = np.full((sites, 3), np.nan)
        xyz[mapped.site.to_numpy() - 1] = mapped[['ca_x', 'ca_y', 'ca_z']].to_numpy()
    args.focal = args.focal.resolve()
    if args.background:
        args.background = args.background.resolve()
    prepared = sources, inputs, weights, fit, info, mapped, structural(xyz)
    return (*prepared, edges) if include_edges else prepared


def focal_estimates(root, args, options, weights, mapping, *, edges=None):
    projection = [*options, '--max_arity', '3']
    codon = codon_projections(projection)
    g, info, rates, n = common.load(projection)
    pairs, test, _, labels = common.holdout(root, args, g, info.parents)
    if np.isin(pairs[test], pairs[~test]).any():
        raise ValueError('The two groups share branches.')
    projected, y, by_codon = projections(g, n, pairs, *codon)
    ref, recovered = checked_reference(common.counts(root, pairs), projected)
    tv, valid = parent_distance(info.aa_parent[info.aa_rows], pairs)
    wide = divergence(tv, valid)
    matched, maps = [], None
    if args.distance_diagnostics:
        import focal_distance as distance
        if edges is not None:
            maps = distance.matched_features(info.aa_parent[info.aa_rows], pairs, edges, wide)
    fold = unmasked_fold(tv, valid, ~test, test, mapping)
    sites = pd.DataFrame(fold.x[:, :len(NAMES)], columns=['rank_' + k for k in NAMES])
    sites.insert(0, 'site', np.arange(1, len(sites) + 1))
    sites['background_pairs'] = valid[~test].sum(axis=0)
    sites['supported_focal_pairs'] = fold.active.sum(axis=0)
    sites['observed_n'] = y[test].sum(axis=0)
    out = pd.DataFrame(pairs[test], columns=KEY)
    out['dist_bl'] = ref['distance'][test]
    quartile = np.searchsorted(out.dist_bl.quantile([.25, .5, .75]).to_numpy(), out.dist_bl)
    out['quartile'] = 1 + quartile
    out['OCNany2spe'] = ref['obs_n'][test]
    out['OCSany2spe'] = ref['obs_s'][test]
    results, coefficients, strengths, predictive = [], [], [], []
    conditional = []
    for label in BASES:
        profile = (by_codon if label == 'codon' else
                   common.urn_profiles(g, info, g['_asrv_training_ids'], rates.n_rate))
        b = common.matches(profile, pairs)
        np.testing.assert_allclose(b.sum(axis=1), ref[label], rtol=1.e-9, atol=1.e-12)
        if args.site_predictions:
            conditional.append(conditional_sites.tables(label, b[test], y[test], fold, weights[label], quartile + 1))
        totals, allocation, params = predictions(b, y, wide, valid, ~test, fold, weights[label])
        strengths.append(dict(baseline=label, **params))
        syn = ref['codon_ecs' if label == 'codon' else 'ecs'][test]
        if maps is not None:
            matched.extend(distance.matched(out, label, b, y, syn, maps, test, g['float_tol']))
        data = out.assign(**{label: ref[label][test], 'codon_ECS' if label == 'codon' else 'ECSany2spe': syn})
        for name, e in [('none', ref[label][test]), *totals.items()]:
            result = out.assign(baseline=label, adjustment=name, ECNany2spe=e, ECSany2spe=syn)
            result['omegaCany2spe'] = common.omega(result.OCNany2spe, result.OCSany2spe, e, syn, g['float_tol'])
            results.append(result)
            damped = name.startswith('damped_')
            beta = weights[label].get(name.removeprefix('damped_'), np.zeros(len(NAMES)))
            slope = params['slope' if damped else 'raw_slope'] if name != 'none' else 0.
            active = beta * (params['h'] if damped else 1.)
            coefficients.append(dict(baseline=label, adjustment=name, slope=slope, **dict(zip(NAMES, active))))
            if name != 'none':
                data[label + ':' + name] = e
                data[label + ':' + name + ':allocation'] = allocation[name]
            stat = score(data, quartile, label, name)
            predictive.append(dict(baseline=label, adjustment=name, count_gain=stat['count_gain'],
                                   allocation_gain=stat['allocation_gain'], odds_gain=stat['odds_gain']))
    pairs_out = pd.concat(results, ignore_index=True)
    summary = common.summarize(pairs_out)
    tables = {'pairs.tsv.gz': pairs_out, 'branches.tsv': labels.drop(columns='n_training'), 'summary.tsv': summary,
              'contrast.tsv': common.compare(summary), 'coefficients.tsv': pd.DataFrame(coefficients),
              'calibration.tsv': pd.DataFrame(strengths), 'scores.tsv': pd.DataFrame(predictive), 'sites.tsv': sites}
    warnings = common.cautions(summary)
    analysis = {}
    if args.distance_diagnostics:
        diagnostics, cautions = distance.diagnostics(pairs_out, edges, matched)
        tables.update(diagnostics)
        warnings.extend(cautions)
        analysis['distance_diagnostics'] = distance.METHOD
    if conditional:
        placements, scores = zip(*conditional, strict=True)
        tables[conditional_sites.PREDICTIONS] = pd.concat(placements, ignore_index=True)
        tables[conditional_sites.SCORES] = pd.concat(scores, ignore_index=True)
        analysis['site_predictions'] = 'fixed_raw_pair_totals'
        if any(frame.impossible_cells.sum() > 0 for frame in scores):
            warnings.append('Some observed N matches lack a positive site expectation. Their scores are undefined.')
    if args.exclude_sister_pair != 'yes':
        warnings.append('The coefficients were trained after excluding sister pairs.')
    if not fold.active.any():
        warnings.append('No sites have shared focal and background support.')
    if mapping is not None and not sites.rank_P.any():
        warnings.append('Packing has no variation on the mapped sites with training support.')
    return tables, dict(training_pairs=int((~test).sum()), focal_pairs=int(test.sum()),
                        background_ocn=float(ref['obs_n'][~test].sum()), background_ocs=float(ref['obs_s'][~test].sum()),
                        float_tolerance=float(g['float_tol']), warnings=warnings, positive_at_printed_zero=recovered,
                        **analysis)


def run(args):
    sources, inputs, weights, fit, info, mapped, mapping, edges = prepare(args, include_edges=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        options = common.search_checked(root, args, sources)
        if fit is None:
            report, = (root / 'iqtree').glob('*.iqtree')
            fit = {**common.fit_info(report), 'mode': 'new'}
        (root / 'projection').mkdir()
        with chdir(root / 'projection'), (root / 'projection.log').open('w') as log, \
                redirect_stdout(log), redirect_stderr(log):
            tables, analysis = focal_estimates(root, args, options, weights, mapping, edges=edges)
        if inputs != {k: common.digest(path) for k, path in sources.items()}:
            raise ValueError('An input changed during estimation.')
        if len(tables['sites.tsv']) != info['sites']:
            raise ValueError('Unexpected change of alignment columns.')
        if mapped is not None:
            tables['mapping.tsv'] = mapped
        metadata = dict(status='complete', csubst=__version__, inputs=inputs, iqtree=fit, seed=args.seed,
                        genetic_code=1, labels=args.labels, unrounded_counts=True, structure=info,
                        exclude_sister_pair=args.exclude_sister_pair, omitted=args.omit_gene, **analysis)
        return common.publish(root, args.outdir, tables, metadata)


if __name__ == '__main__':
    cli = parser()
    try:
        status = run(cli.parse_args())
    except (ValueError, OSError, RuntimeError) as exc:
        cli.error(str(exc))
    for message in status['structure']['warnings'] + status['warnings']:
        print('Warning:', message, file=sys.stderr)
    print('Scored', status['focal_pairs'], 'focal pairs using', status['training_pairs'], 'background pairs.')
