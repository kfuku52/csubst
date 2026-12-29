"""Command-line interface for :mod:`csubst`."""

import argparse
import contextlib
import datetime
import io
import os
import sys
import time

from csubst import __version__
from csubst import cli_io
from csubst import runtime
from csubst import output_safety
from csubst.recoding_config import DEFAULT_SA_BACKEND, SA_BACKENDS


class _TeeTextStream(object):
    def __init__(self, primary, secondary):
        self.primary = primary
        self.secondary = secondary
        self.encoding = getattr(primary, 'encoding', None)
        self.errors = getattr(primary, 'errors', None)

    def write(self, text):
        self.primary.write(text)
        return self.secondary.write(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        self.primary.flush()
        self.secondary.flush()

    def isatty(self):
        return bool(getattr(self.primary, 'isatty', lambda: False)())

    def fileno(self):
        return self.primary.fileno()


def strtobool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {'y', 'yes', 't', 'true', 'on', '1'}:
        return True
    if value in {'n', 'no', 'f', 'false', 'off', '0'}:
        return False
    raise argparse.ArgumentTypeError('invalid truth value: {}'.format(value))


def _add_advanced_argument(parser, *args, **kwargs):
    show_advanced = bool(kwargs.pop('show_advanced', False))
    if not show_advanced:
        kwargs['help'] = argparse.SUPPRESS
    return parser.add_argument(*args, **kwargs)


def _add_database_search_arguments(parser, *, show_advanced=True):
    _add_advanced_argument(parser, '--alphafold_version', show_advanced=show_advanced,
                           metavar='latest|N', default='latest',
                           help='default=%(default)s. AlphaFold DB model version for besthit retrieval. '
                                'Use latest to follow the prediction API, or a positive version number to pin the model.')
    _add_advanced_argument(parser, '--database_search', show_advanced=show_advanced,
                           choices=['remote', 'local'], default='remote',
                           help='default=%(default)s. Where to run besthit sequence searches. '
                                'Local mode keeps the query on this machine. Structure retrieval and annotation can use hit IDs online.')
    _add_advanced_argument(parser, '--blastp_db', show_advanced=show_advanced, metavar='PATH',
                           help='Local BLAST+ protein database prefix with UniProt accessions for swissmodel, alphafold, or alphafill.')
    _add_advanced_argument(parser, '--mmseqs_db', show_advanced=show_advanced, metavar='PATH',
                           help='Local MMseqs2 protein database prefix with PDB entry identifiers for pdb.')


def _normalize_help_argv(argv):
    show_advanced = '--help-advanced' in argv
    normalized = ['--help' if token == '--help-advanced' else token for token in argv]
    return normalized, show_advanced


def _default_prostt5_cache_file():
    return "csubst_prostt5_cache.tsv"


def _default_sa_state_cache_file():
    return "csubst_3di_state_cache.npz"


_OUTPUT_NAMESPACE_DEFAULTS = {
    'benchmark': {
        'outdir': 'csubst_benchmark',
        'output_prefix': 'csubst',
    },
    'benchmark-plot': {
        'outdir': 'csubst_benchmark_plot',
        'output_prefix': 'csubst',
    },
    'doctor': {
        'outdir': 'csubst_doctor',
        'output_prefix': 'csubst',
    },
    'simulate': {
        'outdir': 'csubst_simulate',
        'output_prefix': 'csubst',
    },
    'scan': {
        'outdir': 'csubst_scan',
        'output_prefix': 'csubst',
    },
    'search': {
        'outdir': 'csubst_search',
        'output_prefix': 'csubst',
    },
    'analyze': {
        'outdir': 'csubst_search',
        'output_prefix': 'csubst',
    },
    'inspect': {
        'outdir': 'csubst_inspect',
        'output_prefix': 'csubst',
    },
    'sites': {
        'outdir': 'csubst_sites',
        'output_prefix': 'csubst',
    },
    'site': {
        'outdir': 'csubst_sites',
        'output_prefix': 'csubst',
    },
}


def _get_subcommand_label(args, default_name):
    subcommand = str(getattr(args, 'subcommand', '')).strip()
    if subcommand == '':
        return default_name
    return subcommand


def _resolve_output_namespace_defaults(argv):
    tokens_with_values = {'--outdir', '--output_prefix', '--log_file'}
    i = 0
    while i < len(argv):
        token = str(argv[i])
        if token in tokens_with_values:
            i += 2
            continue
        if any([token.startswith(opt + '=') for opt in tokens_with_values]):
            i += 1
            continue
        if token.startswith('-'):
            i += 1
            continue
        defaults = _OUTPUT_NAMESPACE_DEFAULTS.get(token, None)
        if defaults is not None:
            return dict(defaults)
        break
    return {
        'outdir': '.',
        'output_prefix': 'csubst',
    }


def _add_output_namespace_args(
    parser,
    default_outdir='.',
    default_prefix='csubst',
    include_outdir=True,
    include_output_prefix=True,
    include_log_file=True,
    log_default='',
):
    if include_outdir:
        parser.add_argument('--outdir', metavar='PATH', default=default_outdir, type=str,
                            help='default=%(default)s: Output directory for generated files.')
    if include_output_prefix:
        parser.add_argument('--output_prefix', metavar='STEM', default=default_prefix, type=str,
                            help='default=%(default)s: Output filename stem used inside --outdir.')
    if include_log_file:
        parser.add_argument('--log_file', metavar='PATH', default=log_default, type=str,
                            help='default=infer from --outdir/--output_prefix: PATH to log file. '
                                 'Relative paths are resolved under --outdir. Must not refer to an input file.')


def _make_output_parent_parser(default_outdir='.', default_prefix='csubst'):
    parser = argparse.ArgumentParser(add_help=False)
    _add_output_namespace_args(
        parser,
        default_outdir=default_outdir,
        default_prefix=default_prefix,
        log_default=argparse.SUPPRESS,
    )
    return parser


def _resolve_output_layout_from_argv(argv):
    defaults = _resolve_output_namespace_defaults(argv)
    values = {
        'outdir': defaults['outdir'],
        'output_prefix': defaults['output_prefix'],
        'log_file': '',
    }
    option_to_key = {
        '--outdir': 'outdir',
        '--output_prefix': 'output_prefix',
        '--log_file': 'log_file',
    }
    i = 0
    argv = list(argv)
    while i < len(argv):
        token = str(argv[i])
        for option, key in option_to_key.items():
            if token.startswith(option + '='):
                values[key] = token.split('=', 1)[1]
                break
            if token == option:
                if (i + 1 < len(argv)) and (not str(argv[i + 1]).startswith('-')):
                    values[key] = str(argv[i + 1])
                    i += 1
                break
        i += 1
    try:
        layout = {
            'outdir': values['outdir'],
            'output_prefix': values['output_prefix'],
            'log_file': values['log_file'],
        }
        runtime.ensure_output_layout(layout, create_dir=True)
        return layout
    except Exception:
        return runtime.ensure_output_layout({})


def _is_informational_invocation(argv):
    if len(argv) == 0:
        return True
    return any(str(token) in {'-h', '--help', '--help-advanced', '--version'} for token in argv)


def get_global_parameters_or_exit(args):
    try:
        runtime.configure_native_threads(getattr(args, 'blas_threads', 1))
        from csubst import param

        return param.get_global_parameters(args)
    except (ValueError, AssertionError) as e:
        sys.stderr.write(str(e).strip() + '\n')
        sys.exit(2)

def command_dataset(args):
    print('csubst dataset start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_dataset import main_dataset
    main_dataset(g)
    print('csubst dataset: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst dataset end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


def command_download(args):
    print('csubst download start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    from csubst.main_download import main_download
    main_download(vars(args))
    print('csubst download: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst download end:', datetime.datetime.now(datetime.timezone.utc), flush=True)

def command_simulate(args):
    print('csubst simulate start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_simulate import main_simulate
    main_simulate(g)
    print('csubst simulate: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst simulate end:', datetime.datetime.now(datetime.timezone.utc), flush=True)

def command_sites(args):
    command_label = _get_subcommand_label(args, 'sites')
    print('csubst {} start:'.format(command_label), datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    if str(getattr(args, 'log_file', '')).strip() == '':
        args.log_file = runtime.default_site_log_path(base_dir=os.getcwd(), create_dir=False)
    g = get_global_parameters_or_exit(args)
    from csubst.main_sites import main_sites
    main_sites(g)
    print('csubst {}: Time elapsed: {:,} sec'.format(command_label, int(time.time() - start)))
    print('csubst {} end:'.format(command_label), datetime.datetime.now(datetime.timezone.utc), flush=True)
    if (g['pdb'] is not None):
        # This should be executed at the very end, otherwise CSUBST's main process is killed.
        from csubst.parser_pymol import quit_pymol
        quit_pymol()

def command_search(args):
    command_label = _get_subcommand_label(args, 'search')
    print('csubst {} start:'.format(command_label), datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_analyze import main_analyze
    main_analyze(g)
    print('csubst {}: Time elapsed: {:,} sec'.format(command_label, int(time.time() - start)))
    print('csubst {} end:'.format(command_label), datetime.datetime.now(datetime.timezone.utc), flush=True)


def command_scan(args):
    print('csubst scan start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst import scan_bootstrap
    g["scan_cli_options"] = scan_bootstrap.capture_options(args, _build_parser(show_advanced=True))
    from csubst.main_scan import main_scan
    main_scan(g)
    print('csubst scan: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst scan end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


def command_benchmark(args):
    print('csubst benchmark start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_benchmark import main_benchmark
    main_benchmark(g)
    print('csubst benchmark: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst benchmark end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


def command_benchmark_plot(args):
    print('csubst benchmark-plot start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_benchmark_plot import main_benchmark_plot
    main_benchmark_plot(g)
    print('csubst benchmark-plot: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst benchmark-plot end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


def command_doctor(args):
    print('csubst doctor start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_doctor import main_doctor
    main_doctor(g)
    print('csubst doctor: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst doctor end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


command_site = command_sites
command_analyze = command_search

def command_inspect(args):
    print('csubst inspect start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    start = time.time()
    g = get_global_parameters_or_exit(args)
    from csubst.main_inspect import main_inspect
    main_inspect(g)
    print('csubst inspect: Time elapsed: {:,} sec'.format(int(time.time() - start)))
    print('csubst inspect end:', datetime.datetime.now(datetime.timezone.utc), flush=True)


def _add_search_subcommand_args(parser, show_advanced=False):
    # branch combinations
    parser.add_argument('--max_arity', metavar='INTEGER', default=2, type=int,
                        help='default=%(default)s: The maximum combinatorial number of branches (K). '
                             'Set 2 for branch pairs. 3 or larger for higher-order combinations.')
    parser.add_argument('--exhaustive_until', metavar='INTEGER', default=2, type=int,
                        help='default=%(default)s: Analyze all independent branch combinations until specified arity (K). '
                             'Be careful of combinatorial explosion if set to 3 or higher. '
                             'Set to 1 for foreground-only analysis.')
    parser.add_argument('--max_combination', metavar='INTEGER', default=10000, type=int,
                        help='default=%(default)s: Maximum number of eligible K-1 combinations retained to generate K '
                             'during heuristic search. Apply cutoff and foreground selection before this limit. '
                             'Rank by --cutoff_stat in its specified order, with the first stat most prioritized; '
                             'regex matches within one stat follow table column order. '
                             'This does not cap the number of generated K combinations.')
    parser.add_argument('--exclude_sister_pair', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Set to "yes" for excluding sister branches in branch combination analysis.')
    parser.add_argument('--high_order_pruning', choices=['all_cutoffs', 'ocn_bound', 'auto'],
                        default='all_cutoffs',
                        help='default=%(default)s: all_cutoffs requires each retained subset to pass every cutoff. '
                             'ocn_bound expands subsets meeting a literal OCNany2spe minimum and applies any '
                             'omegaCany2spe cutoff to hits. This can generate more candidates and change which '
                             'subsets survive --max_combination. auto uses ocn_bound for supported cutoff '
                             'expressions and all_cutoffs otherwise.')
    parser.add_argument('--min_ocn_site_pp', metavar='FLOAT', default=0.0, type=float,
                        help='default=%(default)s: For each OCN cutoff, sum only site contributions with '
                             'combination-level probability >= this value (0 to 1). Export the sum as '
                             'cutoff_OCN<stat>. Raw OCN and omegaC use all sites.')
    parser.add_argument('--cutoff_stat', metavar='[STAT1,VALUE1|STAT2,VALUE2|...]',
                        default='OCNany2spe,2.0|omegaCany2spe,5.0', type=str,
                        help='default=%(default)s: Cutoff statistics for searching higher-order branch combinations. '
                             'STAT is a column in csubst_cb_N.tsv. Regular expressions are supported. '
                             'e.g., "N_sub_[0-9]+" to specify the number of branch-wise nonsynonymous substitutions '
                             'in all branches. VALUE is the minimum value, '
                             'and branch combinations with smaller values will be excluded.')
    parser.add_argument('--output_stat', metavar='STAT1,STAT2,...',
                        default='any2any,any2dif,any2spe', type=str,
                        help='default=%(default)s: Comma-delimited combinatorial-substitution statistics '
                             'to compute and report. Choose from '
                             'any2any, any2spe, any2dif, dif2any, dif2spe, dif2dif, '
                             'spe2any, spe2spe, spe2dif.')
    parser.add_argument('--branch_dist', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Report patristic distance between branch parents (dist_bl), '
                             'the historical ordered distance (dist_bl_legacy), and topological distance.')
    # Substitution outputs
    parser.add_argument('--b', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Branch output. Set "yes" to generate the output tsv.')
    parser.add_argument('--s', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Site output. Set "yes" to generate the output tsv.')
    parser.add_argument('--cs', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Combinatorial-site output. Set "yes" to generate the output tsv.')
    parser.add_argument('--cb', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Combinatorial-branch output. Set "yes" to generate the output tsv.')
    parser.add_argument('--bs', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Branch-site output. Set "yes" to generate the output tsv.')
    parser.add_argument('--cbs', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Combinatorial-branch-site output. Set "yes" to generate the output tsv.')
    # Omega_C calculation
    parser.add_argument('--expectation_method', metavar='codon_model|urn', default=None, type=str,
                        choices=['codon_model', 'urn'],
                        help='default=codon_model: Method to calculate omega_C expected values. '
                             '"codon_model" utilizes a codon substitution model in ancestral-state reconstruction. '
                             'In addition to base substitution models, codon frequencies and among-site rate '
                             'heterogeneity are taken into account. '
                             'Described in Fukushima and Pollock (2023, https://doi.org/10.1038/s41559-022-01932-7). '
                             '"urn" uses among-site randomization (weighted urn sampling). '
                             'For 3Di direct ASR, N automatically uses a fitted uniform 3Di GTR model; '
                             'S retains the codon model. Translate ASR requires explicit "urn".')
    parser.add_argument('--urn_model', metavar='wallenius|fisher|factorized_approx', default=None, type=str,
                        choices=['wallenius', 'fisher', 'factorized_approx'],
                        help='default=wallenius: Urn expectation model used when --expectation_method urn. '
                             '"wallenius" uses Wallenius-type inclusion probabilities; '
                             '"fisher" uses Fisher-type inclusion probabilities; '
                             '"factorized_approx" uses the legacy factorized approximation.')
    parser.add_argument('--calc_omegaC_pvalue', '--calc_omega_pvalue',
                        dest='calc_omega_pvalue', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Experimental feature. Estimate branch-combination-wise one-sided empirical '
                             'P values of omega_C under fitted count nulls (--expectation_method urn only). '
                             'dif categories and empirical/auto pseudocounts require the poisson null. '
                             'When --calibrate_longtail is active, uncalibrated P/Q columns are retained as "_nocalib" and calibrated P/Q values are recomputed.')
    advanced_statistics = parser.add_argument_group('advanced statistical tuning')
    _add_advanced_argument(advanced_statistics, '--urn_wallenius_expectation', show_advanced=show_advanced,
                        choices=['auto', 'exact', 'quadrature'], default='auto',
                        help='Default: auto. Uses exact special cases and bounded enumeration, then an approximate mean. '
                             'exact rejects cases exceeding the enumeration budget. '
                             'quadrature uses numerical integration for precision checks.')
    _add_advanced_argument(advanced_statistics, '--asrv_training_branches', show_advanced=show_advanced,
                        default='all', metavar='all|background|IDS',
                        help='Branches used to learn empirical site weights. background excludes the union '
                             'of foreground and marginal target branches. IDS are comma-separated branch IDs. '
                             'Evaluation branch totals are unchanged; ASR can still share information.')
    _add_advanced_argument(advanced_statistics, '--asrv_posterior_draws', show_advanced=show_advanced,
                        metavar='INTEGER', default=0, type=int,
                        help='Average Wallenius expectations over this many shared site-rate assignments from joint ASR. '
                             'Requires --asrv file. The default (0) uses fixed site-rate weights.')
    _add_advanced_argument(advanced_statistics, '--asrv_concentration', show_advanced=show_advanced,
                        default=None, type=float, metavar='FLOAT',
                        help='Optional total uniform-prior mass for sn/each/file_each. Overrides per-site '
                             'asrv_dirichlet_alpha; fixed total mass does not grow with valid site count.')
    _add_advanced_argument(advanced_statistics, '--urn_n_regions', show_advanced=show_advanced,
                        default='', metavar='START-END,...',
                        help='Experimental empirical_all urn: fix branch N totals separately in each '
                             'prespecified, nonoverlapping 1-based alignment codon interval and the remaining sites.')
    _add_advanced_argument(advanced_statistics, '--asrv_report', show_advanced=show_advanced,
                        default='no', type=strtobool, metavar='yes|no',
                        help='Write detailed per-category weight diagnostics in urn_provenance.json. '
                             'Basic provenance is always written for urn analyses.')

    _add_advanced_argument(advanced_statistics, '--omegaC_pvalue_null_model', '--omega_pvalue_null_model',
                        dest='omega_pvalue_null_model', show_advanced=show_advanced,
                        metavar='hypergeom|poisson|poisson_full|nbinom', default='hypergeom', type=str,
                        choices=['hypergeom', 'poisson', 'poisson_full', 'nbinom'],
                        help='default=%(default)s: Experimental feature. Null count generator for --calc_omegaC_pvalue. '
                             '"hypergeom" uses legacy site-subset randomization with integer draw sizes. '
                             '"poisson" uses factorized branch/site continuous-rate nulls (Poisson sampling from expected counts). '
                             '"poisson_full" uses observed branch-specific site masses to obtain an urn-overlap mean, then samples counts; '
                             '"nbinom" adds Gamma-Poisson overdispersion on factorized mean counts. '
                             'Poisson supports joint dif categories and empirical/auto pseudocounts when category means are compatible. '
                             'These are fitted count nulls, not full phylogenetic simulations; calibration is not established.')
    _add_advanced_argument(advanced_statistics, '--omegaC_pvalue_nbinom_alpha', '--omega_pvalue_nbinom_alpha',
                        dest='omega_pvalue_nbinom_alpha', show_advanced=show_advanced,
                        metavar='auto|FLOAT', default='auto', type=str,
                        help='default=%(default)s: Experimental feature. Overdispersion coefficient for '
                             '--omegaC_pvalue_null_model nbinom. Variance is mean + alpha*mean^2. '
                             '"auto" estimates alpha from observed-vs-expected count dispersion.')
    _add_advanced_argument(advanced_statistics, '--omegaC_pvalue_niter_schedule', '--omega_pvalue_niter_schedule',
                        dest='omega_pvalue_niter_schedule', show_advanced=show_advanced,
                        metavar='0|N1,N2,...', default='0', type=str,
                        help='default=%(default)s: Experimental feature. Iteration schedule for staged '
                             '--calc_omegaC_pvalue refinement under all --omegaC_pvalue_null_model modes '
                             '(upper-tail edge focused). '
                             'Set 0 (auto) for stages (100,1000). Smoothed, joint-category and calibrated tests use '
                             'the final budget for all rows; other base tests retain adaptive refinement. '
                             'Custom values should be comma-delimited strictly increasing integers '
                             '(e.g., 200,2000,10000).')
    _add_advanced_argument(advanced_statistics, '--omegaC_pvalue_refine_upper_edge_bins', '--omega_pvalue_refine_upper_edge_bins',
                        dest='omega_pvalue_refine_upper_edge_bins', show_advanced=show_advanced,
                        metavar='INTEGER', default=2, type=int,
                        help='default=%(default)s: Experimental feature. Number of upper-tail p-value edge bins '
                             'used to select rows for the next refinement stage. '
                             'Rows with exceedance rank <= this value are refined; set 0 to disable.')
    _add_advanced_argument(advanced_statistics, '--omegaC_pvalue_rounding', '--omega_pvalue_rounding',
                        dest='omega_pvalue_rounding', show_advanced=show_advanced,
                        metavar='round|stochastic|floor|ceil', default='stochastic', type=str,
                        choices=['round', 'stochastic', 'floor', 'ceil'],
                        help='default=%(default)s: Experimental feature. How fractional branch-wise substitution masses are converted to '
                             'integer draw sizes in randomization for --calc_omegaC_pvalue. '
                             '"round" reproduces legacy behavior; "stochastic" applies per-iteration '
                             'stochastic rounding; "floor"/"ceil" provide deterministic lower/upper bounds.')
    parser.add_argument('--urn_estimator', metavar='independent|pooled', choices=['independent', 'pooled'],
                        default=argparse.SUPPRESS,
                        help='For the empirical_all urn (including eligible auto), fit N and S site and route '
                             'rates independently (default), or use the earlier pooled estimator. '
                             'Omit both estimator options to allow auto to fall back to each.')
    parser.add_argument('--urn_n_site_rates', metavar='n|ns', choices=['n', 'ns'], default=argparse.SUPPRESS,
                        help='Select the pooled estimator for empirical_all or set the N allocation profile for '
                             'held-out empirical pairs. Use nonsynonymous mass alone (n, 1.19.16) or N+S '
                             '(ns, 1.19.15). Incompatible with --urn_estimator independent.')
    parser.add_argument('--asrv', metavar='auto|empirical_all|empirical|no|pool|sn|each|file|file_each', default='auto', type=str,
                        choices=['auto', 'empirical_all', 'empirical', 'no', 'pool', 'sn', 'each', 'file', 'file_each'],
                        help='default=%(default)s: Select site weighting for urn expectations. '
                             'This option is used with --expectation_method urn but not with --expectation_method codon_model. '
                             'Auto uses empirical_all for supported joint codon expectations at every arity, '
                             'preserving each branch\'s observed N and S totals and fitting rates on all eligible '
                             'branches, including evaluated branches. '
                             'Use empirical for four-fold cross-fitting at K=2. Auto uses each for other workflows. '
                             '"no", No ASRV, meaning a uniform rate among sites. '
                             '"pool", All categories of substitutions are pooled to calculate a single set of ASRV. '
                             '"sn", Synonymous and nonsynonymous substitutions are processed individually '
                             'to calculate their respective ASRVs (2 sets). '
                             '"each", Each of 61x60 patterns of substitutions are processed individually '
                             'to calculate their respective ASRVs. '
                             '"file", ASRV is obtained from the IQ-TREE\'s .rate file (1 set). '
                             '"file_each", Hybrid of site-rate and category-specific empirical site mass. ')
    _add_advanced_argument(advanced_statistics, '--asrv_dirichlet_alpha', show_advanced=show_advanced,
                        metavar='FLOAT', default=1.0, type=float,
                        help='default=%(default)s: Dirichlet pseudo-count alpha for branch-wise ASRV normalization '
                             'in --asrv sn/each/file_each. Set >0 to smooth sparse site-mass profiles.')
    advanced_epistasis = parser.add_argument_group('advanced epistasis options')
    _add_advanced_argument(advanced_epistasis, '--epistasis_apply_to', show_advanced=show_advanced,
                        metavar='N|S|NS', default='N', type=str,
                        help='default=%(default)s: Experimental feature. Expected-count channels for exploratory structure weighting. '
                             '"N" adjusts nonsynonymous expectations (ECN), '
                             '"S" adjusts synonymous expectations (ECS; useful as a negative-control check), '
                             '"NS" adjusts both.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_site_metric', show_advanced=show_advanced,
                        metavar='off|auto|degree|proximity|hybrid', default='off', type=str,
                        help='default=%(default)s: Experimental feature. Site-level structure feature for epistasis weighting. '
                             '"off" keeps epistasis-site-feature selection disabled by default '
                             '(auto-enabled when --epistasis_beta is active), '
                             '"degree" uses contact degree, '
                             '"proximity" uses distance-weighted local proximity, '
                             '"hybrid" averages degree/proximity z-scores, '
                             '"auto" selects hybrid when both are available (otherwise falls back).')
    _add_advanced_argument(advanced_epistasis, '--epistasis_context_file', show_advanced=show_advanced,
                        default='', type=str, metavar='PATH',
                        help='Independent branch context TSV: branch_key (JSON descendant taxa), context_1[, context_2]. Required for active structure weighting.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_context_source', show_advanced=show_advanced,
                        default='', type=str, metavar='TEXT',
                        help='Provenance of context independent of evaluation substitutions; independence is user-declared, not automatically established.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_cv_clades', show_advanced=show_advanced,
                        default=5, type=int, metavar='INT',
                        help='Target monophyletic blocks for nested CV (at least 3); ancestral connectors are prediction-only buffers.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_beta', show_advanced=show_advanced,
                        metavar='off|auto|FLOAT', default='off', type=str,
                        help='default=%(default)s: Experimental feature. Exploratory structure weighting; requires independent context and urn/ASRV sn. '
                             'Set "off"/0 to disable, a non-negative float for fixed strength, '
                             'or "auto" for clade-blocked nested CV. Incompatible with omegaC P values.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_beta_partition', show_advanced=show_advanced,
                        metavar='global|branch_depth', default='global', type=str,
                        help='default=%(default)s: Experimental feature. Scope of epistasis beta estimation. '
                             '"global" pools depths within each training fold/channel; '
                             '"branch_depth" tunes separately per depth bin, with clade holdouts in every bin.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_branch_depth_bins', show_advanced=show_advanced,
                        metavar='INT', default=3, type=int,
                        help='default=%(default)s: Experimental feature. Number of branch-depth bins for --epistasis_beta_partition branch_depth.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_feature_mode', show_advanced=show_advanced,
                        metavar='single|paired', default='single', type=str,
                        help='default=%(default)s: Experimental feature. Site-feature dimensionality for epistasis weighting. '
                             '"single" uses resolved --epistasis_site_metric only; '
                             '"paired" uses both degree and proximity when both are available.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_clip', show_advanced=show_advanced,
                        metavar='auto|FLOAT', default='3.0', type=str,
                        help='default=%(default)s: Experimental feature. Absolute clipping bound for the internal epistasis score '
                             'before exponentiation. Set a positive float or "auto".')
    _add_advanced_argument(advanced_epistasis, '--epistasis_joint_auto', show_advanced=show_advanced,
                        metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Experimental feature. Jointly optimize epistasis alpha/clip with beta CV. '
                             'When enabled with --epistasis_beta auto, the best (alpha, clip, beta) tuple is selected by CV score.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_joint_alpha_grid', show_advanced=show_advanced,
                        metavar='FLOAT,FLOAT,...', default='0,0.5,1,2', type=str,
                        help='default=%(default)s: Experimental feature. Candidate ASRV Dirichlet alpha grid for --epistasis_joint_auto.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_joint_clip_grid', show_advanced=show_advanced,
                        metavar='FLOAT,FLOAT,...', default='1.5,2,2.5,3,4,5', type=str,
                        help='default=%(default)s: Experimental feature. Candidate clip grid for --epistasis_joint_auto.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_degree_file', show_advanced=show_advanced,
                        metavar='PATH', default='', type=str,
                        help='default=%(default)s: Experimental feature. Optional precomputed site-wise structure-degree table. '
                             'If omitted, structure degree is computed during search when --epistasis_pdb is set.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_pdb', show_advanced=show_advanced,
                        metavar='PATH/PDB_CODE/besthit', default='', type=str,
                        help='default=%(default)s: Experimental feature. Structure source for search-time epistasis degree generation. '
                             'PATH: local structure file; PDB code: fetched from PDB; '
                             '"besthit": sequence search and best-hit retrieval. See --database_search.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_database', show_advanced=show_advanced,
                        metavar='DATABASE1,DATABASE2,...', default='swissmodel,pdb,alphafold,alphafill', type=str,
                        help='default=%(default)s: Experimental feature. Comma-delimited database priority for --epistasis_pdb besthit. '
                             'Supported: swissmodel, pdb, alphafold, alphafill.')
    _add_database_search_arguments(advanced_epistasis, show_advanced=show_advanced)
    _add_advanced_argument(advanced_epistasis, '--epistasis_database_evalue_cutoff', show_advanced=show_advanced,
                        metavar='FLOAT', default=1.0, type=float,
                        help='default=%(default)s: Experimental feature. E-value cutoff for --epistasis_pdb besthit searches.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_database_minimum_identity', show_advanced=show_advanced,
                        metavar='FLOAT', default=0.25, type=float,
                        help='default=%(default)s: Experimental feature. Minimum sequence identity for MMseqs2 PDB search in --epistasis_pdb besthit.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_database_timeout', show_advanced=show_advanced,
                        metavar='FLOAT', default=30.0, type=float,
                        help='default=%(default)s: Experimental feature. Network timeout in seconds for --epistasis_pdb besthit retrieval.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_user_alignment', show_advanced=show_advanced,
                        metavar='PATH', default='', type=str,
                        help='default=%(default)s: Experimental feature. Optional user-provided protein alignment for mapping structure residues '
                             'to alignment sites in search-time epistasis degree generation.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_contact_distance', show_advanced=show_advanced,
                        metavar='FLOAT', default=8.0, type=float,
                        help='default=%(default)s: Experimental feature. CA-CA distance threshold (Angstrom) used to compute structure contact degree.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_mafft_exe', show_advanced=show_advanced,
                        metavar='PATH', default='mafft', type=str,
                        help='default=%(default)s: Experimental feature. PATH to mafft executable for search-time structure mapping.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_mafft_op', show_advanced=show_advanced,
                        metavar='FLOAT', default=-1, type=float,
                        help='default=%(default)s: Experimental feature. mafft --op value for search-time structure mapping. -1 uses default.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_mafft_ep', show_advanced=show_advanced,
                        metavar='FLOAT', default=-1, type=float,
                        help='default=%(default)s: Experimental feature. mafft --ep value for search-time structure mapping. -1 uses default.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_pymol_max_num_chain', show_advanced=show_advanced,
                        metavar='INT', default=20, type=int,
                        help='default=%(default)s: Experimental feature. Maximum chain count threshold for candidate structures in --epistasis_pdb besthit.')
    _add_advanced_argument(advanced_epistasis, '--epistasis_degree_outfile', show_advanced=show_advanced,
                        metavar='PATH', default='csubst_epistasis_structure_degree.tsv', type=str,
                        help='default=%(default)s: Experimental feature. Output TSV path for search-time structure degree table.')
    parser.add_argument('--pseudocount_alpha', metavar='FLOAT|auto', default='0.0', type=str,
                        help='default=%(default)s: Dirichlet pseudo-count alpha for convergence-statistic '
                             'shrinkage. Set 0 to disable smoothing. '
                             'Use "auto" for Empirical-Bayes alpha estimation.')
    parser.add_argument('--pseudocount_mode', metavar='none|symmetric|empirical', default='none', type=str,
                        choices=['none', 'symmetric', 'empirical'],
                        help='default=%(default)s: Pseudocount mode. '
                             '"none" keeps legacy behavior; '
                             '"symmetric" applies equal pseudo-counts; '
                             '"empirical" shrinks toward global substitution-category frequencies.')
    _add_advanced_argument(advanced_statistics, '--pseudocount_target', show_advanced=show_advanced,
                        metavar='observed|expected|both', default='both', type=str,
                        choices=['observed', 'expected', 'both'],
                        help='default=%(default)s: Apply pseudo-counts to observed counts, expected counts, or both.')
    _add_advanced_argument(advanced_statistics, '--pseudocount_report', show_advanced=show_advanced,
                        action='store_true',
                        help='Write pseudocount configuration and pre-smoothing sparsity diagnostics to logs and outputs.')
    parser.add_argument('--calibrate_longtail', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Calibrate dS_C to match the distribution range of dS_C with dN_C '
                             'by quantile-based transformation. This sensitivity analysis is off by default; '
                             'it changes higher-arity candidate selection when enabled.')
    parser.add_argument('--longtail_method', default='independent_null', choices=['empirical', 'independent_null'],
                        help='default=%(default)s: Empirical full-table reference or per-combination independent fitted-null reference. Requires --calibrate_longtail yes. Independent null requires urn expectations and fixed symmetric or zero pseudocounts; dif requires the poisson null.')
    _add_advanced_argument(advanced_statistics, '--longtail_null_niter', show_advanced=show_advanced,
                          default=1000, type=int, help='default=%(default)s: Independent calibration draws per combination (>=100); distinct from p-value draws.')
    _add_advanced_argument(advanced_statistics, '--longtail_test_block_size', show_advanced=show_advanced,
                          default=256, type=int, help='default=%(default)s: Joint Poisson and calibrated test-statistic block size; does not change the random draws.')


def _add_scan_subcommand_args(parser, show_advanced=False):
    parser.add_argument('--scan_unit_mode', metavar='lineage|stem|clade', default='clade', type=str,
                        choices=['lineage', 'stem', 'clade'],
                        help='default=%(default)s: Definition of independent foreground support units. '
                             '"lineage" uses each nonzero lineage ID in --foreground as one unit and follows '
                             '--fg_stem_only for its candidate branches; "stem" splits disconnected foreground '
                             'regions into separate units and scans only each stem branch; "clade" uses the same '
                             'automatic split but scans all branches within each foreground clade. '
                             'The stem and clade modes allow all foreground rows to use the same nonzero lineage ID.')
    parser.add_argument('--scan_match', metavar='MATCH1,MATCH2,...', default='any2spe', type=str,
                        help='default=%(default)s: Comma-delimited recurrent substitution pattern classes to scan. '
                             'Choose from any2any, any2spe, any2dif, spe2any, spe2spe, spe2dif, '
                             'dif2any, dif2spe, dif2dif, or "all".')
    parser.add_argument('--scan_min_event_pp', metavar='FLOAT', default=0.5, type=float,
                        help='default=%(default)s: Minimum posterior probability for candidate discovery and foreground-unit support calls. '
                             'With --scan_rate_event_mode posterior_sum, this threshold does not filter the event mass used for rate scores.')
    parser.add_argument('--scan_min_support', metavar='FRACTION|INTEGER', default='2', type=str,
                        help='default=%(default)s: Minimum foreground-unit support for a scanned candidate. '
                             'Integer tokens (including "1") are counts; decimal/scientific values <=1 are fractions.')
    parser.add_argument('--scan_min_event_count', type=float, default=0.5,
                        help='Minimum posterior mean jump count for bridge discovery/support; may exceed one.')
    parser.add_argument('--scan_observation', choices=['marginal', 'joint', 'bridge'], default=None,
                        help='Scan-specific override of --substitution_posterior (default: joint). Bridge selects posterior mean CTMC jump counts. Joint/bridge require endpoint exposure and raw lengths.')
    parser.add_argument('--scan_rate_exposure', metavar='q_weighted|state_aware|raw_branch_length|endpoint', default=None, type=str,
                        choices=['state_aware', 'raw_branch_length', 'q_weighted', 'endpoint'],
                        help='Default: endpoint for joint/bridge, q_weighted for marginal. Exposure model for the exploratory scan rate score. '
                             '"state_aware" counts only branch length whose parent state can produce the candidate substitution; '
                             '"q_weighted" integrates candidate codon-transition rates over the parent codon posterior '
                             'or, with --scan_rate_length n_rescaled, uses their conditional probability among outgoing nonsynonymous transitions. '
                             'For --nonsyn_recode 3di20, q_weighted resolves to state_aware because a codon-model Q is not a 3Di Q. '
                             '"endpoint" uses finite-time codon endpoint probabilities and requires raw model lengths, '
                             'posterior_sum events. Joint supports fitted discrete rate categories. Its exposure is expected endpoint events; '
                             'With bridge observations, it instead integrates expected jump counts. Analytical P values use a Poisson approximation.')
    parser.add_argument('--scan_rate_event_mode', metavar='called|posterior_sum', default='posterior_sum', type=str,
                        choices=['called', 'posterior_sum'],
                        help='default=%(default)s: Event mass used for the exploratory scan rate score. '
                             'Both modes sum fractional posterior mass. "called" uses events passing --scan_min_event_pp; '
                             '"posterior_sum" keeps candidate discovery/support thresholded but sums all matching posterior event mass.')
    parser.add_argument('--scan_other_scope', metavar='all|sister', default='all', type=str,
                        choices=['all', 'sister'],
                        help='default=%(default)s: Non-target branch set used as the control in scan rate P values. '
                             '"all" uses all non-foreground branches; "sister" uses sister branches for foreground rows.')
    parser.add_argument('--scan_rate_length', metavar='raw|sn_rescaled|n_rescaled', default=None, type=str,
                        choices=['raw', 'sn_rescaled', 'n_rescaled'],
                        help='Default: raw for joint/bridge, n_rescaled for marginal. Branch-length scale used for the exploratory scan rate score. '
                             '"n_rescaled" uses CSUBST nonsynonymous-substitution branch lengths; '
                             '"raw" uses IQ-TREE/tree branch lengths; "sn_rescaled" uses CSUBST S+N branch lengths.')
    parser.add_argument('--scan_analytic_pvalue', choices=['none', 'endpoint_mixture'], default='none',
                        help='default=%(default)s: Opt-in analytical endpoint-enrichment P from a fixed '
                             'codon-tree mixture likelihood ratio; integrates ancestors and rate categories. '
                             'Requires --scan_pvalue_calibration none. Fitted-model uncertainty remains uncalibrated.')
    parser.add_argument('--scan_analytic_profile', default=None, metavar='PATH',
                        help='Frozen independent-training endpoint mixture profile. Requires endpoint_mixture. '
                             'Do not train or choose this profile on the tested alignment.')
    parser.add_argument('--scan_pvalue_calibration', metavar='none|candidate_fixed|full_scan|parametric_bootstrap|parametric', default='full_scan', type=str,
                        choices=['none', 'candidate_fixed', 'full_scan', 'parametric_bootstrap', 'parametric'],
                        help='default=%(default)s: Empirical calibration for the exploratory scan rate score. '
                             '"candidate_fixed" permutes foreground clades and retests observed candidates; '
                             '"full_scan" repeats discovery over uniform eligible size-binned clade assignments for one trait, including the observed foreground, '
                             'and reports diagnostic maxT-style empirical P values; '
                             '"parametric_bootstrap" simulates a fitted uniform codon null, refits ASR, and repeats discovery. '
                             'parametric holds Q/lengths fixed and repeats ASR/discovery (joint/bridge only). Asymptotic P and trait-by-match BH values are exploratory diagnostics.')
    parser.add_argument('--scan_bootstrap_workers', type=int, default=1, metavar='INTEGER',
                        help='Maximum concurrent IQ-TREE refits in parametric_bootstrap. Bounded by --threads. '
                             'Use 1 for the lowest peak memory.')
    parser.add_argument('--scan_n_permutations', metavar='INT', default=1000, type=int,
                        help='default=%(default)s: Number of null replicates. Clade spaces no larger than this are evaluated exactly. '
                             'Clade permutations use --threads; use --scan_bootstrap_workers for concurrent refits.')
    parser.add_argument('--scan_permutation_seed', metavar='INT', default=1, type=int,
                        help='default=%(default)s: Random seed for scan null replicates.')
    advanced_scan = parser.add_argument_group('advanced scan tuning')
    _add_advanced_argument(advanced_scan, '--scan_permutation_sample_original', show_advanced=show_advanced,
                        metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Calibration requires yes so the assignment space includes the observed foreground. '
                             'The former no setting is rejected when calibration is enabled.')
    _add_advanced_argument(advanced_scan, '--scan_permutation_retry_sample_original', show_advanced=show_advanced,
                        metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Calibration requires no; its assignment space cannot change after a failure.')
    parser.add_argument('--scan_site_plot', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Generate a tree + detected-site summary plot using the csubst sites plotter. '
                             'When multiple candidates share a site, the best-supported candidate represents that site.')
    parser.add_argument('--scan_site_plot_filter', metavar='all|analytical|empirical|full_scan|parametric_bootstrap',
                        default='all', type=str,
                        choices=['all', 'analytical', 'empirical', 'full_scan', 'parametric_bootstrap'],
                        help='default=%(default)s: Candidate display filter for --scan_site_plot; analytical/empirical filters are exploratory. '
                             '"analytical" uses the endpoint P when enabled, otherwise p_rate_enrichment_asymptotic; "empirical" uses the candidate-wise '
                             'permutation P value; "full_scan" uses the maxT-style empirical P value from '
                             '--scan_pvalue_calibration full_scan; "parametric_bootstrap" uses the fitted-null maximum-score P value.')
    parser.add_argument('--scan_site_plot_alpha', metavar='FLOAT', default=0.05, type=float,
                        help='default=%(default)s: Inclusive P-value cutoff used by --scan_site_plot_filter.')
    parser.add_argument('--tree_site_plot_format', metavar='pdf|png|svg', default='pdf', required=False, type=str,
                        choices=['pdf', 'png', 'svg'],
                        help='default=%(default)s: Output format for --scan_site_plot.')
    parser.add_argument('--tree_site_plot_max_sites', metavar='INT', default=30, required=False, type=int,
                        help='default=%(default)s: Maximum number of detected sites plotted in the scan tree + site summary.')
    _add_advanced_argument(advanced_scan, '--tree_site_tip_label_spacing', show_advanced=show_advanced,
                        metavar='FLOAT', default=1.35, required=False, type=float,
                        help='default=%(default)s: Vertical spacing multiplier for tip labels in the scan tree + site summary.')
    _add_advanced_argument(advanced_scan, '--tree_site_fig_max_height', show_advanced=show_advanced,
                        metavar='FLOAT', default=24.0, required=False, type=float,
                        help='default=%(default)s: Maximum figure height in inches for the scan tree + site summary.')


def _make_common_parser(show_advanced):
    psr_co = argparse.ArgumentParser(add_help=False)
    psr_co.add_argument('--alignment_file', metavar='PATH', default='', type=str,
                       help='default=%(default)s: PATH to in-frame codon alignment (FASTA format).')
    psr_co.add_argument('--full_cds_alignment_file', metavar='PATH', default='', type=str,
                       help='default=%(default)s: PATH to aligned full-length CDS FASTA. '
                            'Required when --nonsyn_recode is "3di20".')
    psr_co.add_argument('--rooted_tree_file', metavar='PATH', default='', type=str,
                       help='default=%(default)s: PATH to a rooted Newick tree (plain or .gz). '
                            'Tip labels should be consistent with --alignment_file.')
    psr_co.add_argument('--genetic_code', metavar='INTEGER', type=int, required=False, default=1,
                       help='default=%(default)s: NCBI codon table ID. 1 = "Standard". See here: '
                            'https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi')
    psr_co.add_argument('--threads', metavar='INTEGER', default=1, type=int, required=False,
                       help='default=%(default)s: The number of CPUs for parallel computations.')
    psr_co.add_argument('--blas_threads', metavar='INTEGER', default=1, type=int, required=False,
                       help='default=%(default)s: Native BLAS/OpenMP threads per process. Keep at 1 when '
                            'using --threads to avoid CPU oversubscription.')
    psr_co.add_argument('--random_seed', metavar='INT', default=1, type=int, required=False,
                        help='default=%(default)s: Reproducible seed for stochastic search, omegaC p-value, '
                             'and foreground-clade permutation operations. Set -1 for a non-deterministic seed.')
    advanced_performance = psr_co.add_argument_group('advanced numerical and output options')
    _add_advanced_argument(advanced_performance, '--expected_state_backend', show_advanced=show_advanced,
                        metavar='auto|expm|eigen', default='auto', type=str,
                        choices=['auto', 'expm', 'eigen'],
                        help='default=%(default)s: Backend for codon-model expected-state projection. '
                             '"auto" uses a vectorized eigendecomposition for numerically stable rate matrices '
                             'and falls back to scipy.linalg.expm otherwise.')
    _add_advanced_argument(advanced_performance, '--float_digit', show_advanced=show_advanced,
                        metavar='INT', default=4, type=int, required=False,
                        help='default=%(default)s: Number of output float digits.')
    _add_advanced_argument(advanced_performance, '--write_instantaneous_rate_matrix', show_advanced=show_advanced,
                        metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Write csubst instantaneous codon rate matrix TSV.')
    return psr_co


def _make_iqtree_parser(show_advanced, default_model='ECMK07+F+R4'):
    psr_iq = argparse.ArgumentParser(add_help=False)
    psr_iq.add_argument('--iqtree_exe', metavar='PATH', default='iqtree', type=str, required=False,
                        help='default=%(default)s: PATH to the IQ-TREE executable')
    psr_iq.add_argument('--iqtree_outdir', metavar='PATH', default='csubst_iqtree', type=str, required=False,
                        help='default=%(default)s: Shared directory used when --iqtree_* paths are "infer".')
    psr_iq.add_argument('--iqtree_model', metavar='STR', default=default_model, type=str, required=False,
                        help='default=%(default)s: Codon substitution model for ancestral state reconstruction. '
                             'An explicitly supplied complete fit keeps its reported model unless --iqtree_redo yes. '
                             'Base models of "MG", "GY", "ECMK07", and "ECMrest" are supported. '
                             '"ECMK07_GY0K+F" estimates one nonsynonymous multiplier on ECMK07. '
                             'Among-site rate heterogeneity and codon frequencies can be specified. '
                             'See here for details: https://iqtree.github.io/doc/Substitution-Models')
    psr_iq.add_argument('--iqtree_redo', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Whether to rerun IQ-TREE even if all intermediate files exist.')
    advanced_iqtree = psr_iq.add_argument_group('advanced IQ-TREE intermediate files')
    _add_advanced_argument(advanced_iqtree, '--iqtree_treefile', show_advanced=show_advanced,
                       metavar='PATH', default='infer', type=str, required=False,
                       help='default=%(default)s: PATH to IQ-TREE .treefile output. '
                            'For .gz, supply all five intermediate files and use --iqtree_redo no. '
                            '"infer" resolves inside --iqtree_outdir from --alignment_file')
    _add_advanced_argument(advanced_iqtree, '--iqtree_state', show_advanced=show_advanced,
                       metavar='PATH', default='infer', type=str, required=False,
                       help='default=%(default)s: PATH to the IQ-TREE\'s .state output. '
                            '"infer" resolves inside --iqtree_outdir from --alignment_file')
    _add_advanced_argument(advanced_iqtree, '--iqtree_rate', show_advanced=show_advanced,
                       metavar='PATH', default='infer', type=str, required=False,
                       help='default=%(default)s: PATH to the IQ-TREE\'s .rate output. '
                            '"infer" resolves inside --iqtree_outdir from --alignment_file')
    _add_advanced_argument(advanced_iqtree, '--iqtree_iqtree', show_advanced=show_advanced,
                       metavar='PATH', default='infer', type=str, required=False,
                       help='default=%(default)s: PATH to the IQ-TREE\'s .iqtree output. '
                            '"infer" resolves inside --iqtree_outdir from --alignment_file')
    _add_advanced_argument(advanced_iqtree, '--iqtree_log', show_advanced=show_advanced,
                        metavar='PATH', default='infer', type=str, required=False,
                        help='default=%(default)s: PATH to the IQ-TREE\'s .log output. '
                             '"infer" resolves inside --iqtree_outdir from --alignment_file')
    return psr_iq


def _make_ancestral_parser():
    psr_as = argparse.ArgumentParser(add_help=False)
    psr_as.add_argument('--substitution_posterior', choices=['marginal', 'joint'], default='joint',
                        help='default=%(default)s: marginal multiplies node marginals; joint computes '
                             'CTMC endpoint posteriors and matched conditional model predictions. '
                             'Joint supports ECM/GY/MG codons and direct uniform-GTR 3Di (3Di scan is not yet supported).')
    psr_as.add_argument('--endpoint_block_size', metavar='INTEGER', type=int, default=64,
                        help='default=%(default)s: Sites per joint-endpoint inference block; '
                             'smaller values reduce temporary RAM without changing the estimator.')
    psr_as.add_argument('--ml_anc', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Maximum-likelihood-like analysis by binarizing ancestral states.')
    psr_as.add_argument('--min_sub_pp', metavar='FLOAT', default=0, type=float,
                         help='default=%(default)s: The minimum posterior probability of single substitutions to count. '
                              'Set 0 for a counting without binarization. Omitted if --ml_anc is set to "yes". '
                              'For empirical omega_C p-values (--calc_omegaC_pvalue yes), values around 0.05 are recommended.')
    psr_as.add_argument('--drop_invariant_tip_sites', metavar='no|tip_invariant|zero_sub_mass', default='no', type=str,
                        help='default=%(default)s: Site-drop criterion before substitution-tensor generation. '
                             '"no" disables site dropping. '
                             '"tip_invariant" drops sites invariant across non-missing tips (direct 3Di uses structural states) '
                             '(including sites with only one unambiguous tip codon). '
                             '"zero_sub_mass" drops sites with observed N and S mass at or below float_tol '
                             'on every analyzed branch. Neither criterion guarantees zero expected mass; '
                             'both change the analysis site set and can change omegaC. '
                             'In `inspect`, csubst_site_index_map.tsv is written to map retained internal '
                             'site indices to original alignment positions.')
    psr_as.add_argument('--site_filter_report', metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Report fixed-model retained/excluded OCN/OCS/ECN/ECS '
                             'for both site filters. Requires search/analyze, --drop_invariant_tip_sites no, '
                             '--expectation_method codon_model and --cb yes. Does not calibrate P-values.')
    return psr_as


def _make_recoding_parser(show_advanced):
    psr_rc = argparse.ArgumentParser(add_help=False)
    psr_rc.add_argument('--nonsyn_recode', metavar='no|3di20|dayhoff6|sr6|kgb6|sr4|dayhoff9|dayhoff12|dayhoff15|dayhoff18|srchisq6|kgbauto6',
                        default='no', type=str,
                        help='default=%(default)s: Recoding scheme for nonsynonymous-state calculations. '
                             'Use "no" for standard 20 amino-acid states. '
                             '"3di20" enables structural-alphabet (3Di) recoding using --sa_backend. '
                             '"srchisq6" and "kgbauto6" infer 6-state groupings from alignment composition.')
    psr_rc.add_argument('--nonsyn_recode_training_alignment', default='', metavar='PATH',
                        help='Optional separate codon alignment for learning srchisq6/kgbauto6 groups. '
                             'The groups are applied to alignment_file. Separate input alone does not '
                             'establish statistical independence or calibrate selection across schemes.')
    psr_rc.add_argument('--sa_asr_mode', metavar='translate|direct', default='direct', type=str,
                        help='default=%(default)s: Structural-alphabet ancestral-state mode for --nonsyn_recode 3di20. '
                             '"translate" converts ML amino-acid states to 3Di using --sa_backend, then one-hot encodes '
                             'each branch-site by argmax state. '
                             '"direct" runs direct 3Di ancestral-state reconstruction with IQ-TREE.')
    psr_rc.add_argument('--sa_backend', choices=SA_BACKENDS,
                        default=DEFAULT_SA_BACKEND, type=str,
                        help='default=%(default)s: AA-to-3Di predictor. "prostt5" uses sequential generation; '
                             '"prostt5-cnn" and "esm3di-35m" use encoder-only classification. '
                             'ESM3Di-35M is trained on viral proteins. Sequences are not truncated; '
                             'long sequences require more compute and memory.')
    advanced_resources = psr_rc.add_argument_group('advanced model resources and caches')
    _add_advanced_argument(advanced_resources, '--sa_batch_size', show_advanced=show_advanced,
                        metavar='INT', default=0, type=int,
                        help='default=%(default)s: Maximum sequences per 3Di inference batch; 0 selects automatically. '
                             'Encoder backends group similar lengths with a padded-residue budget; '
                             'ProstT5 generation groups identical lengths. Independent of --blas_threads.')
    _add_advanced_argument(advanced_resources, '--prostt5_model', show_advanced=show_advanced,
                        metavar='STR', default='Rostlab/ProstT5', type=str,
                        help='default=%(default)s: ProstT5 model identifier used for --nonsyn_recode 3di20.')
    _add_advanced_argument(advanced_resources, '--prostt5_revision', show_advanced=show_advanced,
                        metavar='REV', default='d7d097d5bf9a993ab8f68488b4681d6ca70db9e5', type=str,
                        help='default=pinned upstream revision: Immutable ProstT5 model revision.')
    _add_advanced_argument(advanced_resources, '--prostt5_local_dir', show_advanced=show_advanced,
                        metavar='PATH', default='', type=str,
                        help='default=%(default)s: Optional local directory containing ProstT5 files. '
                             'If provided, it is used instead of --prostt5_model.')
    _add_advanced_argument(advanced_resources, '--sa_no_download', '--prostt5_no_download',
                        dest='prostt5_no_download', show_advanced=show_advanced,
                        metavar='yes|no', default='no', type=strtobool,
                        help='default=%(default)s: Disable downloads for the selected 3Di predictor and require local files.')
    _add_advanced_argument(advanced_resources, '--resource_cache_dir', show_advanced=show_advanced,
                        metavar='PATH', default='', type=str,
                        help='default=$CSUBST_CACHE_DIR or ~/.cache/csubst: VESM/3Di/structure files and shared locks. '
                             'ProstT5 weights use the Hugging Face cache or --prostt5_local_dir.')
    _add_advanced_argument(advanced_resources, '--resource_lock_poll', show_advanced=show_advanced,
                        metavar='SECONDS', default=5.0, type=float,
                        help='default=%(default)s: Polling interval while waiting for a shared-resource lock.')
    _add_advanced_argument(advanced_resources, '--resource_lock_timeout', show_advanced=show_advanced,
                        metavar='SECONDS', default=3600.0, type=float,
                        help='default=%(default)s: Maximum wait for a shared-resource lock.')
    _add_advanced_argument(advanced_resources, '--sa_device', '--prostt5_device',
                        dest='prostt5_device', show_advanced=show_advanced,
                        metavar='auto|cpu|cuda|mps', default='auto', type=str,
                        help='default=%(default)s: Device for the selected 3Di predictor. '
                             'With "auto", CUDA is preferred, then MPS, then CPU. '
                             'When MPS is used, CSUBST enables PYTORCH_ENABLE_MPS_FALLBACK=1 automatically.')
    _add_advanced_argument(advanced_resources, '--sa_cache', '--prostt5_cache',
                        dest='prostt5_cache', show_advanced=show_advanced,
                        metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Reuse the 3Di sequence cache, keyed by predictor and model weights.')
    _add_advanced_argument(advanced_resources, '--sa_cache_file', '--prostt5_cache_file',
                        dest='prostt5_cache_file', show_advanced=show_advanced,
                        metavar='PATH', default=_default_prostt5_cache_file(), type=str,
                        help='default=%(default)s: 3Di sequence cache file path (legacy filename retained).')
    _add_advanced_argument(advanced_resources, '--sa_state_cache', show_advanced=show_advanced,
                        metavar='auto|yes|no', default='auto', type=str,
                        help='default=%(default)s: Shared 3Di-state cache mode for --nonsyn_recode 3di20. '
                             '"auto" uses --sa_state_cache_file when a compatible cache exists, otherwise computes and writes it. '
                             '"yes" requires a compatible cache file. "no" disables cache read/write.')
    _add_advanced_argument(advanced_resources, '--sa_state_cache_file', show_advanced=show_advanced,
                        metavar='PATH', default=_default_sa_state_cache_file(), type=str,
                        help='default=%(default)s: Shared 3Di-state cache file path used by search and inspect.')
    _add_advanced_argument(advanced_resources, '--sa_iqtree_model', show_advanced=show_advanced,
                        metavar='STR', default='GTR', type=str,
                        help='default=%(default)s: IQ-TREE model for --sa_asr_mode direct with --nonsyn_recode 3di20 '
                             '(used with --seqtype MORPH). Model-based 3Di expectations currently support uniform GTR (+FQ) only.')
    return psr_rc


def _make_treeplot_parser():
    psr_treeplot = argparse.ArgumentParser(add_help=False)
    psr_treeplot.add_argument('--species_regex', metavar='REGEX', default='^([^_]+_[^_]+)_', required=False, type=str,
                              help='default=%(default)s: Regular expression for extracting species IDs from leaf labels '
                                   'for species-overlap node annotation in tree plots. '
                                   'If the regex contains capture groups, the first non-empty captured group is used; '
                                   'otherwise, the full regex match is used. '
                                   'For GENUS_SPECIES_GENEID labels, the default works as-is.')
    psr_treeplot.add_argument('--species_overlap_node_plot', metavar='yes|no|auto', default='auto', required=False, type=str,
                              help='default=%(default)s: Show speciation/duplication node markers in tree plots. '
                                   '"yes" always tries to plot, "no" disables them, and "auto" enables them only when '
                                   'all tip labels are parseable by --species_regex '
                                   '(GENUS_SPECIES_GENEID labels satisfy the default regex).')
    return psr_treeplot


def _add_foreground_trait_options(parser, *, search=False):
    options = parser.add_argument_group('foreground trait evolution')
    calibration = ('Requires --fg_clade_permutation > 0 and exhaustive search.' if search
                   else 'Requires --scan_pvalue_calibration full_scan and stem or clade units.')
    options.add_argument('--fg_trait_tree', metavar='PATH', default=None,
                         help='Opt in to a binary-trait CTMC null. Supply a rooted ultrametric Newick tree (plain or .gz) '
                              'with time-scale branch lengths and the same topology and tips as the analysis tree. ' + calibration)
    options.add_argument('--fg_trait_rate_model', choices=['er', 'ard'], default='er',
                         help='default=%(default)s: Fit equal (er) or separate (ard) gain and loss rates.')
    options.add_argument('--fg_trait_match_tip_count', metavar='yes|no', default='no', type=strtobool,
                         help='default=%(default)s: Condition on the observed positive tip count as well as '
                              'the number of analyzable foreground origins.')


def _make_foreground_parser(show_advanced):
    psr_fg = argparse.ArgumentParser(add_help=False)
    psr_fg.add_argument('--foreground', metavar='PATH', default=None, type=str, required=False,
                    help='default=%(default)s: A text file to specify the foreground lineages. '
                         'The file should contain two columns separated by a tab: '
                         '1st column for lineage IDs and 2nd for regex-compatible leaf names. '
                         'See https://github.com/kfuku52/csubst/wiki/Foreground-specification')
    psr_fg.add_argument('--fg_format', metavar='1|2', default=1, type=int, choices=[1,2],
                    help='default=%(default)s: Table format of --foreground.')
    psr_fg.add_argument('--fg_exclude_wg', metavar='yes|no', default='yes', type=strtobool,
                    help='default=%(default)s: Set "yes" to exclude branch combinations '
                         'within individual foreground lineages.')
    psr_fg.add_argument('--fg_stem_only', metavar='yes|no', default='yes', type=strtobool,
                    help='default=%(default)s: Set "yes" to exclude non-stem branches of foreground lineages.')
    psr_fg.add_argument('--mg_parent', metavar='yes|no', default='no', type=strtobool,
                    help='default=%(default)s: Mark the parent branches of the foreground stem branches as "marginal". '
                         'They may serve as "negative controls" relative to the foreground lineages.')
    psr_fg.add_argument('--mg_sister', metavar='yes|no', default='no', type=strtobool,
                    help='default=%(default)s: Mark the sister branches of the foreground stem branches as "marginal". '
                         'They may serve as "negative controls" relative to the foreground lineages.')
    psr_fg.add_argument('--mg_sister_stem_only', metavar='yes|no', default='yes', type=strtobool,
                    help='default=%(default)s: Set "yes" to exclude non-stem branches of sister lineages.')
    psr_fg.add_argument('--fg_clade_permutation', metavar='INT', default=0, type=int,
                    help='default=%(default)s: Experimental. Randomly select the same/similar number and size of clades as foreground '
                         'and run analysis N times to obtain a permutation-based P value of convergence. '
                         'Size-matched permutation candidate statistics are parallelized over --threads. '
                         'At least 1000 is recommended.')
    advanced_foreground = psr_fg.add_argument_group('advanced foreground tuning')
    _add_advanced_argument(advanced_foreground, '--min_clade_bin_count', show_advanced=show_advanced,
                    metavar='INT', default=10, type=int,
                    help='default=%(default)s: Experimental. Minimum number of branches per bin for foreground clade permutation. ')
    return psr_fg


def _make_scan_foreground_parser(show_advanced):
    psr_fg_scan = argparse.ArgumentParser(add_help=False)
    psr_fg_scan.add_argument('--foreground', metavar='PATH', default=None, type=str, required=False,
                    help='default=%(default)s: A text file to specify the foreground lineages. '
                         'The file should contain two columns separated by a tab: '
                         '1st column for lineage IDs and 2nd for regex-compatible leaf names. '
                         'See https://github.com/kfuku52/csubst/wiki/Foreground-specification')
    psr_fg_scan.add_argument('--fg_format', metavar='1|2', default=1, type=int, choices=[1,2],
                    help='default=%(default)s: Table format of --foreground.')
    psr_fg_scan.add_argument('--fg_stem_only', metavar='yes|no', default='yes', type=strtobool,
                    help='default=%(default)s: In --scan_unit_mode lineage, set "yes" to scan only foreground '
                         'stem branches or "no" to include foreground clade-internal branches. '
                         'The stem and clade unit modes define their branch coverage directly.')
    psr_fg_scan.add_argument('--scan_sister_stem_only', dest='scan_sister_stem_only',
                    metavar='yes|no', default='no', type=strtobool,
                    help='default=%(default)s: With --scan_other_scope sister, include sister clade-internal branches. '
                         'Set "yes" to use only sister stem branches.')
    advanced_foreground_scan = psr_fg_scan.add_argument_group('advanced foreground tuning')
    _add_advanced_argument(advanced_foreground_scan, '--min_clade_bin_count', show_advanced=show_advanced,
                    metavar='INT', default=10, type=int,
                    help='default=%(default)s: Target minimum eligible clades per size bin for scan calibration. '
                         'Boundaries are fixed independently of foreground labels; 1 keeps distinct clade sizes separate.')
    return psr_fg_scan


def _register_dataset_parser(subparsers):
    # dataset
    help_txt = 'generates out-of-the-box test datasets. See `csubst dataset -h`'
    dataset = subparsers.add_parser('dataset', help=help_txt, parents=[])
    dataset.add_argument('--name', metavar='STR', default='PGK', type=str, choices=['PGK','PEPC'],
                         help='default=%(default)s: Name of dataset to generate.')
    dataset.add_argument('--iqtree_outdir', metavar='PATH', default='csubst_iqtree', type=str,
                         help='default=%(default)s: Directory for bundled IQ-TREE intermediate files.')
    dataset.add_argument('--force', metavar='yes|no', default='no', type=strtobool,
                         help='default=%(default)s: Allow overwriting existing dataset output files.')
    dataset.set_defaults(handler=command_dataset)


def _register_download_parser(show_advanced, subparsers):
    # download
    help_txt = 'prepares shared model resources. See `csubst download -h`'
    download = subparsers.add_parser('download', help=help_txt, parents=[])
    download.add_argument('--resource', metavar='NAME', default=DEFAULT_SA_BACKEND, type=str,
                          choices=['vesm-35m', 'prostt5', 'prostt5-cnn', 'esm3di-35m', 'all'],
                          help='default=%(default)s: Prepare vesm-35m, prostt5, prostt5-cnn, esm3di-35m, or all. '
                               'VESM, ESM3Di and CNN files are SHA-256 verified; '
                               'the ProstT5 encoder/decoder is checked by loading local files.')
    advanced_download = download.add_argument_group('advanced model resources and caches')
    _add_advanced_argument(advanced_download, '--resource_cache_dir', show_advanced=show_advanced,
                          metavar='PATH', default='', type=str,
                          help='default=$CSUBST_CACHE_DIR or ~/.cache/csubst: VESM/3Di files and shared resource locks. '
                               'ProstT5 weights use the Hugging Face cache or --prostt5_local_dir.')
    _add_advanced_argument(advanced_download, '--resource_lock_poll', show_advanced=show_advanced,
                          metavar='SECONDS', default=5.0, type=float,
                          help='default=%(default)s: Polling interval while waiting for another downloader.')
    _add_advanced_argument(advanced_download, '--resource_lock_timeout', show_advanced=show_advanced,
                          metavar='SECONDS', default=3600.0, type=float,
                          help='default=%(default)s: Maximum wait for a shared-resource lock.')
    download.add_argument('--no_download', metavar='yes|no', default='no', type=strtobool,
                          help='default=%(default)s: Check local availability without network access.')
    _add_advanced_argument(advanced_download, '--verify', show_advanced=show_advanced,
                          metavar='yes|no', default=None, type=strtobool,
                          help='Deprecated compatibility option: VESM, ESM3Di and CNN files are always SHA-256 verified. '
                               '"yes" is unsupported for prostt5/prostt5-cnn (including --resource all). '
                               'Use --no_download yes to check local availability.')
    _add_advanced_argument(advanced_download, '--prostt5_model', show_advanced=show_advanced,
                          metavar='STR', default='Rostlab/ProstT5', type=str,
                          help='default=%(default)s: ProstT5 Hugging Face model identifier.')
    _add_advanced_argument(advanced_download, '--prostt5_revision', show_advanced=show_advanced,
                          metavar='REV', default='d7d097d5bf9a993ab8f68488b4681d6ca70db9e5', type=str,
                          help='default=pinned upstream revision: Immutable ProstT5 model revision.')
    _add_advanced_argument(advanced_download, '--prostt5_local_dir', show_advanced=show_advanced,
                          metavar='PATH', default='', type=str,
                          help='default=%(default)s: Optional local ProstT5 directory.')
    download.set_defaults(handler=command_download)


def _register_simulate_parser(psr_co, psr_fg, psr_iq, psr_out_simulate, subparsers):
    # simulate
    from csubst.simulate_scenarios import PRESETS

    help_txt = 'generates a simulated sequence alignment under a convergent evolutionary scenario. See `csubst simulate -h`'
    # The retired --export_expected_omega is a prefix of the omegaC option.
    simulate = subparsers.add_parser('simulate', help=help_txt, allow_abbrev=False,
                                     parents=[psr_co, psr_iq, psr_fg, psr_out_simulate])
    simulate.add_argument('--simulate_scenario', default='custom', choices=tuple(PRESETS),
                          help='Preset for a simulation evaluation. Explicit options override preset defaults.')
    simulate.add_argument('--background_omega', '--background_nonsyn_syn_rate_ratio',
                          metavar='FLOAT|auto|model', default=None,
                          help='Target ratio of summed nonsynonymous to synonymous off-diagonal Q entries. '
                               'With custom settings, auto uses the IQ-TREE omega estimate as the numeric '
                               'target (fallback 0.2). Use model to keep the fitted background Q.')
    simulate.add_argument('--foreground_omega', '--foreground_nonsyn_syn_rate_ratio',
                          metavar='FLOAT|background', default=None,
                          help='Target ratio of summed nonsynonymous to synonymous Q entries on foreground '
                               'branches at selected sites. Default with custom settings: 0.2. '
                               'Use background to match the background Q ratio.')
    simulate.add_argument('--num_simulated_site', metavar='INT', default=None, type=int,
                          help='Default with custom scenario: -1. Number of codon sites to simulate. '
                               '-1 to set the size of input alignment.')
    simulate.add_argument('--percent_foreground_sites', '--percent_convergent_site',
                          dest='percent_convergent_site', metavar='FLOAT', default=None, type=float,
                          help='Percentage of codon sites assigned the foreground process on the focal '
                               'branches. Default with custom settings: 100 when foregrounds are supplied.')
    simulate.add_argument('--optimized_branch_length', metavar='yes|no', default='no', type=strtobool,
                          help='default=%(default)s: Whether to use the branch lengths optimized by IQ-TREE. '
                               'If "no", the branch lengths in the input tree are used.')
    simulate.add_argument('--tree_branch_length_scale', '--tree_scaling_factor',
                          dest='tree_scaling_factor', metavar='FLOAT', default=None, type=float,
                          help='Default with custom scenario: 1. Branch lengths are multiplied by this value.')
    simulate.add_argument('--foreground_branch_length_scale', '--foreground_scaling_factor',
                          dest='foreground_scaling_factor', metavar='FLOAT', default=None, type=float,
                          help='Default with custom scenario: 1. In the codon sites specified by --percent_foreground_sites, '
                               'branch lengths in foreground lineages are multiplied by this value.')
    simulate.add_argument('--target_amino_acids', '--convergent_amino_acids',
                          dest='convergent_amino_acids', metavar='STR', default=None, type=str,
                          help='Default with custom scenario: random1. Non-delimited list of favored amino acids. '
                               'e.g, AQTS, ACQ, WDETS... '
                               '"randomN" specifies randomly selected N amino acids. '
                               '"random0" disables directional amino-acid preference.')
    simulate.add_argument('--target_bias_strength', '--percent_biased_sub',
                          dest='percent_biased_sub', metavar='FLOAT', default=90, type=float,
                          help='default=%(default)s: Strength of directional enrichment on a 0 to <100 scale. '
                               'Larger values favor higher nonsynonymous rates into the target amino acids. '
                               'Zero still applies the historical enrichment; '
                               'use --target_amino_acids random0 to disable directional bias.')
    simulate.add_argument('--simulate_seed', metavar='INT', default=-1, type=int,
                          help='default=%(default)s: Random seed for simulation. '
                               'Set -1 to use non-deterministic seed.')
    simulate.add_argument('--simulate_asrv', metavar='no|file|mixture', default=None, type=str,
                          choices=['no', 'file', 'mixture'],
                          help='Default with custom scenario: no. Among-site rate variation mode for simulation. '
                               '"no" uses a single-rate process across sites. '
                               '"file" uses IQ-TREE .rate (Rate if present, otherwise C_Rate). '
                               '"mixture" repeats rates 0, 0.2, 0.8, and 3.')
    simulate.add_argument('--simulate_epistasis_distance_scale', type=float, metavar='FLOAT',
                          help='Distance scale d0 for epistasis_inverse. The preference retention is 1/(1+d/d0).')
    simulate.add_argument('--simulate_epistasis_preference_multiplier', type=float, metavar='FLOAT',
                          help='Multiplier on rates into the preferred amino acid in epistasis scenarios.')
    simulate.add_argument('--simulate_max_focal_tips', '--simulate_focal_tips',
                          dest='simulate_focal_tips', type=int, metavar='INT',
                          help='Maximum number of evenly spaced focal tips selected in epistasis scenarios '
                               'when no foreground file is supplied.')
    simulate.add_argument('--simulate_focal_branch_length', metavar='FLOAT|input',
                          help='Focal terminal length in epistasis scenarios. Use input to keep the scaled tree lengths.')
    simulate.add_argument('--simulate_eq_freq', metavar='auto|iqtree|alignment', default='auto', type=str,
                          choices=['auto', 'iqtree', 'alignment'],
                          help='default=%(default)s: Source of codon equilibrium frequencies for simulation Q. '
                               '"auto" prefers IQ-TREE frequencies and falls back to alignment frequencies; '
                               '"iqtree" requires parsed IQ-TREE frequencies; '
                               '"alignment" re-estimates from alignment (unsupported for MG models).')
    simulate.add_argument('--export_true_asr', metavar='yes|no', default='yes', type=strtobool,
                          help='default=%(default)s: Export true ancestral-state bundle from simulation '
                               '(.state/.treefile/.rate/.iqtree/.log/.anc.fa) for search-time evaluation.')
    simulate.add_argument('--export_expected_omegaC', dest='export_expected_omega', metavar='yes|no', default=None, type=strtobool,
                          help='Default: yes with a named preset, no with custom. Export Q-based expected omegaCany2spe for independent '
                               'branch pairs, with realized counts when true ASR is exported.')
    simulate.add_argument('--true_asr_prefix', metavar='PATH_PREFIX', default='', type=str,
                          help='default=infer from --outdir/--output_prefix: Output path prefix for true-ASR bundle files.')
    simulate.set_defaults(handler=command_simulate)


def _register_scan_parser(psr_as, psr_co, psr_fg_scan, psr_iq, psr_out_scan, psr_rc, psr_treeplot, show_advanced, subparsers):
    # scan
    help_txt = 'scans foreground recurrent nonsynonymous-state substitutions without omega_C branch-combination search. See `csubst scan -h`'
    scan = subparsers.add_parser('scan', help=help_txt, parents=[psr_co,psr_iq,psr_fg_scan,psr_as,psr_rc,psr_treeplot,psr_out_scan])
    _add_foreground_trait_options(scan)
    scan.set_defaults(handler=command_scan)
    _add_scan_subcommand_args(scan, show_advanced=show_advanced)


def _register_benchmark_parser(psr_as, psr_co, psr_fg, psr_iq, psr_out_benchmark, psr_output_manifest, psr_rc, show_advanced, subparsers):
    # benchmark
    help_txt = 'benchmarks `csubst search` across parameter grids on the same input data and summarizes runtime/output metrics. See `csubst benchmark -h`'
    benchmark = subparsers.add_parser('benchmark', help=help_txt, parents=[psr_co,psr_iq,psr_fg,psr_as,psr_rc,psr_output_manifest,psr_out_benchmark])
    _add_search_subcommand_args(benchmark, show_advanced=show_advanced)
    benchmark.add_argument('--benchmark_expectation_methods', metavar='LIST', default='', type=str,
                           help='default=current --expectation_method: Comma-delimited expectation methods to compare.')
    benchmark.add_argument('--benchmark_asrv_modes', metavar='LIST', default='', type=str,
                           help='default=current --asrv: Comma-delimited ASRV modes to compare.')
    benchmark.add_argument('--benchmark_nonsyn_recode_modes', metavar='LIST', default='', type=str,
                           help='default=current --nonsyn_recode: Comma-delimited nonsynonymous recoding modes to compare.')
    benchmark.add_argument('--benchmark_sa_asr_modes', metavar='LIST', default='', type=str,
                           help='default=current --sa_asr_mode: Comma-delimited 3Di ASR modes to compare when --nonsyn_recode is 3di20.')
    benchmark.add_argument('--benchmark_pseudocount_modes', metavar='LIST', default='', type=str,
                           help='default=current --pseudocount_mode: Comma-delimited pseudocount modes to compare.')
    benchmark.add_argument('--benchmark_keep_going', metavar='yes|no', default='yes', type=strtobool,
                           help='default=%(default)s: Continue remaining benchmark runs after a failed configuration. '
                                'Any failed run still causes a nonzero exit status after writing the summary.')
    benchmark.add_argument('--benchmark_score_column', metavar='COLUMN', default='omegaCany2spe', type=str,
                           help='default=%(default)s: Score column to summarize from csubst_cb_2.tsv.')
    benchmark.add_argument('--benchmark_ocn_column', metavar='COLUMN', default='OCNany2spe', type=str,
                           help='default=%(default)s: Count column paired with --benchmark_score_column.')
    benchmark.add_argument('--benchmark_min_score', metavar='FLOAT', default=5.0, type=float,
                           help='default=%(default)s: Threshold for counting high-score hits in benchmark summaries.')
    benchmark.add_argument('--benchmark_min_ocn', metavar='FLOAT', default=2.0, type=float,
                           help='default=%(default)s: Threshold for counting high-score hits in benchmark summaries.')
    benchmark.set_defaults(handler=command_benchmark)


def _register_benchmark_plot_parser(psr_out_benchmark_plot, psr_output_manifest, subparsers):
    # benchmark-plot
    help_txt = 'collects existing benchmark outputs, compares parameter-wise performance, and writes an overview plot. See `csubst benchmark-plot -h`'
    benchmark_plot = subparsers.add_parser('benchmark-plot', help=help_txt, parents=[psr_output_manifest,psr_out_benchmark_plot])
    benchmark_plot.add_argument('--benchmark_dir', metavar='PATH', default='.', type=str,
                                help='default=%(default)s: Root directory to scan for benchmark outputs.')
    benchmark_plot.add_argument('--benchmark_plot_recursive', metavar='yes|no', default='yes', type=strtobool,
                                help='default=%(default)s: Recursively scan --benchmark_dir for benchmark outputs.')
    benchmark_plot.add_argument('--benchmark_plot_metrics', metavar='LIST', default='elapsed_sec,hit_rows,score_max', type=str,
                                help='default=%(default)s: Comma-delimited numeric columns to compare in the overview plot.')
    benchmark_plot.add_argument('--benchmark_plot_format', metavar='pdf|png|svg', default='pdf', type=str,
                                choices=['pdf', 'png', 'svg'],
                                help='default=%(default)s: Output format for the overview figure.')
    benchmark_plot.set_defaults(handler=command_benchmark_plot)


def _register_doctor_parser(psr_co, psr_fg, psr_iq, psr_out_doctor, psr_output_manifest, psr_rc, subparsers):
    # doctor
    help_txt = 'checks input files, inferred IQ-TREE paths, and optional foreground/3Di settings before running heavier workflows. See `csubst doctor -h`'
    doctor = subparsers.add_parser('doctor', help=help_txt, parents=[psr_co,psr_iq,psr_fg,psr_rc,psr_output_manifest,psr_out_doctor])
    doctor.add_argument('--check_iqtree_exe', metavar='yes|no', default='yes', type=strtobool,
                        help='default=%(default)s: Check that --iqtree_exe is callable with --version.')
    doctor.add_argument('--doctor_fail_level', metavar='error|warning|never', default='error', type=str,
                        choices=['error', 'warning', 'never'],
                        help='default=%(default)s: Exit non-zero when checks at or above this level are found.')
    doctor.set_defaults(handler=command_doctor)


def _register_sites_parser(psr_as, psr_co, psr_iq, psr_out_sites, psr_output_manifest, psr_rc, psr_treeplot, show_advanced, subparsers):
    # sites
    help_txt = 'calculates site-wise combinatorial substitutions on focal branch combinations and maps them onto protein structure. '
    help_txt += 'See `csubst sites -h` (legacy alias: `csubst site -h`).'
    site = subparsers.add_parser(
        'sites',
        aliases=['site'],
        help=help_txt,
        parents=[psr_co,psr_iq,psr_as,psr_rc,psr_treeplot,psr_output_manifest,psr_out_sites],
    )
    site.add_argument('--branch_id', metavar='fg|INT,INT,INT,...', default='', required=False, type=str,
                      help='default=%(default)s: Comma-delimited list of branch_ids to characterize. '
                      'Run `csubst search` first and select branches of interest. '
                      'If "fg", all foreground branch pairs will be analyzed (--mode intersection only). '
                      '--mode lineage expects ANC,DES, and --mode set ignores --branch_id.')
    site.add_argument('--mode', metavar='MODE', default='intersection', required=False, type=str,
                      help='default=%(default)s: Visualization mode. '
                      '"intersection", visualize combinatorial substitutions in branches specified by --branch_id. '
                      '"lineage", process branches between ancestor/descendant specified by --branch_id ANC,DES. '
                      '"set,SUBTYPE,EXPR", evaluate set operations among branch-wise substitutions (|, -, &, ^). '
                      'SUBTYPE: any or spe. '
                      'Use "A" for all other non-root branches. '
                      'e.g. "set,any,((117|48)-A)".')
    site.add_argument('--tree_site_plot', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Generate a matplotlib-based tree + site summary plot.')
    site.add_argument('--site_state_plot', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Generate substitution-pattern summary outputs '
                           '(<output_prefix>.state.pdf and corresponding N/S TSV files).')
    site.add_argument('--site_summary_plot', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Generate the site-wise substitution summary bar chart.')
    site.add_argument('--tree_site_plot_format', metavar='pdf|png|svg', default='pdf', required=False, type=str,
                      choices=['pdf', 'png', 'svg'],
                      help='default=%(default)s: Output format for --tree_site_plot.')
    site.add_argument('--min_single_prob', metavar='FLOAT', default=0.8, required=False, type=float,
                      help='default=%(default)s: Minimum probability threshold for single-branch substitutions. '
                           'Shared by site plotting and PyMOL outputs.')
    site.add_argument('--min_combinat_prob', metavar='FLOAT', default=0.5, required=False, type=float,
                      help='default=%(default)s: Minimum probability threshold for combinatorial substitutions. '
                           'Shared by site plotting and PyMOL outputs.')
    site.add_argument('--vep_model', metavar='none|vesm-35m', default='none', required=False, type=str,
                      choices=['none', 'vesm-35m'],
                      help='default=%(default)s: Variant-effect model for amino-acid substitutions in selected branches. '
                           'VESM currently supports --mode intersection and lineage with --nonsyn_recode no.')
    site.add_argument('--vep_min_event_pp', metavar='FLOAT', default=0.8, required=False, type=float,
                      help='default=%(default)s: Inclusive posterior-probability threshold for atomic parent-AA to '
                           'child-AA substitutions scored by --vep_model. Independent of --min_sub_pp.')
    site.add_argument('--vep_plot', metavar='yes|no', default='yes', required=False, type=strtobool,
                      help='default=%(default)s: Write a VESM tree + branch-by-site plot. Marker size represents '
                           'substitution PP and color represents VESM LLR (lower = more deleterious).')
    site.add_argument('--vep_site_aggregate', metavar='most_deleterious|pp_weighted_mean|mean',
                      default='most_deleterious', required=False, type=str,
                      choices=['most_deleterious', 'pp_weighted_mean', 'mean'],
                      help='default=%(default)s: Aggregate branch/event VESM values to one structure color per site.')
    site.add_argument('--tree_site_plot_max_sites', metavar='INT', default=30, required=False, type=int,
                      help='default=%(default)s: Maximum number of plotted sites in the tree + site summary '
                           '(convergent and divergent columns are balanced when both are available).')
    advanced_sites = site.add_argument_group('advanced rendering and external-tool tuning')
    _add_advanced_argument(advanced_sites, '--tree_site_tip_label_spacing', show_advanced=show_advanced,
                      metavar='FLOAT', default=1.35, required=False, type=float,
                      help='default=%(default)s: Vertical spacing multiplier for tip labels in the tree + site summary.')
    _add_advanced_argument(advanced_sites, '--tree_site_fig_max_height', show_advanced=show_advanced,
                      metavar='FLOAT', default=24.0, required=False, type=float,
                      help='default=%(default)s: Maximum figure height in inches for the tree + site summary.')
    site.add_argument('--cb_file', metavar='PATH', default='csubst_cb_2.tsv', required=False, type=str,
                      help='default=%(default)s: PATH to csubst_cb_*.tsv output of csubst search.')
    site.add_argument('--untrimmed_cds', metavar='PATH', default=None, required=False, type=str,
                      help='default=%(default)s: PATH to fasta file containing untrimmed CDS sequence(s). '
                           'Codon positions along the sequence(s) appear in the output tsv.')
    site.add_argument('--pdb', metavar='PATH/PDB_CODE/besthit', default=None, required=False, type=str,
                      help='default=%(default)s: '
                           'One of the followings. '
                           'PATH: PATH to the downloaded pdb file. '
                           'PDB CODE: e.g. 3SV0. PDB file will be fetched from the database. '
                           'The PDB protein sequence will be aligned with mafft, '
                           'and a pymol session will be generated. '
                           'besthit: Run sequence search and fetch the best-hit model. See --database and --database_search.')
    site.add_argument('--database', metavar='DATABASE1,DATABASE2,...', default='swissmodel,pdb,alphafold,alphafill', required=False, type=str,
                      help='default=%(default)s: '
                           'Comma-delimited names of protein structure databases to search. '
                           'The top priority is given to the first. '
                           'Use pdb for an RCSB PDB structure. Use swissmodel, alphafold, or alphafill '
                           'to retrieve a model by UniProt accession.')
    _add_database_search_arguments(site)
    site.add_argument('--database_evalue_cutoff', metavar='FLOAT', default=1.0, required=False, type=float,
                      help='default=%(default)s: E-value cutoff in the database searches.')
    site.add_argument('--database_minimum_identity', metavar='FLOAT', default=0.25, required=False, type=float,
                      help='default=%(default)s: The minimum sequence identity for the database searches. Applied to MMseqs2. See https://search.rcsb.org/index.html#search-api')
    _add_advanced_argument(advanced_sites, '--database_timeout', show_advanced=show_advanced,
                      metavar='FLOAT', default=30.0, required=False, type=float,
                      help='default=%(default)s: Network timeout in seconds for online structure database requests.')
    site.add_argument('--user_alignment', metavar='PATH', default=None, required=False, type=str,
                      help='default=%(default)s: The user-provided alignment FASTA for the substitution mapping to protein structures.')
    site.add_argument('--remove_solvent', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Whether to remove solvent and small non-specific ligands. '
                           'Used only with --pdb.')
    site.add_argument('--remove_ligand', metavar='CODE1,CODE2,CODE3,...', default='', type=str,
                      help='default=%(default)s: Comma-delimited list of PDB ligand codes to be removed. '
                           'e.g., "so4,po4,bme". '
                           'Used only with --pdb.')
    site.add_argument('--mask_subunit', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Whether to mask unrelated subunits. '
                           'Used only with --pdb.')
    site.add_argument('--mafft_exe', metavar='PATH', default='mafft', required=False, type=str,
                      help='default=%(default)s: PATH to mafft executable.')
    _add_advanced_argument(advanced_sites, '--mafft_op', show_advanced=show_advanced,
                      metavar='FLOAT', default=-1, required=False, type=float,
                      help='default=%(default)s: mafft --op parameter. -1 to use the default value.')
    _add_advanced_argument(advanced_sites, '--mafft_ep', show_advanced=show_advanced,
                      metavar='FLOAT', default=-1, required=False, type=float,
                      help='default=%(default)s: mafft --ep parameter. -1 to use the default value.')
    site.add_argument('--pymol_gray', metavar='INT', default=80, required=False, type=int,
                      help='default=%(default)s: Gray value for no-substitution sites. 0=black, 100=white')
    site.add_argument('--pymol_color_by', metavar='auto|substitution|vesm', default='auto', required=False, type=str,
                      choices=['auto', 'substitution', 'vesm'],
                      help='default=%(default)s: Residue coloring in PyMOL. "auto" uses VESM when enabled and '
                           'otherwise preserves substitution-category coloring.')
    site.add_argument('--pymol_transparency', metavar='FLOAT', default=0.65, required=False, type=float,
                      help='default=%(default)s: Surface transparency. 0=non-transparent, 1=completely transparent')
    _add_advanced_argument(advanced_sites, '--pymol_surface_quality', show_advanced=show_advanced,
                      metavar='INT', default=-1, required=False, type=int,
                      help='default=%(default)s: PyMOL surface quality setting. Lower values speed up surface generation at the cost of smoothness.')
    site.add_argument('--pymol_img', metavar='yes|no', default='yes', type=strtobool,
                      help='default=%(default)s: Whether to generate a rendered 6-view image file of protein structure.')
    _add_advanced_argument(advanced_sites, '--pymol_max_num_chain', show_advanced=show_advanced,
                         metavar='INT', default=20, required=False, type=int,
                         help='default=%(default)s: Maximum number of chains to visualize. '
                               'If the number of chains in the PDB file is larger than this value, '
                               '--pymol_img will be disabled.')
    _add_advanced_argument(advanced_sites, '--vep_device', show_advanced=show_advanced,
                           metavar='auto|cpu|cuda|mps', default='auto', type=str,
                           help='default=%(default)s: Device for VESM inference. "auto" prefers CUDA, then MPS, then CPU.')
    _add_advanced_argument(advanced_sites, '--vep_no_download', show_advanced=show_advanced,
                           metavar='yes|no', default='no', type=strtobool,
                           help='default=%(default)s: Require an existing local VESM resource.')
    _add_advanced_argument(advanced_sites, '--vep_cache', show_advanced=show_advanced,
                           metavar='yes|no', default='yes', type=strtobool,
                           help='default=%(default)s: Reuse the shared VESM mutation-score cache.')
    _add_advanced_argument(advanced_sites, '--vep_cache_file', show_advanced=show_advanced,
                           metavar='PATH', default='', type=str,
                           help='default=<resource cache>/scores/vesm-35m.tsv: Optional VESM score-cache path.')
    site.add_argument('--uniprot_feature_types', metavar='all|TYPE1,TYPE2,...', default='all', required=False, type=str,
                      help='default=%(default)s: UniProt feature types to append to the sites output table. '
                           'By default ("all"), all available UniProt features are considered. '
                           'Redundant annotations (including the uniprot_feature_types_* column) are excluded unless '
                           '--uniprot_include_redundant is "yes". '
                           'Use a comma-delimited subset to filter (e.g., "Active site,Binding site").')
    site.add_argument('--uniprot_include_redundant', metavar='yes|no', default='no', required=False, type=strtobool,
                      help='default=%(default)s: Include site-invariant/redundant UniProt annotations '
                           '(e.g., accession columns and full-length features such as Chain).')
    site.add_argument('--export2chimera', metavar='yes|no', default='no', required=False, type=strtobool,
                      help='default=%(default)s: Set "yes" to export files for the visualization of '
                           'convergence/divergence probabilities with UCSF Chimera. '
                           '--untrimmed_cds is required.')
    site.set_defaults(handler=command_sites)


def _register_search_parser(psr_as, psr_co, psr_fg, psr_iq, psr_out_analyze, psr_rc, show_advanced, subparsers):
    # search
    help_txt = 'calculates convergence rates and other metrics on branch combinations. '
    help_txt += 'See `csubst search -h` (legacy alias: `csubst analyze -h`).'
    analyze = subparsers.add_parser('search', aliases=['analyze'], help=help_txt, parents=[psr_co,psr_iq,psr_fg,psr_as,psr_rc,psr_out_analyze])
    _add_foreground_trait_options(analyze, search=True)
    analyze.set_defaults(handler=command_search)
    _add_search_subcommand_args(analyze, show_advanced=show_advanced)
    analyze.add_argument('--search_strategy', choices=['expansion', 'site_index'], default='expansion',
                         help='Default expansion extends K-1 subsets. Experimental site_index enumerates '
                              'site-supported any2spe hits without a subset cap. Requires --min_ocn_site_pp > 0.')
    analyze.add_argument('--site_index_mode', choices=['hits', 'max_k'],
                         help='Write all qualifying rows (hits), or the highest K and then highest finite '
                              'omegaC per draw (max_k). Site index defaults to hits, or max_k with permutations.')
    analyze.add_argument('--site_index_resume', type=strtobool, default=False, metavar='yes|no',
                         help='Enable atomic checkpoints and resume matching site_index max_k runs.')
    analyze.add_argument('--pair_posterior', choices=['separate', 'joint'], default='separate',
                         help='default=%(default)s: Compute observed any2spe counts using separate branch '
                              'probabilities or their joint posterior. Joint requires --output_stat any2spe '
                              'and --max_arity 2. Expected counts use the selected fitted codon model as usual.')


def _register_inspect_parser(psr_as, psr_co, psr_fg, psr_iq, psr_out_inspect, psr_output_manifest, psr_rc, psr_treeplot, show_advanced, subparsers):
    # inspect
    help_txt = 'writes branch/tree/state inspection outputs without running convergence statistics. See `csubst inspect -h`'
    inspect = subparsers.add_parser('inspect', help=help_txt, parents=[psr_co,psr_iq,psr_fg,psr_as,psr_rc,psr_treeplot,psr_output_manifest,psr_out_inspect])
    inspect.add_argument('--plot_state_aa', metavar='no|all|SITE_SPEC', default='no', type=str,
                         help='default=%(default)s: Write ancestral amino-acid state trees from unfiltered sites. '
                              'Use "all" for one multi-page PDF with every site, '
                              '"2,5,10" for one multi-page PDF with one site per page, '
                              'or "2-5-10" for one single-page PDF with concatenated site labels.')
    inspect.add_argument('--plot_state_codon', metavar='no|all|SITE_SPEC', default='no', type=str,
                         help='default=%(default)s: Write ancestral codon state trees from unfiltered sites. '
                              'Use "all" for one multi-page PDF with every site, '
                              '"2,5,10" for one multi-page PDF with one site per page, '
                              'or "2-5-10" for one single-page PDF with concatenated site labels.')
    inspect.add_argument('--plot_state_aa_highlight_pattern', metavar='AASEQ', default='', type=str,
                         help='default=%(default)s: When --plot_state_aa requests specific site(s), '
                              'highlight tip labels whose concatenated amino-acid states exactly match this pattern. '
                              'If all descendant leaves of a clade match, branch/clade coloring is also highlighted.')
    inspect.add_argument('--plot_state_aa_highlight_color', metavar='COLOR', default='crimson', type=str,
                         help='default=%(default)s: Matplotlib color for --plot_state_aa_highlight_pattern matches.')
    inspect.add_argument('--combination_count_max_arity', metavar='INTEGER', default=10, type=int,
                         help='default=%(default)s: Maximum branch-combination arity (K) reported in '
                              'csubst_combination_count.tsv. Counts are computed exactly from tree topology '
                              'without enumerating branch combinations.')
    advanced_inspect = inspect.add_argument_group('advanced inspection and rendering tuning')
    _add_advanced_argument(advanced_inspect, '--tree_tip_label_spacing', show_advanced=show_advanced,
                         metavar='FLOAT', default=1.0, type=float,
                         help='default=%(default)s: Vertical spacing multiplier for inspect tree tip labels. '
                              '1.0 keeps the current layout; 2.0 doubles the spacing by increasing figure height per leaf.')
    _add_advanced_argument(advanced_inspect, '--tree_fig_max_height', show_advanced=show_advanced,
                         metavar='FLOAT', default=180.0, type=float,
                         help='default=%(default)s: Maximum PDF page height in inches for inspect tree plots. '
                              'Increase this together with --tree_tip_label_spacing for very large trees.')
    inspect.add_argument('--plot_nonsyn_recode_pca', metavar='yes|no', default='no', type=strtobool,
                         help='default=%(default)s: Write csubst_nonsyn_recoding_pca.png from input alignment.')
    inspect.add_argument('--plot_nonsyn_recode_pca_3di20', metavar='yes|no', default='no', type=strtobool,
                         help='default=%(default)s: Include 3di20 in csubst_nonsyn_recoding_pca.png.')
    _add_advanced_argument(advanced_inspect, '--sa_smoke_max_branches', show_advanced=show_advanced,
                         metavar='INTEGER', default=0, type=int,
                         help='default=%(default)s: CPU smoke mode for --nonsyn_recode 3di20. '
                              'Limit 3Di inference to the first N non-root branches ordered by branch_id. '
                              'Set 0 to disable.')
    _add_advanced_argument(advanced_inspect, '--download_prostt5', show_advanced=show_advanced,
                         metavar='yes|no', default='no', type=strtobool,
                         help='default=%(default)s: Download/check ProstT5 model files and exit.')
    inspect.set_defaults(handler=command_inspect)


def _build_parser(show_advanced=False):
    # Main parser
    help_epilog = ('This help includes advanced options.' if show_advanced else
                   'Advanced options are hidden. Use `csubst SUBCOMMAND --help-advanced` to show them.')
    parser = argparse.ArgumentParser(
        description='CSUBST - a toolkit for molecular convergence detection. For details, see https://github.com/kfuku52/csubst',
        epilog=help_epilog,
    )
    parser.add_argument('--version', action='version', version='CSUBST version: {}'.format(__version__))
    _add_output_namespace_args(parser, include_outdir=False, include_output_prefix=False, include_log_file=True)
    subparsers = parser.add_subparsers(dest='subcommand')

    # shared: common
    psr_co = _make_common_parser(show_advanced)

    psr_out_analyze = _make_output_parent_parser(default_outdir='csubst_search', default_prefix='csubst')
    psr_out_benchmark = _make_output_parent_parser(default_outdir='csubst_benchmark', default_prefix='csubst')
    psr_out_benchmark_plot = _make_output_parent_parser(default_outdir='csubst_benchmark_plot', default_prefix='csubst')
    psr_out_doctor = _make_output_parent_parser(default_outdir='csubst_doctor', default_prefix='csubst')
    psr_out_inspect = _make_output_parent_parser(default_outdir='csubst_inspect', default_prefix='csubst')
    psr_out_simulate = _make_output_parent_parser(default_outdir='csubst_simulate', default_prefix='csubst')
    psr_out_scan = _make_output_parent_parser(default_outdir='csubst_scan', default_prefix='csubst')
    psr_out_sites = _make_output_parent_parser(default_outdir='csubst_sites', default_prefix='csubst')

    # shared: IQ-TREE inputs
    psr_iq = _make_iqtree_parser(show_advanced)
    psr_iq_search = _make_iqtree_parser(show_advanced, default_model='ECMK07_GY0K+F+R4')

    # shared: Ancestral_state
    psr_as = _make_ancestral_parser()
    psr_rc = _make_recoding_parser(show_advanced)
    psr_treeplot = _make_treeplot_parser()
    psr_output_manifest = argparse.ArgumentParser(add_help=False)
    psr_output_manifest.add_argument('--output_manifest', metavar='yes|no', default='yes', required=False, type=strtobool,
                                     help='default=%(default)s: Write an outputs manifest TSV with generated files, '
                                          'sizes, and key command parameters.')

    # shared: foreground
    psr_fg = _make_foreground_parser(show_advanced)

    psr_fg_scan = _make_scan_foreground_parser(show_advanced)

    _register_dataset_parser(subparsers)

    _register_download_parser(show_advanced, subparsers)

    _register_simulate_parser(psr_co, psr_fg, psr_iq, psr_out_simulate, subparsers)

    _register_scan_parser(psr_as, psr_co, psr_fg_scan, psr_iq, psr_out_scan, psr_rc, psr_treeplot, show_advanced, subparsers)

    _register_benchmark_parser(psr_as, psr_co, psr_fg, psr_iq_search, psr_out_benchmark, psr_output_manifest, psr_rc, show_advanced, subparsers)

    _register_benchmark_plot_parser(psr_out_benchmark_plot, psr_output_manifest, subparsers)

    _register_doctor_parser(psr_co, psr_fg, psr_iq, psr_out_doctor, psr_output_manifest, psr_rc, subparsers)

    _register_sites_parser(psr_as, psr_co, psr_iq, psr_out_sites, psr_output_manifest, psr_rc, psr_treeplot, show_advanced, subparsers)

    _register_search_parser(psr_as, psr_co, psr_fg, psr_iq_search, psr_out_analyze, psr_rc, show_advanced, subparsers)

    _register_inspect_parser(psr_as, psr_co, psr_fg, psr_iq, psr_out_inspect, psr_output_manifest, psr_rc, psr_treeplot, show_advanced, subparsers)
    for subparser in set(subparsers.choices.values()):
        subparser.epilog = help_epilog
    return parser


def _main(argv=None, parsed_args=None):
    if argv is None:
        argv = sys.argv[1:]
    if parsed_args is None:
        argv, show_advanced = _normalize_help_argv(list(argv))
        parser = _build_parser(show_advanced=show_advanced)
        args = parser.parse_args(argv)
    else:
        args = parsed_args
        parser = None
    if not hasattr(args, 'handler'):
        if parser is not None:
            parser.print_help()
        return

    csubst_start = time.time()
    print('CSUBST start:', datetime.datetime.now(datetime.timezone.utc), flush=True)
    try:
        with runtime.run_tempdir_context():
            args.handler(args)
    except (ValueError, AssertionError) as e:
        sys.stderr.write(str(e).strip() + '\n')
        sys.exit(2)

    txt = '\nCSUBST end: {}, Elapsed time = {:,.1f} sec'
    print(txt.format(datetime.datetime.now(datetime.timezone.utc), int(time.time()-csubst_start)), flush=True)


def _reserve_command_output(args, layout):
    if getattr(args, 'subcommand', '') in ('search', 'analyze'):
        from csubst import output_run

        return output_run.search_output_lock(layout)
    return contextlib.nullcontext()


def main(argv=None):
    """Run the CLI and return its exit status when execution completes."""

    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)
    if _is_informational_invocation(argv):
        return _main(argv=argv)
    normalized_argv, show_advanced = _normalize_help_argv(argv)
    preflight_parser = _build_parser(show_advanced=show_advanced)
    preflight_args = argparse.Namespace()
    parse_error = io.StringIO()
    try:
        with contextlib.redirect_stderr(
            _TeeTextStream(sys.stderr, parse_error)
        ):
            preflight_args = preflight_parser.parse_args(normalized_argv, namespace=preflight_args)
    except SystemExit:
        layout = _resolve_output_layout_from_argv(argv)
        log_path = layout['log_file']
        try:
            cli_io.validate_log_destination(log_path, preflight_parser, preflight_args, argv)
            cli_io.validate_output_destinations(
                layout, preflight_args, [('log --log_file', log_path)],
            )
            with _reserve_command_output(preflight_args, layout), open(
                log_path, 'a', buffering=1, encoding='utf-8',
            ) as log_file:
                log_file.write(parse_error.getvalue())
        except (ValueError, OSError) as exc:
            sys.stderr.write(str(exc) + '\n')
        raise
    try:
        layout = runtime.ensure_output_layout(vars(preflight_args).copy(), create_dir=False)
        log_path = layout['log_file']
        cli_io.validate_log_destination(log_path, preflight_parser, preflight_args, argv)
        runtime.validate_compressed_iqtree_fit(vars(preflight_args))
        protected = list(cli_io.input_paths(preflight_parser, preflight_args, argv))
        protected.append(('log --log_file', log_path))
        cli_io.validate_output_destinations(layout, preflight_args, protected)
        runtime.ensure_output_layout(layout, create_dir=True)
    except (ValueError, OSError) as exc:
        preflight_parser.error(str(exc))
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_reserve_command_output(preflight_args, layout))
        except (ValueError, OSError) as exc:
            preflight_parser.error(str(exc))
        with output_safety.output_context(protected), open(log_path, 'w', buffering=1, encoding='utf-8') as log_file:
            stdout_tee = _TeeTextStream(sys.stdout, log_file)
            stderr_tee = _TeeTextStream(sys.stderr, log_file)
            with contextlib.redirect_stdout(stdout_tee), contextlib.redirect_stderr(stderr_tee):
                return _main(argv=normalized_argv, parsed_args=preflight_args)


if __name__ == "__main__":
    main()
