import pytest

from factories import make_args
from csubst import asrv, cli, param


@pytest.mark.parametrize('command', ['search', 'analyze'])
def test_n_site_rate_default_preserves_codon_model_and_auto_resolution(command):
    parser = cli._build_parser()
    default = param.get_global_parameters(parser.parse_args([command]))
    assert (default['expectation_method'], default['asrv']) == ('codon_model', 'each')
    assert 'urn_estimator' not in default
    asrv.validate_options(default)
    for options, mode in [([], 'empirical_all'), (['--asrv', 'empirical'], 'empirical'),
                          (['--asrv', 'each'], 'each'), (['--urn_model', 'fisher'], 'each')]:
        args = parser.parse_args([command, '--expectation_method', 'urn', *options])
        result = param.get_global_parameters(args)
        assert (result['asrv'], result['urn_n_site_rates']) == (mode, 'n')
        asrv.validate_options(result)
        assert asrv.effective_mode(result) == mode
        if mode in asrv.EMPIRICAL_MODES:
            assert asrv.urn_estimator(result) == ('independent' if mode == 'empirical_all' else 'pooled')


def test_n_site_rates_do_not_leak_into_unrelated_commands():
    args = cli._build_parser().parse_args(['simulate'])
    assert 'urn_n_site_rates' not in param.get_global_parameters(args)


@pytest.mark.parametrize('mode', ['auto', 'empirical_all', 'empirical'])
@pytest.mark.parametrize('rates', ['n', 'ns'])
def test_empirical_n_site_rates(mode, rates):
    args = cli._build_parser().parse_args([
        'search', '--expectation_method', 'urn', '--asrv', mode, '--urn_n_site_rates', rates,
    ])
    result = param.get_global_parameters(args)
    assert result['asrv'] == ('empirical_all' if mode == 'auto' else mode)
    assert result['urn_n_site_rates'] == rates
    assert asrv.urn_estimator(result) == 'pooled'


@pytest.mark.parametrize('extra,estimator,rates', [
    ([], 'independent', 'n'),
    (['--urn_estimator', 'independent'], 'independent', 'n'),
    (['--urn_estimator', 'pooled'], 'pooled', 'n'),
    (['--urn_estimator', 'pooled', '--urn_n_site_rates', 'ns'], 'pooled', 'ns'),
])
@pytest.mark.parametrize('mode', ['auto', 'empirical_all'])
def test_estimator_across_arities_and_revalidation(extra, estimator, rates, mode):
    args = cli._build_parser().parse_args([
        'search', '--expectation_method', 'urn', '--asrv', mode, '--max_arity', '5',
        '--urn_n_regions', '1-2', '--output_stat', 'any2dif', *extra,
    ])
    g = param.get_global_parameters(args)
    assert g['asrv'] == 'empirical_all'
    assert asrv.urn_estimator(g) == estimator
    assert g['urn_n_site_rates'] == rates
    asrv.validate_options(g)
    assert asrv.urn_estimator(g) == estimator


@pytest.mark.parametrize('estimator', ['independent', 'pooled'])
@pytest.mark.parametrize('extra,reason', [
    ([], '--expectation_method urn'),
    (['--expectation_method', 'urn', '--asrv', 'each'], 'empirical_all'),
    (['--expectation_method', 'urn', '--asrv', 'empirical'], 'empirical_all'),
    (['--expectation_method', 'urn', '--urn_model', 'fisher'], 'Wallenius'),
    (['--expectation_method', 'urn', '--output_stat', 'spe2spe'], 'any2any/any2spe/any2dif'),
])
def test_explicit_estimator_rejects_incompatible_runs(estimator, extra, reason):
    args = cli._build_parser().parse_args(['search', '--urn_estimator', estimator, *extra])
    with pytest.raises(ValueError, match='--urn_estimator .*' + reason):
        param.get_global_parameters(args)


@pytest.mark.parametrize('rates', ['n', 'ns'])
def test_explicit_independent_rejects_legacy_selector(rates):
    args = cli._build_parser().parse_args([
        'search', '--expectation_method', 'urn', '--urn_estimator', 'independent', '--urn_n_site_rates', rates,
    ])
    with pytest.raises(ValueError, match='--urn_estimator independent .*--urn_n_site_rates'):
        param.get_global_parameters(args)


@pytest.mark.parametrize('rates', ['n', 'ns'])
@pytest.mark.parametrize('options,reason', [
    ([], '--expectation_method urn'),
    (['--expectation_method', 'codon_model'], '--expectation_method urn'),
    (['--expectation_method', 'urn', '--asrv', 'each'], 'empirical_all or empirical'),
    (['--expectation_method', 'urn', '--urn_model', 'fisher'], 'Wallenius'),
    (['--expectation_method', 'urn', '--output_stat', 'spe2spe'], 'any2any/any2spe/any2dif'),
])
def test_explicit_n_site_rates_cannot_be_silently_ignored(options, reason, rates):
    args = cli._build_parser().parse_args(['search', '--urn_n_site_rates', rates, *options])
    with pytest.raises(ValueError, match=f'--urn_n_site_rates {rates} .*{reason}'):
        param.get_global_parameters(args)


@pytest.mark.parametrize('rates', [None, 'n', 'ns'])
@pytest.mark.parametrize('changes', [
    dict(expectation_method='codon_model'), dict(asrv='each'), dict(urn_model='fisher'),
])
def test_reused_configs_preserve_explicit_n_site_rates(rates, changes):
    g = dict(asrv='auto', expectation_method='urn')
    if rates is not None:
        g['urn_n_site_rates'] = rates
    asrv.validate_options(g)
    assert asrv.effective_mode(g) == 'empirical_all'
    assert asrv.urn_n_site_rates(g) == (rates or 'n')
    updated = dict(g, **changes)
    if rates is None:
        assert asrv.effective_mode(updated) == 'each'
        asrv.validate_options(updated)
    else:
        with pytest.raises(ValueError, match=f'--urn_n_site_rates {rates} '):
            asrv.effective_mode(updated)


def test_n_site_rates_validation_for_direct_callers():
    g = dict(asrv='auto', expectation_method='urn', urn_n_site_rates=' NS ')
    asrv.validate_options(g)
    assert g['urn_n_site_rates'] == 'ns'
    with pytest.raises(ValueError, match='--urn_n_site_rates'):
        param.get_global_parameters(make_args(expectation_method='urn', urn_n_site_rates='s'))
    with pytest.raises(ValueError, match='--urn_estimator'):
        asrv.validate_options(dict(asrv='auto', expectation_method='urn', urn_estimator='other'))


@pytest.mark.parametrize('extra, expected', [
    ([], 'empirical_all'),
    (['--asrv', 'empirical'], 'empirical'),
    (['--asrv', 'empirical_all'], 'empirical_all'),
    (['--output_stat', 'any2spe'], 'empirical_all'),
    (['--asrv', 'each'], 'each'),
    (['--max_arity', '3'], 'empirical_all'),
    (['--max_arity', '3', '--output_stat', 'spe2spe'], 'each'),
    (['--urn_model', 'fisher'], 'each'),
    (['--calc_omegaC_pvalue', 'yes', '--output_stat', 'any2spe'], 'each'),
])
def test_resolve_search_urn_default(extra, expected):
    args = cli._build_parser().parse_args(['search', '--expectation_method', 'urn', *extra])
    assert param.get_global_parameters(args)['asrv'] == expected


def test_cross_fitted_empirical_still_requires_pairs():
    args = cli._build_parser().parse_args([
        'search', '--expectation_method', 'urn', '--asrv', 'empirical', '--max_arity', '3',
    ])
    with pytest.raises(ValueError, match='branch pairs'):
        param.get_global_parameters(args)


@pytest.mark.parametrize('mode', ['empirical', 'empirical_all'])
def test_explicit_empirical_rejects_incompatible_statistics(mode):
    args = cli._build_parser().parse_args([
        'search', '--expectation_method', 'urn', '--asrv', mode, '--output_stat', 'spe2spe',
    ])
    with pytest.raises(ValueError, match='destination|any2any/any2spe/any2dif'):
        param.get_global_parameters(args)


def test_cli_and_parameters_accept_training_concentration_report():
    args = cli._build_parser(show_advanced=True).parse_args([
        'search', '--expectation_method', 'urn', '--asrv_training_branches', 'background',
        '--asrv_concentration', '2', '--asrv_report', 'yes',
        '--urn_wallenius_expectation', 'exact',
    ])
    result = param.get_global_parameters(args)
    assert result['asrv_concentration'] == 2
    assert result['asrv_report'] is True
    assert result['asrv_training_branches'] == 'background'
    assert result['urn_wallenius_expectation'] == 'exact'


def test_cli_accepts_quadrature_and_shared_rate_draws():
    args = cli._build_parser(show_advanced=True).parse_args([
        'search', '--expectation_method', 'urn', '--asrv', 'file',
        '--urn_wallenius_expectation', 'quadrature', '--asrv_posterior_draws', '64',
    ])
    result = param.get_global_parameters(args)
    assert result['urn_wallenius_expectation'] == 'quadrature'
    assert result['asrv_posterior_draws'] == 64


@pytest.mark.parametrize('additional, expected', [
    (['--substitution_posterior', 'marginal'], 'requires joint'),
    (['--calibrate_longtail', 'yes'], 'external pipeline calibration'),
    (['--asrv_report', 'yes'], 'fixed-weight'),
])
def test_shared_rate_draws_reject_incompatible_estimators(additional, expected):
    args = cli._build_parser(show_advanced=True).parse_args([
        'search', '--expectation_method', 'urn', '--asrv', 'file',
        '--asrv_posterior_draws', '64', *additional,
    ])
    with pytest.raises(ValueError, match=expected):
        param.get_global_parameters(args)


@pytest.mark.parametrize('options,match', [
    ({'asrv_concentration': -1}, 'concentration'),
    ({'asrv_concentration': float('nan')}, 'concentration'),
    ({'asrv_concentration': float('inf')}, 'concentration'),
    ({'asrv': 'pool', 'asrv_concentration': 2}, 'only to'),
    ({'asrv': 'file', 'asrv_training_branches': 'background'}, 'empirical'),
    ({'asrv_training_branches': '1,1'}, 'duplicate'),
    ({'urn_model': 'fisher', 'urn_wallenius_expectation': 'exact'}, 'Wallenius'),
])
def test_invalid_asrv_combinations_fail(options, match):
    with pytest.raises(ValueError, match=match):
        param.get_global_parameters(make_args(expectation_method='urn', **options))


def test_custom_asrv_on_codon_model_fails_instead_of_being_ignored():
    with pytest.raises(ValueError, match='require --expectation_method urn'):
        param.get_global_parameters(make_args(asrv_concentration=2))


def test_external_recoding_training_requires_auto_scheme():
    with pytest.raises(ValueError, match='requires srchisq6 or kgbauto6'):
        param.get_global_parameters(make_args(nonsyn_recode_training_alignment='train.fa'))
    result = param.get_global_parameters(make_args(nonsyn_recode='srchisq6', nonsyn_recode_training_alignment='train.fa'))
    assert result['nonsyn_recode_training_alignment'] == 'train.fa'


def test_epistasis_cannot_silently_reintroduce_foreground_training():
    with pytest.raises(ValueError, match='structure cross-fitting defines its own clade training sets'):
        param.get_global_parameters(make_args(expectation_method='urn', asrv_training_branches='background', epistasis_beta='1'))
