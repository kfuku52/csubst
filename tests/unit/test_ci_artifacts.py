"""Guard against skipped platform coverage and source-shadowed wheel checks."""

import importlib.util
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
import zipfile

import pytest
import cli_runner


SCRIPT_DIR = Path(__file__).resolve().parents[2] / '.github' / 'scripts'


def load_script(name):
    spec = importlib.util.spec_from_file_location('ci_test_' + name, SCRIPT_DIR / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ci_scope = load_script('ci_scope')
installed_package = load_script('_installed_package')


@pytest.fixture
def check_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CSUBST_SDIST_GLOB', str(tmp_path / 'csubst-*.tar.gz'))
    monkeypatch.setenv('CSUBST_WHEEL_GLOB', str(tmp_path / 'csubst-*.whl'))
    runtime = {
        'csubst/__init__.py', 'csubst/config_types.py', 'csubst/expected_sparse.py',
        'csubst/tsv.py', 'csubst/py.typed', 'csubst/benchmark_inputs.py',
        'csubst/_vendor/example/module.py', 'csubst/dataset/PEPC.alignment.fa',
        'csubst/dataset/nested/example.gz', 'csubst/substitution_matrix/example.dat',
    }
    notices = {
        'LICENSE', 'THIRD_PARTY_NOTICES.md', 'licenses/BIOPYTHON_LICENSE.rst',
        'licenses/STRUCTURAL_PREDICTORS_LICENSE.txt', 'csubst/_vendor/pyvolve/LICENSE.txt',
    }
    sources = {f'csubst/{name}.{ext}' for name in installed_package.EXTENSIONS for ext in ('pyx', 'c')}
    support = {
        'Makefile', 'pytest.ini', 'TESTING.md', 'tests/conftest.py', 'tests/support/process_workers.py',
        'tools/evaluate_epistasis_simulation.py', 'tools/evaluate_urn_pipeline.py',
        'tools/scan_evolution_benchmark.py', 'tools/validate_scan_calibration.py',
        'tools/compare_3di_validation.py', 'tools/validate_3di_fixed_gtr.py', 'tools/validate_3di_predictions.py',
        'reports/scientific_review_20260910/calibrate_site_selection.py',
        '.github/scripts/_safe_workdir.py', '.github/scripts/_installed_package.py', 'tests/csubst/helper.py',
    }
    info = 'csubst-1.dist-info'
    metadata = (
        'Requires-Python: >=3.10\n'
        'Description-Content-Type: text/markdown\n'
        'Classifier: Programming Language :: Python :: 3.14\n'
        'Requires-Dist: pymol-open-source<3.3,>=3.2.0a0; extra == "structure"\n'
    )
    for dep in ('ete4', 'numpy', 'scipy', 'pandas', 'matplotlib', 'defusedxml', 'requests'):
        metadata += f'Requires-Dist: {dep}\n'
    for dep in ('ruff', 'mypy', 'build', 'twine'):
        metadata += f'Requires-Dist: {dep}; extra == "dev"\n'

    def check(*, omit_sdist=None, omit_wheel=None, extra_wheel=None):
        with tarfile.open('csubst-1.tar.gz', 'w:gz') as archive:
            directory = tarfile.TarInfo('csubst-1/csubst/dataset/nested')
            directory.type = tarfile.DIRTYPE
            archive.addfile(directory)
            for name in (runtime | sources | notices | support) - {omit_sdist}:
                archive.addfile(tarfile.TarInfo(f'csubst-1/{name}'))
        with zipfile.ZipFile('csubst-1-py3-none-any.whl', 'w') as archive:
            for name in (runtime | notices) - {omit_wheel}:
                archive.writestr(f'{info}/licenses/{name}' if name in notices else name, b'')
            if extra_wheel:
                archive.writestr(extra_wheel, b'')
            archive.writestr(f'{info}/METADATA', metadata)
            archive.writestr(f'{info}/entry_points.txt', '[console_scripts]\ncsubst = csubst.cli:main\n')
        load_script('package_artifact_check')

    return check


def test_package_artifacts_accept_matching_archives_without_binaries(check_artifacts, capsys):
    check_artifacts()
    output = capsys.readouterr().out
    assert 'Verified source distribution:' in output
    assert 'Verified wheel:' in output


@pytest.mark.parametrize('missing', [
    *(f'csubst/{name}.{ext}' for name in installed_package.EXTENSIONS for ext in ('c', 'pyx')),
    'licenses/STRUCTURAL_PREDICTORS_LICENSE.txt',
])
def test_package_artifacts_require_sdist_files(check_artifacts, missing):
    with pytest.raises(RuntimeError) as error:
        check_artifacts(omit_sdist=missing)
    assert missing in str(error.value)


@pytest.mark.parametrize('missing', [
    'licenses/STRUCTURAL_PREDICTORS_LICENSE.txt', 'csubst/benchmark_inputs.py',
    'csubst/_vendor/example/module.py', 'csubst/py.typed', 'csubst/dataset/PEPC.alignment.fa',
    'csubst/dataset/nested/example.gz', 'csubst/substitution_matrix/example.dat',
])
def test_package_artifacts_require_wheel_files(check_artifacts, missing):
    decoy = 'csubst/other/' + missing if missing.startswith('csubst/') else None
    with pytest.raises(RuntimeError) as error:
        check_artifacts(omit_wheel=missing, extra_wheel=decoy)
    assert missing in str(error.value)


@pytest.mark.parametrize('source', ['csubst/omega_cy.c', 'csubst/omega_cy.pyx'])
def test_package_artifacts_exclude_sources_from_wheel(check_artifacts, source):
    with pytest.raises(RuntimeError, match='runtime-unnecessary files'):
        check_artifacts(extra_wheel=source)


@pytest.mark.parametrize('paths, expected', [
    (['csubst/runtime.py'], True),
    (['csubst/substitution_cy.pyx'], True),
    (['setup.py'], True),
    (['pyproject.toml'], True),
    (['.github/workflows/pytest.yml'], True),
    (['tests/unit/test_runtime_threads.py'], True),
    (['README.md', 'docs/ARCHITECTURE.md'], False),
    (['csubst/omega_statistics.py'], False),
])
def test_platform_coverage_tracks_build_and_runtime_changes(paths, expected):
    assert ci_scope.needs_macos(paths) is expected


@pytest.mark.parametrize('event_name, event', [
    ('schedule', {}),
    ('workflow_dispatch', {}),
    ('push', {'before': '0' * 40}),
    ('push', {'before': None}),
    ('pull_request', {}),
])
def test_unknown_or_periodic_diff_keeps_platform_coverage(event_name, event):
    assert ci_scope.changed_paths(event_name, event) is None


def test_missing_git_history_keeps_platform_coverage(monkeypatch):
    monkeypatch.setattr(ci_scope.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=128))
    assert ci_scope.changed_paths('push', {'before': 'a' * 40}) is None


def test_pull_request_compares_against_base_commit(monkeypatch):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout='csubst/runtime.py\nREADME.md\n')

    monkeypatch.setattr(ci_scope.subprocess, 'run', run)
    paths = ci_scope.changed_paths('pull_request', {'pull_request': {'base': {'sha': 'b' * 40}}})
    assert paths == ['csubst/runtime.py', 'README.md']
    assert commands == [['git', 'diff', '--name-only', 'b' * 40, 'HEAD']]


@pytest.mark.parametrize('paths, patch_only, expected', [
    (['README.md', 'docs/ARCHITECTURE.md', 'reports/run/results.json'], False, False),
    (['README.md', 'csubst/__init__.py'], True, False),
    (['README.md', 'csubst/__init__.py'], False, True),
    (['reports/scientific_review_20260910/calibrate_site_selection.py'], False, True),
    (['csubst/omega.py'], False, True), (['tests/unit/test_tree_core.py'], False, True),
    (['.github/workflows/pytest.yml'], False, True), (['pyproject.toml'], False, True),
    ([], False, True), (['unknown-file'], False, True),
])
def test_numerical_coverage_only_excludes_known_documentation(paths, patch_only, expected):
    assert ci_scope.needs_numerical(paths, patch_only) is expected


@pytest.mark.parametrize('after, expected', [
    ("__version__ = '1.2.4'\nx = None\n", True),
    ("__version__ = '1.3.0'\nx = None\n", False),
    ("__version__ = '1.2.4'\nx = 'changed'\n", False),
    ("__version__ = '1.2.3'\nx = None\n", False),
    ("__version__ = unknown\nx = None\n", False),
])
def test_docs_patch_bump_cannot_hide_code_or_release_changes(after, expected):
    assert ci_scope.version_only_patch("__version__ = '1.2.3'\nx = None\n", after) is expected


@pytest.mark.parametrize('paths, expected', [(['README.md', 'csubst/__init__.py'], False),
                                           (['csubst/omega.py'], True), (None, True)])
def test_scope_outputs_preserve_periodic_and_unknown_coverage(tmp_path, monkeypatch, paths, expected):
    import json
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'csubst').mkdir()
    (tmp_path / 'csubst/__init__.py').write_text("__version__ = '1.2.4'\n")
    event = tmp_path / 'event.json'
    event.write_text(json.dumps({'before': 'a' * 40}))
    output = tmp_path / 'output.txt'
    monkeypatch.setenv('GITHUB_EVENT_PATH', str(event))
    monkeypatch.setenv('GITHUB_EVENT_NAME', 'push')
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setattr(ci_scope, 'changed_paths', lambda *args: paths)
    monkeypatch.setattr(ci_scope.subprocess, 'run', lambda *args, **kwargs:
                        SimpleNamespace(returncode=0, stdout="__version__ = '1.2.3'\n"))
    ci_scope.main()
    assert 'numerical=' + str(expected).lower() in output.read_text().splitlines()


def test_wheel_guard_rejects_source_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'prefix', str(tmp_path / 'venv'))
    monkeypatch.setitem(sys.modules, 'csubst', SimpleNamespace(__file__=str(tmp_path / 'checkout/csubst/__init__.py')))
    with pytest.raises(RuntimeError, match='Expected csubst inside'):
        installed_package.require_installed_package()


@pytest.mark.parametrize('corruption', ['missing', 'python_fallback', 'external_binary'])
def test_wheel_guard_requires_every_installed_binary(tmp_path, monkeypatch, corruption):
    prefix = tmp_path / 'venv'
    package = prefix / 'lib/site-packages/csubst'
    monkeypatch.setattr(sys, 'prefix', str(prefix))
    monkeypatch.setitem(sys.modules, 'csubst', SimpleNamespace(__file__=str(package / '__init__.py')))
    for name in installed_package.EXTENSIONS:
        path = package / (name + EXTENSION_SUFFIXES[0])
        monkeypatch.setitem(sys.modules, 'csubst.' + name, SimpleNamespace(__file__=str(path)))
    target = 'csubst.substitution_cy'
    assert installed_package.require_installed_package() == package.parent
    if corruption == 'missing':
        monkeypatch.setitem(sys.modules, target, None)
    else:
        path = (package / 'substitution_cy.py' if corruption == 'python_fallback'
                else tmp_path / ('substitution_cy' + EXTENSION_SUFFIXES[0]))
        monkeypatch.setitem(sys.modules, target, SimpleNamespace(__file__=str(path)))
    with pytest.raises((RuntimeError, ModuleNotFoundError)):
        installed_package.require_installed_package()


def test_installed_cli_subprocess_cannot_inherit_source_override(monkeypatch, tmp_path):
    monkeypatch.setenv('PYTHONPATH', str(tmp_path / 'checkout'))
    monkeypatch.setenv('CSUBST_STRICT_EXTENSIONS', '1')
    env = installed_package.package_subprocess_env(tmp_path, installed=True)
    assert 'PYTHONPATH' not in env
    assert env['CSUBST_STRICT_EXTENSIONS'] == '1'
    monkeypatch.setenv('CSUBST_TEST_INSTALLED', '1')
    monkeypatch.setattr(cli_runner.subprocess, 'run', lambda *a, **k: k['env'])
    cli_env = cli_runner.run_csubst(['--version'], tmp_path)
    assert 'PYTHONPATH' not in cli_env
    assert cli_env['CSUBST_STRICT_EXTENSIONS'] == '1'
