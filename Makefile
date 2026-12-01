PYTHON ?= python
WIKI_DIR ?=
TYPECHECK_TARGETS = csubst/config_types.py csubst/runtime.py csubst/cli_io.py csubst/sequence_io.py csubst/param.py csubst/omega_statistics.py csubst/omega_null.py csubst/longtail.py csubst/omega_calibration.py csubst/site_tree_plot.py csubst/plotting.py csubst/expected_sparse.py csubst/tsv.py csubst/main_scan.py csubst/main_analyze.py csubst/main_download.py

TYPECHECK_TARGETS += csubst/endpoint.py csubst/endpoint_io.py csubst/endpoint_pair.py csubst/scan_analytic.py csubst/scan_ctmc.py csubst/scan_endpoint.py csubst/fitted_model.py csubst/event_reporting.py
TYPECHECK_TARGETS += csubst/output_safety.py csubst/output_run.py csubst/trait_ctmc.py

.PHONY: test-fast test test-native docs-check lint typecheck package clean

test-fast:
	$(PYTHON) -m pytest -q -n auto --dist worksteal tests/unit tests/cli -m "not slow and not parity and not process"

test:
	$(PYTHON) -m pytest -q -n auto --dist worksteal -m "not process" --ignore=tests/process
	$(PYTHON) -m pytest -q tests/process

test-native:
	CSUBST_STRICT_EXTENSIONS=1 $(PYTHON) -m pytest -q -m native

lint:
	$(PYTHON) -m ruff check csubst tests setup.py .github/scripts
	$(PYTHON) .github/scripts/repository_hygiene_check.py
	$(PYTHON) .github/scripts/documentation_check.py

docs-check:
	$(PYTHON) .github/scripts/documentation_check.py $(if $(WIKI_DIR),--wiki-dir "$(WIKI_DIR)")

typecheck:
	@for target in $(TYPECHECK_TARGETS); do \
		$(PYTHON) -m mypy --follow-imports=skip "$$target" || exit 1; \
	done

package:
	$(PYTHON) -m build
	$(PYTHON) -m twine check dist/csubst-*.tar.gz dist/csubst-*.whl

clean:
	$(PYTHON) -c 'from pathlib import Path; import shutil; [shutil.rmtree(path) for path in (Path("build"), Path("dist")) if path.exists()]'
