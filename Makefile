PYTHON ?= python

.PHONY: help install data test lint validate tables figures provenance clean

help:
	@echo "install     install the package and its optional dependencies"
	@echo "data        clone the benchmark networks at the pinned commit"
	@echo "test        run the test suite"
	@echo "lint        run ruff"
	@echo "validate    check the stored records"
	@echo "tables      rebuild results/tables/generated_tables.tex from the records"
	@echo "figures     rebuild results/figures/ from the records"
	@echo "provenance  record this machine's environment in results/provenance/"

install:
	$(PYTHON) -m pip install -e ".[fast,figures,witness,dev]"

data:
	$(PYTHON) reproduction/tools/fetch_networks.py

test:
	$(PYTHON) tests/run_tests.py

lint:
	ruff check src reproduction tests

validate:
	$(PYTHON) reproduction/tools/validate_results.py --strict

tables:
	$(PYTHON) reproduction/tools/build_tables.py > results/tables/generated_tables.tex

figures:
	$(PYTHON) reproduction/tools/build_figures.py

provenance:
	$(PYTHON) reproduction/tools/record_provenance.py

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf build dist src/*.egg-info
