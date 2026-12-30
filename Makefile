# Governed lending pipeline. Every target runs from the repository root.
PY ?= python3

.PHONY: help install test check evaluate docs dashboard verify report all clean

help:            ## list the targets
	@grep -E '^[a-z]+:.*##' Makefile | sed 's/:.*## /\t/'

install:         ## install the Python dependencies
	$(PY) -m pip install -r requirements.txt

test:            ## run the test suite (about one minute)
	$(PY) -m pytest -q

check:           ## tests with branch coverage of the lendgov package
	$(PY) -m coverage run --branch --source=lendgov -m pytest -q
	$(PY) -m coverage report -m

evaluate:        ## data -> model -> inference, governed vs ungoverned (about three minutes); writes results/
	$(PY) -c "from pathlib import Path; from lendgov.evaluation import run_all; run_all(Path('data_raw'), Path('results'))"

docs:            ## datasheet, model card, inventory, monitoring plan, risk register from results
	$(PY) -m lendgov.documents

dashboard:       ## results/dashboard.html and docs/index.html (GitHub Pages)
	$(PY) -m lendgov.dashboard

verify:          ## re-verify every entry of the full audit log
	$(PY) -m lendgov.verify

report:          ## report figures and tables, then the PDF if LaTeX is installed
	$(PY) report/make_assets.py
	cd report && (latexmk -pdf -interaction=nonstopmode governed_lending_report.tex >/dev/null && echo "report/governed_lending_report.pdf") || echo "LaTeX not available: upload report/ to Overleaf"

all: evaluate docs dashboard verify test report   ## everything, in order

clean:           ## remove LaTeX build files
	cd report && latexmk -C >/dev/null 2>&1 || true
