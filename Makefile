PY ?= .venv/bin/python

.PHONY: env test experiment figures example

env:
	uv venv -p 3.12 .venv && uv pip install -p $(PY) -e ".[experiments,dev]"

test:
	$(PY) -m pytest

experiment:   ## dev-seed tuning + held-out evaluation, about 2-3 min on 8 cores -> results/
	$(PY) -m scripts.experiment

figures:      ## -> figures/*.svg, results/test_paired_differences.csv
	$(PY) -m scripts.figures

example:      ## 10-step manual episode printed to the terminal
	$(PY) -m scripts.example_run
