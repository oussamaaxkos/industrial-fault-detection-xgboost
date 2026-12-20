PYTHON ?= python
CONFIG ?= configs/config.yaml

.PHONY: help install install-dev download train evaluate compare experiments diagnostics test lint smoke clean

help:
	@echo "Available targets:"
	@echo "  install      Install the package in editable mode"
	@echo "  install-dev  Install the package with development tools"
	@echo "  download     Download the SECOM dataset into data/raw"
	@echo "  train        Train the XGBoost model (CONFIG=$(CONFIG))"
	@echo "  evaluate     Evaluate the saved model on the test split"
	@echo "  compare      Compare the model types with the rolling-origin evaluation"
	@echo "  experiments  Compare the pipeline variants (selection, drift filter) and models"
	@echo "  diagnostics  Run the stratified-split and no-selection experiments (no tuning)"
	@echo "  test         Run the unit and integration tests"
	@echo "  lint         Run ruff static analysis"
	@echo "  smoke        End-to-end run on a small synthetic dataset"
	@echo "  clean        Remove caches and build artifacts"

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

download:
	$(PYTHON) scripts/download_data.py --config $(CONFIG)

train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

evaluate:
	$(PYTHON) scripts/evaluate.py --config $(CONFIG)

compare:
	$(PYTHON) scripts/compare_models.py --config $(CONFIG)

experiments:
	$(PYTHON) scripts/run_experiments.py

diagnostics:
	$(PYTHON) scripts/train.py --config configs/secom_stratified.yaml --no-tuning
	$(PYTHON) scripts/train.py --config configs/secom_no_selection.yaml --no-tuning

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src scripts tests

smoke:
	$(PYTHON) scripts/generate_synthetic.py --output data/raw/synthetic_process.csv
	$(PYTHON) scripts/train.py --config configs/synthetic.yaml

clean:
	rm -rf build dist .pytest_cache .ruff_cache src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
