PYTHON ?= python
CONFIG ?= configs/config.yaml

.PHONY: help install install-dev download train evaluate test lint smoke clean

help:
	@echo "Available targets:"
	@echo "  install      Install the package in editable mode"
	@echo "  install-dev  Install the package with development tools"
	@echo "  download     Download the SECOM dataset into data/raw"
	@echo "  train        Train the XGBoost model (CONFIG=$(CONFIG))"
	@echo "  evaluate     Evaluate the saved model on the test split"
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
