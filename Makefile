PYTHON ?= python

.PHONY: help install clean format lint test test-full train docs

help:  ## Show help
	@grep -E '^[.a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-16s %s\n", $$1, $$2}'

install: ## Install the project and development dependencies
	$(PYTHON) -m pip install -e '.[dev,search]'

clean: ## Remove only project caches and build artifacts
	rm -rf -- build dist .pytest_cache .ruff_cache .coverage
	find source configs tests -type d -name __pycache__ -prune -exec rm -rf -- {} +

format: ## Run pre-commit hooks
	pre-commit run -a

lint: ## Check Python style
	ruff check source configs tests
	ruff format --check source configs tests

docs: ## Check the bilingual training reference against the presets
	$(PYTHON) -m pytest -q tests/test_configs.py::test_training_reference_covers_presets_in_both_readmes

test: ## Run fast tests
	$(PYTHON) -m pytest -m 'not slow'

test-full: ## Run all tests
	$(PYTHON) -m pytest

train: ## Train using an existing CSV
	$(PYTHON) -m source.train
