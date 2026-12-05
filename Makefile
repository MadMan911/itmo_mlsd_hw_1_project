.PHONY: install lint format test collect prepare eda notebook baseline hw3-check hw3-plots

install:
	uv sync --group eda --group training --group serving --locked
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run --group eda --group serving mypy src

format:
	uv run ruff check --fix .
	uv run ruff format .

test:
	uv run --group eda --group training --group serving pytest

SNAPSHOT ?= 20261111_itmo_bachelor_reviewed_v2
BASELINE_RUN ?= bm25_dev_v2
RAW_SNAPSHOT ?= 20261111_itmo_bachelor_v1

collect:
	uv run --group eda python scripts/collect_corpus.py --registry data/sources/registry.csv

prepare:
	uv run --group eda python scripts/prepare_corpus.py --snapshot data/raw/$(RAW_SNAPSHOT) --review data/sources/review.csv --output-id $(SNAPSHOT)

eda:
	uv run --group eda python scripts/run_eda.py --snapshot $(SNAPSHOT)

notebook:
	uv run --group eda python scripts/execute_notebook.py

baseline:
	uv run --group eda python scripts/evaluate_bm25.py --snapshot $(SNAPSHOT) --output-id $(BASELINE_RUN)

# Full local experiment: see reports/hw3_models.md for immutable artifact handling.
hw3-check:
	uv run --group eda --group training python -m scripts.hw3_validate
	uv run --group eda --group training --group serving python -m pytest

hw3-plots:
	uv run --group eda python -m scripts.hw3_plots

.PHONY: serve serve-full hw4-prepare hw4-load

serve:
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 uv run --group ml --group serving uvicorn app.api:create_app --factory --host 127.0.0.1 --port 18740 --workers 1 --no-access-log

serve-full:
	UNIASSIST_PROFILE=full $(MAKE) serve

hw4-prepare:
	uv run --group serving python -m scripts.hw4_prepare

hw4-load:
	uv run --group eda --group serving python -m scripts.hw4_load --run-id $(RUN_ID)

.PHONY: hw4-plots
PLOT_RUN_ID ?= m2_full_v1
hw4-plots:
	uv run --group eda python -m scripts.hw4_analyze --run-id $(PLOT_RUN_ID)
