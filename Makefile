.PHONY: setup data index train build api ui test eval examples all

setup:            ## install deps (Python 3.12 venv via uv)
	uv sync

data:             ## generate synthetic dataset (seeded, reproducible)
	uv run python -m data.generate.gen_synthetic

index:            ## load DB + build BM25/dense indexes
	uv run python -m app.retrieval.index_build

train:            ## train + calibrate classifier
	uv run python -m app.classifier.train

build: data index train

api:
	uv run uvicorn app.api.main:app --reload --port 8000

ui:
	uv run streamlit run ui/streamlit_app.py

test:
	uv run pytest

eval:
	uv run python -m eval.report

examples:
	uv run python -m eval.make_examples

all: setup build test
