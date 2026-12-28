.PHONY: install test lint demo eval serve

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

demo:
	python -m paperlens.cli ingest --corpus data/sample
	python -m paperlens.cli ask "How do point clicks correct 3D segmentation mistakes?"
	python -m paperlens.cli ask "What is the best recipe for sourdough bread?"
	python -m paperlens.cli compare interactive-3d-medical-segmentation pet-lesion-segmentation

eval:
	python -m paperlens.cli eval --corpus data/sample --queries data/eval_queries.json --out results/benchmark.json

serve:
	python -m paperlens.cli serve --corpus data/sample
