PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup test demo demo-vi ingest compare traces

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

test:
	$(PYTEST) -v

demo:
	$(PYTHON) -m production_rag demo

demo-vi:
	$(PYTHON) -m production_rag demo --lang vi

ingest:
	$(PYTHON) -m production_rag ingest

compare:
	$(PYTHON) -m production_rag compare-rerank

traces:
	$(PYTHON) -m production_rag trace-summary
