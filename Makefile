PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

.PHONY: setup lock test demo demo-vi ingest compare traces

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --require-hashes -r requirements.lock
	.venv/bin/pip install --no-deps -e .

# Refresh requirements.lock after changing dependencies in pyproject.toml (needs uv)
lock:
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --generate-hashes --upgrade -o requirements.lock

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
