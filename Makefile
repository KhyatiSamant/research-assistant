ifeq ($(OS),Windows_NT)
	PYTHON := .venv/Scripts/python.exe
else
	PYTHON := .venv/bin/python
endif

.PHONY: test lint run

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests
	$(PYTHON) -m mypy src tests

run:
	$(PYTHON) -m research_assistant --help
