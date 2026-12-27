.PHONY: help setup lint test eda train eval run db-up db-down

PYTHON ?= python
PIP ?= pip

help:
	@echo "setup lint test eda train eval run db-up db-down"

setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PIP) install -e ".[dev]"
	$(PIP) install pre-commit
	pre-commit install

lint:
	ruff check .
	black --check .

test:
	$(PYTHON) -m pytest

eda:
	@echo "EDA pipeline will be added in Phase 1."

train:
	@echo "Training pipeline will be added after dataset verification."

eval:
	@echo "Evaluation pipeline will be added with the first baseline."

run:
	uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

db-up:
	docker compose up -d db

db-down:
	docker compose down
