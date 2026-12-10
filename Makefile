.PHONY: install seed run test evals lint docker clean all

PY ?= python3

install:
	$(PY) -m pip install -r requirements.txt

seed:
	$(PY) scripts/seed_db.py

run: seed
	PYTHONPATH=src $(PY) -m uvicorn care_navigator.api:app --reload --port 8000

test:
	PYTHONPATH=src:evals $(PY) -m pytest tests/ -q

evals: seed
	$(PY) evals/run_evals.py --json evals/results.json

lint:
	$(PY) -m ruff check src/ evals/ tests/ scripts/

docker:
	docker compose up --build

clean:
	rm -rf data/providers.db data/embeddings .pytest_cache **/__pycache__

all: lint test evals
