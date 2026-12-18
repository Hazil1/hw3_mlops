SHELL := /bin/bash

CONFIG ?= baseline
CONCURRENCY ?= 4
REPEATS ?= 2
SPLIT ?= eval

TEST_ENV := -e TEST_DATABASE_URL=postgresql+psycopg://nimbus:nimbus@postgres:5432/nimbus_test \
            -e QDRANT_COLLECTION_PREFIX=test_ \
            -e LLM_PROVIDER=fake \
            -e AGENT_CONFIG=configs/baseline.yaml
TEST_CMD := docker compose run --rm $(TEST_ENV) app pytest -q

.PHONY: up health seed test eval load switch down clean preflight traces demo-doc metrics

up:
	@test -f .env || cp .env.example .env
	docker compose up -d --build
	@echo "Окружение запущено. Проверьте: make health"

health:
	@curl -sS http://localhost:8000/health | python3 -m json.tool

seed:
	docker compose up -d postgres qdrant
	docker compose run --rm --no-deps app python -m app.seed

test:
	docker compose up -d postgres qdrant
	docker compose build app
	$(TEST_CMD)

eval:
	./scripts/switch_config.sh $(CONFIG)
	docker compose exec -T app python -m app.eval_runner --config $(CONFIG) --split $(SPLIT) --repeats $(REPEATS)

load:
	./scripts/switch_config.sh $(CONFIG)
	docker compose exec -T app python -m app.load_runner --config $(CONFIG) --concurrency $(CONCURRENCY)

switch:
	./scripts/switch_config.sh $(CONFIG)
	@curl -sS http://localhost:8000/health | python3 -m json.tool

preflight:
	@mkdir -p artifacts
	docker compose up -d postgres qdrant
	docker compose build app
	$(TEST_CMD) tests/test_app.py
	@printf '{"status":"passed","checked_at":"%s","command":"pytest tests/test_app.py"}\n' "$$(date -u +%Y-%m-%dT%H:%M:%SZ)" > artifacts/preflight.json
	@cat artifacts/preflight.json

traces:
	docker compose exec -T app python -m app.cli export-traces --out artifacts/traces

metrics:
	docker compose exec -T app python -m app.cli metrics --out artifacts/metrics.json

demo-doc:
	docker compose exec -T app python -m app.cli demo-doc

down:
	docker compose down

clean:
	docker compose down -v
	rm -rf artifacts/*
	touch artifacts/.gitkeep
	@echo "Удалены только volume и артефакты этого учебного проекта."
