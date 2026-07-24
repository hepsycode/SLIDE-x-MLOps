.PHONY: help build up down logs clean dev test lint format

# Default target
help:
	@echo "SLIDE-x MLOps - Available commands:"
	@echo ""
	@echo "  Infrastructure:"
	@echo "    make build      - Build all Docker images"
	@echo "    make up         - Start all services"
	@echo "    make down       - Stop all services"
	@echo "    make restart    - Restart all services"
	@echo "    make logs       - Show service logs"
	@echo "    make clean      - Remove volumes and containers"
	@echo ""
	@echo "  Development:"
	@echo "    make dev        - Start development environment"
	@echo "    make test       - Run tests"
	@echo "    make lint       - Run linters"
	@echo "    make format     - Format code"
	@echo ""
	@echo "  Pipeline:"
	@echo "    make ingest     - Run data ingestion"
	@echo "    make train      - Train model (default: arm)"
	@echo "    make pipeline   - Run full pipeline"

# =============================================================================
# Infrastructure
# =============================================================================

build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

restart: down up

logs:
	docker-compose logs -f

logs-api:
	docker-compose logs -f api

logs-airflow:
	docker-compose logs -f airflow

clean:
	docker-compose down -v --remove-orphans
	docker system prune -f

# =============================================================================
# Development
# =============================================================================

dev:
	docker-compose up -d postgres minio redis mlflow
	@echo "Development services started:"
	@echo "  - PostgreSQL: localhost:5432"
	@echo "  - MinIO: localhost:9000 (console: localhost:9001)"
	@echo "  - Redis: localhost:6379"
	@echo "  - MLflow: localhost:5000"

test:
	docker-compose run --rm worker pytest /app/src/tests -v

lint:
	docker-compose run --rm worker ruff check /app/src

format:
	docker-compose run --rm worker black /app/src

# =============================================================================
# CLI Commands
# =============================================================================

cli:
	docker-compose run --rm worker python -m slidex.cli.main $(CMD)

ingest:
	docker-compose run --rm worker python -m slidex.cli.main ingest \
		--source /app/data/raw/latest

train:
	docker-compose run --rm worker python -m slidex.cli.main train \
		--isa $(or $(ISA),arm) \
		--version $(or $(VERSION),latest) \
		--model $(or $(MODEL),random_forest)

promote:
	docker-compose run --rm worker python -m slidex.cli.main promote \
		--isa $(or $(ISA),arm) \
		--stage $(or $(STAGE),staging)

pipeline:
	docker-compose run --rm worker python -m slidex.cli.main run-pipeline \
		--isa $(or $(ISA),arm) \
		--source /app/data/raw/latest

# =============================================================================
# SLIDE-x-ML Commands
# =============================================================================

slidex-ml:
	docker-compose run --rm slidex-ml slidex-ml $(CMD)

slidex-ml-ingest:
	docker-compose run --rm slidex-ml slidex-ml ingest /app/data/raw \
		$(if $(ISA),--isa $(ISA),)

slidex-ml-train:
	docker-compose run --rm slidex-ml slidex-ml train $(or $(ISA),arm) \
		--target $(or $(TARGET),clockCycles)

slidex-ml-evaluate:
	docker-compose run --rm slidex-ml slidex-ml evaluate $(or $(ISA),arm) \
		--target $(or $(TARGET),clockCycles)

slidex-ml-pipeline:
	docker-compose run --rm slidex-ml slidex-ml run-pipeline $(or $(ISA),arm) \
		/app/data/raw --target $(or $(TARGET),clockCycles)

slidex-ml-list:
	docker-compose run --rm slidex-ml slidex-ml list-models

# =============================================================================
# SLIDE-x Simulation
# =============================================================================

simulate:
	docker-compose --profile pipeline up slidex-ingestion

# =============================================================================
# Service URLs
# =============================================================================

urls:
	@echo "Service URLs:"
	@echo "  - API:         http://localhost:8000"
	@echo "  - API Docs:    http://localhost:8000/docs"
	@echo "  - Airflow:     http://localhost:8081 (airflow/airflow)"
	@echo "  - MLflow:      http://localhost:5000"
	@echo "  - MinIO:       http://localhost:9001 (minioadmin/minioadmin)"
	@echo "  - Feast:       http://localhost:6566"

# =============================================================================
# Database
# =============================================================================

db-shell:
	docker-compose exec postgres psql -U mlops -d slidex

db-migrate:
	docker-compose exec postgres psql -U mlops -d slidex -f /docker-entrypoint-initdb.d/03-tables.sql

# =============================================================================
# Health Checks
# =============================================================================

health:
	@echo "Checking service health..."
	@curl -s http://localhost:8000/health | python -m json.tool || echo "API: DOWN"
	@curl -s http://localhost:5000/health | python -m json.tool || echo "MLflow: DOWN"
	@docker-compose exec redis redis-cli ping || echo "Redis: DOWN"
