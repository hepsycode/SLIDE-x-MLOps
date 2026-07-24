param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Target,

    [string]$CMD,
    [string]$ISA = "arm",
    [string]$VERSION = "latest",
    [string]$MODEL = "random_forest",
    [string]$STAGE = "staging",
    [string]$TARGET_METRIC = "",  # Empty = all targets
    [string]$TRAIN_PROFILE = "quick"
)

function Help {
    Write-Host "SLIDE-x MLOps - Available commands"
    Write-Host ""
    Write-Host "Infrastructure:"
    Write-Host "  build        - Build all Docker images"
    Write-Host "  up           - Start all services"
    Write-Host "  down         - Stop all services"
    Write-Host "  restart      - Restart all services"
    Write-Host "  logs         - Show service logs"
    Write-Host "  clean        - Remove volumes and containers"
    Write-Host ""
    Write-Host "Development:"
    Write-Host "  dev          - Start development environment"
    Write-Host "  test         - Run tests"
    Write-Host "  lint         - Run linters"
    Write-Host "  format       - Format code"
    Write-Host ""
    Write-Host "Pipeline:"
    Write-Host "  ingest       - Run data ingestion"
    Write-Host "  train        - Train model"
    Write-Host "  promote      - Promote model"
    Write-Host "  pipeline     - Run full pipeline"
}

switch ($Target) {

    # =============================================================================
    # Infrastructure
    # =============================================================================

    "help"     { Help }
    "build"    { docker-compose build }
    "up"       { docker-compose up -d }
    "down"     { docker-compose down }
    "restart"  {
        docker-compose down
        docker-compose up -d
    }
    "logs"     { docker-compose logs -f }
    "logs-api" { docker-compose logs -f api }
    "logs-airflow" { docker-compose logs -f airflow }
    "clean" {
        docker-compose down -v --remove-orphans
        docker system prune -f
    }

    # =============================================================================
    # Development
    # =============================================================================

    "dev" {
        docker-compose up -d postgres minio redis mlflow
    }

    "test" {
        docker-compose run --rm worker pytest /app/src/tests -v
    }

    "lint" {
        docker-compose run --rm worker ruff check /app/src
    }

    "format" {
        docker-compose run --rm worker black /app/src
    }

    # =============================================================================
    # CLI Commands
    # =============================================================================

    "cli" {
        if (-not $CMD) {
            Write-Error "CMD is required. Example: .\commands.ps1 cli -CMD ingest"
            exit 1
        }
        docker-compose run --rm worker python -m slidex.cli.main $CMD
    }

    "ingest" {
        docker-compose run --rm worker python -m slidex.cli.main ingest `
            --source /app/data/raw/latest
    }

    "train" {
        docker-compose run --rm worker python -m slidex.cli.main train `
            --isa $ISA `
            --version $VERSION `
            --model $MODEL
    }

    "promote" {
        docker-compose run --rm worker python -m slidex.cli.main promote `
            --isa $ISA `
            --stage $STAGE
    }

    "pipeline" {
        docker-compose run --rm worker python -m slidex.cli.main run-pipeline `
            --isa $ISA `
            --source /app/data/raw/latest
    }

    # =============================================================================
    # SLIDE-x-ML
    # =============================================================================

    "slidex-ml" {
        if (-not $CMD) {
            Write-Error "CMD is required. Example: .\commands.ps1 slidex-ml -CMD list-models"
            exit 1
        }
        docker-compose run --rm slidex-ml slidex-ml $CMD
    }

    "slidex-ml-ingest" {
        docker-compose run --rm slidex-ml slidex-ml ingest /app/data/raw `
            --isa $ISA
    }

    "slidex-ml-train" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml train $ISA --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml train $ISA
        }
    }

    "slidex-ml-evaluate" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml evaluate $ISA --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml evaluate $ISA
        }
    }

    "slidex-ml-pipeline" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA `
                --profile $TRAIN_PROFILE --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA `
                --profile $TRAIN_PROFILE
        }
    }

    # Profile shortcuts (3-38 models)
    "slidex-ml-pipeline-quick" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile quick --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile quick
        }
    }
    "slidex-ml-pipeline-linear" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile linear --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile linear
        }
    }
    "slidex-ml-pipeline-boosting" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile boosting --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile boosting
        }
    }
    "slidex-ml-pipeline-ensemble" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile ensemble --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile ensemble
        }
    }
    "slidex-ml-pipeline-all" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile all --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile all
        }
    }
    "slidex-ml-pipeline-full" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile full --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile full
        }
    }
    "slidex-ml-pipeline-full-light" {
        if ($TARGET_METRIC) {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile full_light --target $TARGET_METRIC
        } else {
            docker-compose run --rm slidex-ml slidex-ml full-pipeline $ISA --profile full_light
        }
    }

    "slidex-ml-list" {
        docker-compose run --rm slidex-ml slidex-ml list-models
    }

    # =============================================================================
    # Simulation
    # =============================================================================

    "simulate" {
        docker-compose --profile pipeline up slidex-ingestion
    }

    # =============================================================================
    # Database
    # =============================================================================

    "db-shell" {
        docker-compose exec postgres psql -U mlops -d slidex
    }

    "db-migrate" {
        docker-compose exec postgres psql -U mlops -d slidex `
            -f /docker-entrypoint-initdb.d/03-tables.sql
    }

    # =============================================================================
    # Health
    # =============================================================================

    "health" {
        Write-Host "Checking service health..."
        curl http://localhost:8000/health
        curl http://localhost:5000/health
        docker-compose exec redis redis-cli ping
    }

    default {
        Write-Error "Unknown target '$Target'"
        Help
        exit 1
    }
}