"""Pydantic settings for SLIDE-x MLOps."""

from functools import lru_cache
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MinioSettings(BaseSettings):
    """MinIO S3-compatible storage settings."""
    model_config = SettingsConfigDict(env_prefix="MINIO_")

    endpoint: str = "minio:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    secure: bool = False

    # Bucket names
    bucket_raw: str = "raw"
    bucket_cleaned: str = "cleaned"
    bucket_features: str = "features"
    bucket_artifacts: str = "artifacts"
    bucket_reports: str = "reports"


class PostgresSettings(BaseSettings):
    """PostgreSQL settings."""
    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "postgres"
    port: int = 5432
    user: str = "mlops"
    password: str = "mlops"
    database: str = "slidex"

    @property
    def dsn(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    @property
    def async_dsn(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"


class RedisSettings(BaseSettings):
    """Redis settings."""
    model_config = SettingsConfigDict(env_prefix="REDIS_")

    host: str = "redis"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None

    @property
    def url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


class MLflowSettings(BaseSettings):
    """MLflow settings."""
    model_config = SettingsConfigDict(env_prefix="MLFLOW_")

    tracking_uri: str = "http://mlflow:5000"
    s3_endpoint_url: str = "http://minio:9000"
    default_experiment: str = "slidex"
    registered_model_prefix: str = "slidex"

    def get_model_name(self, isa: str) -> str:
        """Get model name for a specific ISA."""
        return f"{self.registered_model_prefix}_{isa}"


class FeastSettings(BaseSettings):
    """Feast feature store settings."""
    model_config = SettingsConfigDict(env_prefix="FEAST_")

    repo_path: str = "/app/src/slidex/features/feast_repo"
    online_store_type: str = "redis"
    offline_store_type: str = "file"


class TrainingSettings(BaseSettings):
    """Training defaults."""
    model_config = SettingsConfigDict(env_prefix="TRAINING_")

    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    cv_folds: int = 5
    n_jobs: int = -1


class APISettings(BaseSettings):
    """API settings."""
    model_config = SettingsConfigDict(env_prefix="API_")

    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class Settings(BaseSettings):
    """Main settings aggregator."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    environment: str = Field(default="development", alias="ENV")
    debug: bool = False
    log_level: str = "INFO"

    # Project info
    project_name: str = "slidex-mlops"
    version: str = "0.2.0"

    # Sub-settings
    minio: MinioSettings = Field(default_factory=MinioSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    feast: FeastSettings = Field(default_factory=FeastSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    api: APISettings = Field(default_factory=APISettings)

    # Paths (for local development fallback)
    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"
    reports_dir: str = "monitoring/reports"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
