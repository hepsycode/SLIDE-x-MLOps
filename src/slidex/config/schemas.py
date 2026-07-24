"""Domain schemas and enums for SLIDE-x MLOps."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ISA(str, Enum):
    """Supported Instruction Set Architectures."""
    ARM = "arm"
    ATMEGA = "atmega"
    LEON3 = "leon3"
    RISCV = "riscv"
    THUMB = "thumb"
    ARTIX7 = "artix7"


class TargetType(str, Enum):
    """Prediction target types (multi-target support)."""
    CLOCK_CYCLES = "clock_cycles"
    EXECUTION_TIME = "execution_time"
    POWER = "power"
    AREA = "area"


class ModelType(str, Enum):
    """Supported model types."""
    RANDOM_FOREST = "random_forest"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    LINEAR_REGRESSION = "linear_regression"
    SVR = "svr"
    KNN = "knn"
    GRADIENT_BOOSTING = "gradient_boosting"
    NEURAL_NETWORK = "neural_network"


class SplitType(str, Enum):
    """Data split types."""
    TRAIN = "train"
    VALIDATION = "val"
    TEST = "test"


class DatasetMetadata(BaseModel):
    """Metadata for a dataset split."""
    isa: ISA
    version: str
    split_type: SplitType
    row_count: int
    minio_path: str
    hash_sha256: Optional[str] = None


class FeatureMetadata(BaseModel):
    """Metadata for a feature."""
    name: str
    isa: ISA
    importance_score: Optional[float] = None
    selected: bool = False
    category: str = "sw"  # sw or hw


class ExperimentConfig(BaseModel):
    """Configuration for a training experiment."""
    isa: ISA
    model_type: ModelType
    targets: list[TargetType] = Field(default_factory=lambda: [TargetType.CLOCK_CYCLES])
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42
    hyperparameters: dict = Field(default_factory=dict)


class TrainingResult(BaseModel):
    """Result of a training run."""
    isa: ISA
    model_type: ModelType
    mlflow_run_id: str
    metrics: dict[str, float]
    model_version: Optional[int] = None
