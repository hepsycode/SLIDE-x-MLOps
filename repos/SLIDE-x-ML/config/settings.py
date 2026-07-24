"""SLIDE-x-ML Configuration Settings.

Centralized configuration using Pydantic for type safety and validation.
All enums, target definitions, model catalog, and infrastructure settings.
"""

from enum import Enum
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# =============================================================================
# Domain Enums
# =============================================================================


class ISAType(str, Enum):
    """Supported Instruction Set Architectures."""

    ARM = "arm"
    ATMEGA = "atmega"
    LEON3 = "leon3"
    RISCV = "riscv"
    THUMB = "thumb"
    ARTIX7 = "artix7"


class TargetCategory(str, Enum):
    """Target metric categories."""

    SW = "sw"
    HW = "hw"


class TargetType(str, Enum):
    """Prediction target types.

    SW targets: text, data, bss, clockCycles, assemblyInstr
    HW targets: DSP, BRAM, Flip_Flop, Area, min_Slack, Max_Freq,
                Clock_Cycles, Time, Energy
    """

    # Software targets
    TEXT = "text"
    DATA = "data"
    BSS = "bss"
    CLOCK_CYCLES = "clockCycles"
    ASSEMBLY_INSTR = "assemblyInstr"

    # Hardware / FPGA targets
    DSP = "DSP"
    BRAM = "BRAM"
    FLIP_FLOP = "Flip_Flop"
    AREA = "Area"
    MIN_SLACK = "min_Slack"
    MAX_FREQ = "Max_Freq"
    HW_CLOCK_CYCLES = "Clock_Cycles"
    TIME = "Time"
    ENERGY = "Energy"


# Mapping targets to categories
SW_TARGETS = [
    TargetType.TEXT,
    TargetType.DATA,
    TargetType.BSS,
    TargetType.CLOCK_CYCLES,
    TargetType.ASSEMBLY_INSTR,
]

HW_TARGETS = [
    TargetType.DSP,
    TargetType.BRAM,
    TargetType.FLIP_FLOP,
    TargetType.AREA,
    TargetType.MIN_SLACK,
    TargetType.MAX_FREQ,
    TargetType.HW_CLOCK_CYCLES,
    TargetType.TIME,
    TargetType.ENERGY,
]


class ModelCategory(str, Enum):
    """Model family categories."""

    LINEAR = "linear"
    SVM = "svm"
    NEIGHBORS = "neighbors"
    TREE = "tree"
    ENSEMBLE_BAGGING = "ensemble_bagging"
    ENSEMBLE_BOOSTING = "ensemble_boosting"
    ENSEMBLE_STACKING = "ensemble_stacking"
    GAUSSIAN_PROCESS = "gaussian_process"
    NEURAL_NETWORK = "neural_network"
    GLM = "glm"
    BAYESIAN = "bayesian"
    KERNEL = "kernel"


class ModelType(str, Enum):
    """Full catalog of available regression models."""

    # --- Linear Models ---
    LINEAR_REGRESSION = "linear_regression"
    RIDGE = "ridge"
    LASSO = "lasso"
    ELASTIC_NET = "elastic_net"
    BAYESIAN_RIDGE = "bayesian_ridge"
    LARS = "lars"
    HUBER = "huber"
    QUANTILE = "quantile"
    THEIL_SEN = "theil_sen"
    RANSAC = "ransac"
    PASSIVE_AGGRESSIVE = "passive_aggressive"
    SGD = "sgd"
    POLYNOMIAL = "polynomial"

    # --- Support Vector Machines ---
    SVR = "svr"
    LINEAR_SVR = "linear_svr"
    NU_SVR = "nu_svr"

    # --- Nearest Neighbors ---
    KNN = "knn"
    RADIUS_NEIGHBORS = "radius_neighbors"

    # --- Decision Trees ---
    DECISION_TREE = "decision_tree"
    EXTRA_TREE = "extra_tree"

    # --- Ensemble: Bagging ---
    RANDOM_FOREST = "random_forest"
    EXTRA_TREES = "extra_trees"
    BAGGING = "bagging"

    # --- Ensemble: Boosting ---
    GRADIENT_BOOSTING = "gradient_boosting"
    ADABOOST = "adaboost"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
    XGBOOST = "xgboost"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"

    # --- Ensemble: Stacking & Voting ---
    STACKING = "stacking"
    VOTING = "voting"

    # --- Gaussian Processes ---
    GAUSSIAN_PROCESS = "gaussian_process"

    # --- Neural Networks ---
    MLP = "mlp"

    # --- GLM ---
    GAMMA = "gamma"
    POISSON = "poisson"
    TWEEDIE = "tweedie"

    # --- Bayesian ---
    ARD = "ard"

    # --- Kernel Methods ---
    KERNEL_RIDGE = "kernel_ridge"


# Model category mapping
MODEL_CATEGORIES: dict[ModelCategory, list[ModelType]] = {
    ModelCategory.LINEAR: [
        ModelType.LINEAR_REGRESSION,
        ModelType.RIDGE,
        ModelType.LASSO,
        ModelType.ELASTIC_NET,
        ModelType.BAYESIAN_RIDGE,
        ModelType.LARS,
        ModelType.HUBER,
        ModelType.QUANTILE,
        ModelType.THEIL_SEN,
        ModelType.RANSAC,
        ModelType.PASSIVE_AGGRESSIVE,
        ModelType.SGD,
        ModelType.POLYNOMIAL,
    ],
    ModelCategory.SVM: [
        ModelType.SVR,
        ModelType.LINEAR_SVR,
        ModelType.NU_SVR,
    ],
    ModelCategory.NEIGHBORS: [
        ModelType.KNN,
        ModelType.RADIUS_NEIGHBORS,
    ],
    ModelCategory.TREE: [
        ModelType.DECISION_TREE,
        ModelType.EXTRA_TREE,
    ],
    ModelCategory.ENSEMBLE_BAGGING: [
        ModelType.RANDOM_FOREST,
        ModelType.EXTRA_TREES,
        ModelType.BAGGING,
    ],
    ModelCategory.ENSEMBLE_BOOSTING: [
        ModelType.GRADIENT_BOOSTING,
        ModelType.ADABOOST,
        ModelType.HIST_GRADIENT_BOOSTING,
        ModelType.XGBOOST,
        ModelType.LIGHTGBM,
        ModelType.CATBOOST,
    ],
    ModelCategory.ENSEMBLE_STACKING: [
        ModelType.STACKING,
        ModelType.VOTING,
    ],
    ModelCategory.GAUSSIAN_PROCESS: [
        ModelType.GAUSSIAN_PROCESS,
    ],
    ModelCategory.NEURAL_NETWORK: [
        ModelType.MLP,
    ],
    ModelCategory.GLM: [
        ModelType.GAMMA,
        ModelType.POISSON,
        ModelType.TWEEDIE,
    ],
    ModelCategory.BAYESIAN: [
        ModelType.ARD,
    ],
    ModelCategory.KERNEL: [
        ModelType.KERNEL_RIDGE,
    ],
}


# =============================================================================
# Infrastructure Settings
# =============================================================================


class MinIOSettings(BaseSettings):
    """MinIO object storage settings."""

    model_config = SettingsConfigDict(env_prefix="MINIO_")

    endpoint: str = "minio:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    secure: bool = False
    bucket: str = "slidex"


class PostgresSettings(BaseSettings):
    """PostgreSQL database settings."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "postgres"
    port: int = 5432
    user: str = "mlops"
    password: str = "mlops"
    database: str = "slidex"

    @property
    def uri(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


class RedisSettings(BaseSettings):
    """Redis cache settings."""

    model_config = SettingsConfigDict(env_prefix="REDIS_")

    host: str = "redis"
    port: int = 6379
    db: int = 0

    @property
    def uri(self) -> str:
        return f"redis://{self.host}:{self.port}/{self.db}"


class MLflowSettings(BaseSettings):
    """MLflow tracking settings."""

    model_config = SettingsConfigDict(env_prefix="MLFLOW_")

    tracking_uri: str = "http://mlflow:5000"
    s3_endpoint_url: str = "http://minio:9000"
    experiment_name: str = "slidex-ml"


class FeastSettings(BaseSettings):
    """Feast feature store settings."""

    model_config = SettingsConfigDict(env_prefix="FEAST_")

    repo_path: str = "/app/feature_store"
    online_host: str = "feast"
    online_port: int = 6566


class TrainingSettings(BaseSettings):
    """Training configuration settings."""

    model_config = SettingsConfigDict(env_prefix="TRAINING_")

    test_size: float = 0.15
    val_size: float = 0.15
    random_state: int = 42
    cv_folds: int = 5
    n_jobs: int = -1
    importance_threshold: float = 0.01
    pca_variance_threshold: float = 0.95
    pruning_correlation_threshold: float = 0.95


class DataContractSettings(BaseSettings):
    """Data contract and schema settings."""

    # Metadata columns
    metadata_columns: list[str] = Field(
        default=[
            "inputName",
            "DEVICE",
            "BOARD",
            "FUNCTION",
            "DATA_TYPE",
            "OPT_FLAG",
            "MV_SIZE",
        ]
    )

    # Halstead metrics (stable across ISAs)
    halstead_columns: list[str] = Field(
        default=[
            "Total_Operators",
            "Total_Operands",
            "Distinct_Operators",
            "Distinct_Operands",
            "Vocabulary",
            "Program_Length",
            "Volume",
            "Difficulty",
            "Effort",
            "Program_Level",
            "Time_To_Program",
            "Delivered_Bugs",
        ]
    )

    # Code structure metrics (stable)
    structure_columns: list[str] = Field(
        default=[
            "Sloc",
            "Cyclomatic_Complexity",
            "Decision_Point",
            "Global_Variables",
            "Function_Calls",
            "Pointer_Dereferencing",
            "Max_Nesting_Level",
            "GoTo",
            "Declarators",
            "Modifiers",
            "Array_Declarators",
            "Ptr_Declarators",
        ]
    )

    # Software target columns
    sw_target_columns: list[str] = Field(
        default=[
            "text",
            "data",
            "bss",
            "clockCycles",
            "assemblyInstr",
        ]
    )

    # Hardware / FPGA target columns
    hw_target_columns: list[str] = Field(
        default=[
            "DSP",
            "BRAM",
            "Flip_Flop",
            "Area",
            "min_Slack",
            "Max_Freq",
            "Clock_Cycles",
            "Time",
            "Energy",
        ]
    )

    @property
    def all_target_columns(self) -> list[str]:
        return self.sw_target_columns + self.hw_target_columns


class Settings(BaseSettings):
    """Main settings aggregator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    env: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # Sub-settings
    minio: MinIOSettings = Field(default_factory=MinIOSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    feast: FeastSettings = Field(default_factory=FeastSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    data_contract: DataContractSettings = Field(default_factory=DataContractSettings)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# =============================================================================
# Helper Functions for ISA / Target Mapping
# =============================================================================

# ISAs that produce hardware (FPGA) targets
HW_ISAS = {ISAType.ARTIX7}

# ISAs that produce software targets
SW_ISAS = {ISAType.ARM, ISAType.ATMEGA, ISAType.LEON3, ISAType.RISCV, ISAType.THUMB}


def is_hw_isa(isa: ISAType) -> bool:
    """Return True if the ISA produces HW (FPGA) targets."""
    return isa in HW_ISAS


def is_sw_isa(isa: ISAType) -> bool:
    """Return True if the ISA produces SW targets."""
    return isa in SW_ISAS


def get_target_category(isa: ISAType) -> TargetCategory:
    """Return the target category (SW or HW) for a given ISA."""
    return TargetCategory.HW if is_hw_isa(isa) else TargetCategory.SW


def get_targets_for_isa(isa: ISAType) -> list[TargetType]:
    """Return the list of valid prediction targets for a given ISA.

    SW ISAs (arm, atmega, leon3, riscv, thumb) -> SW_TARGETS (5 targets)
    HW ISA  (artix7)                          -> HW_TARGETS (9 targets)
    """
    return HW_TARGETS if is_hw_isa(isa) else SW_TARGETS


def get_all_target_columns() -> list[str]:
    """Return all target column names (SW + HW)."""
    return [t.value for t in SW_TARGETS] + [t.value for t in HW_TARGETS]


def validate_target_for_isa(isa: ISAType, target: TargetType) -> bool:
    """Check if a target is valid for the given ISA."""
    return target in get_targets_for_isa(isa)
