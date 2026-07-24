"""Data Splitter for SLIDE-x-ML feature engineering service."""

import hashlib
import logging
from datetime import datetime
from typing import Optional

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from config.settings import ISAType, get_settings

logger = logging.getLogger(__name__)


class DataSplitter:
    """Split datasets for training, validation, and testing."""

    def __init__(self):
        self.settings = get_settings()

    def stratified_split(
        self,
        df: pd.DataFrame,
        stratify_column: str = "FUNCTION",
        test_size: Optional[float] = None,
        val_size: Optional[float] = None,
        random_state: Optional[int] = None,
    ) -> dict[str, pd.DataFrame]:
        """Perform stratified train/val/test split.

        Args:
            df: Input DataFrame
            stratify_column: Column to stratify by
            test_size: Test set proportion (default from settings)
            val_size: Validation set proportion (default from settings)
            random_state: Random seed (default from settings)

        Returns:
            Dict with 'train', 'val', 'test' DataFrames
        """
        test_size = test_size or self.settings.training.test_size
        val_size = val_size or self.settings.training.val_size
        random_state = random_state or self.settings.training.random_state

        # Get stratification column
        if stratify_column in df.columns:
            stratify = df[stratify_column]
        else:
            stratify = None
            logger.warning(
                f"Stratify column '{stratify_column}' not found, using random split"
            )

        # First split: train+val vs test
        train_val, test = train_test_split(
            df,
            test_size=test_size,
            stratify=stratify,
            random_state=random_state,
        )

        # Second split: train vs val
        val_adjusted = val_size / (1 - test_size)

        if stratify_column in train_val.columns:
            stratify_train_val = train_val[stratify_column]
        else:
            stratify_train_val = None

        train, val = train_test_split(
            train_val,
            test_size=val_adjusted,
            stratify=stratify_train_val,
            random_state=random_state,
        )

        logger.info(
            f"Split complete: train={len(train)}, val={len(val)}, test={len(test)}"
        )

        return {
            "train": train.reset_index(drop=True),
            "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True),
        }

    def create_cv_folds(
        self,
        df: pd.DataFrame,
        n_folds: Optional[int] = None,
        stratify_column: str = "FUNCTION",
        random_state: Optional[int] = None,
    ) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        """Create cross-validation folds.

        Args:
            df: Input DataFrame
            n_folds: Number of folds (default from settings)
            stratify_column: Column to stratify by
            random_state: Random seed (default from settings)

        Returns:
            List of (train, val) DataFrame tuples
        """
        n_folds = n_folds or self.settings.training.cv_folds
        random_state = random_state or self.settings.training.random_state

        # Get stratification column
        if stratify_column in df.columns:
            stratify = df[stratify_column]
        else:
            stratify = pd.Series([0] * len(df))
            logger.warning(
                f"Stratify column '{stratify_column}' not found, using uniform strata"
            )

        skf = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=random_state,
        )

        folds = []
        for train_idx, val_idx in skf.split(df, stratify):
            train_fold = df.iloc[train_idx].reset_index(drop=True)
            val_fold = df.iloc[val_idx].reset_index(drop=True)
            folds.append((train_fold, val_fold))

        logger.info(f"Created {n_folds} cross-validation folds")
        return folds

    def compute_split_hash(self, splits: dict[str, pd.DataFrame]) -> str:
        """Compute hash of split for reproducibility tracking.

        Args:
            splits: Dict with train/val/test DataFrames

        Returns:
            SHA256 hash string
        """
        content = ""
        for name, df in sorted(splits.items()):
            content += f"{name}:{len(df)}:{df.index.tolist()}"

        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def create_split_metadata(
        self,
        splits: dict[str, pd.DataFrame],
        isa: Optional[ISAType] = None,
        version: Optional[str] = None,
        stratify_column: str = "FUNCTION",
    ) -> dict:
        """Create metadata for split.

        Args:
            splits: Dict with train/val/test DataFrames
            isa: ISA type
            version: Dataset version
            stratify_column: Column used for stratification

        Returns:
            Split metadata dict
        """
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "isa": isa.value if isa else None,
            "version": version,
            "split_hash": self.compute_split_hash(splits),
            "stratify_column": stratify_column,
            "sizes": {name: len(df) for name, df in splits.items()},
            "proportions": {
                name: round(len(df) / sum(len(d) for d in splits.values()), 3)
                for name, df in splits.items()
            },
            "random_state": self.settings.training.random_state,
            "columns": {name: list(df.columns) for name, df in splits.items()},
        }

    def split_and_save(
        self,
        df: pd.DataFrame,
        isa: ISAType,
        version: str,
        stratify_column: str = "FUNCTION",
    ) -> dict:
        """Split data and prepare for storage.

        Args:
            df: Input DataFrame
            isa: ISA type
            version: Dataset version
            stratify_column: Column to stratify by

        Returns:
            Dict with splits and metadata
        """
        # Perform split
        splits = self.stratified_split(df, stratify_column=stratify_column)

        # Create metadata
        metadata = self.create_split_metadata(
            splits,
            isa=isa,
            version=version,
            stratify_column=stratify_column,
        )

        return {
            "splits": splits,
            "metadata": metadata,
        }
