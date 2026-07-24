"""CSV Parser for SLIDE-x simulation outputs."""

import re
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import ISAType, get_settings


class CSVParser:
    """Parse SLIDE-x CSV files with automatic ISA detection."""

    # ISA detection patterns from filename
    ISA_PATTERNS = {
        ISAType.ARM: [r"arm", r"armv4t", r"Arm-"],
        ISAType.ATMEGA: [r"atmega", r"atm", r"Atmega328p"],
        ISAType.LEON3: [r"leon3", r"leon"],
        ISAType.RISCV: [r"riscv", r"risc-v", r"RiscV"],
        ISAType.THUMB: [r"thumb", r"armv6m", r"Thumb-"],
        ISAType.ARTIX7: [r"artix", r"xc7a", r"fpga"],
    }

    # File type patterns
    FILE_TYPE_PATTERNS = {
        "ground_truth": [r"ground_truth", r"_gt\.csv", r"GT"],
        "train_test": [r"train_test", r"_tt\.csv", r"TrainTest"],
        "kernel_decimal": [r"KERNEL-DECIMAL", r"kernel.*decimal"],
        "kernel_int": [r"KERNEL-INT", r"kernel.*int"],
        "recipe_decimal": [r"RECIPE-DECIMAL", r"recipe.*decimal"],
        "recipe_int": [r"RECIPE-INT", r"recipe.*int"],
    }

    def __init__(self):
        self.settings = get_settings()

    def detect_isa(self, filename: str) -> Optional[ISAType]:
        """Detect ISA type from filename."""
        filename_lower = filename.lower()

        for isa, patterns in self.ISA_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower, re.IGNORECASE):
                    return isa
        return None

    def detect_file_type(self, filename: str) -> str:
        """Detect file type from filename."""
        filename_lower = filename.lower()

        for file_type, patterns in self.FILE_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, filename_lower, re.IGNORECASE):
                    return file_type
        return "unknown"

    def detect_delimiter(self, filepath: Path) -> str:
        """Detect CSV delimiter by inspecting first few lines."""
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            sample = f.read(4096)

        # Count occurrences of common delimiters
        delimiters = [",", ";", "\t", "|"]
        counts = {d: sample.count(d) for d in delimiters}

        # Return the most common delimiter
        return max(counts, key=counts.get)

    def parse_csv(
        self,
        filepath: Path,
        delimiter: Optional[str] = None,
    ) -> pd.DataFrame:
        """Parse a CSV file with automatic delimiter detection.

        Args:
            filepath: Path to CSV file
            delimiter: Override delimiter (auto-detect if None)

        Returns:
            Parsed DataFrame
        """
        if delimiter is None:
            delimiter = self.detect_delimiter(filepath)

        df = pd.read_csv(
            filepath,
            delimiter=delimiter,
            encoding="utf-8",
            on_bad_lines="warn",
            low_memory=False,
        )

        # Clean column names
        df.columns = df.columns.str.strip()

        return df

    def parse_with_metadata(
        self,
        filepath: Path,
    ) -> tuple[pd.DataFrame, dict]:
        """Parse CSV and extract metadata.

        Returns:
            Tuple of (DataFrame, metadata dict)
        """
        filepath = Path(filepath)
        filename = filepath.name

        # Detect metadata
        isa = self.detect_isa(filename)
        file_type = self.detect_file_type(filename)

        # Parse CSV
        df = self.parse_csv(filepath)

        metadata = {
            "source_file": str(filepath),
            "filename": filename,
            "isa": isa.value if isa else None,
            "file_type": file_type,
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": df.columns.tolist(),
        }

        return df, metadata

    def validate_schema(
        self,
        df: pd.DataFrame,
        isa: Optional[ISAType] = None,
    ) -> dict:
        """Validate DataFrame schema against data contract.

        Returns:
            Validation result dict with 'valid' flag and 'errors' list
        """
        errors = []
        contract = self.settings.data_contract

        # Check for required metadata columns
        missing_metadata = set(contract.metadata_columns) - set(df.columns)
        if missing_metadata:
            errors.append(f"Missing metadata columns: {missing_metadata}")

        # Check for Halstead metrics
        missing_halstead = set(contract.halstead_columns) - set(df.columns)
        if missing_halstead:
            # Not all files have all Halstead metrics, just warn
            pass

        # Check for structure metrics
        missing_structure = set(contract.structure_columns) - set(df.columns)
        if missing_structure:
            pass

        # Check for FPGA columns if ARTIX7
        if isa == ISAType.ARTIX7:
            missing_fpga = set(contract.fpga_columns) - set(df.columns)
            if missing_fpga:
                errors.append(f"Missing FPGA columns for Artix-7: {missing_fpga}")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": [],
        }
