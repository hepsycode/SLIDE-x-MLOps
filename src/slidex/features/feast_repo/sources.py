"""Feast data source definitions for SLIDE-x."""

from feast import FileSource

# Software features source (from feature engineering pipeline)
sw_features_source = FileSource(
    name="slidex_sw_features_source",
    path="s3://features/{isa}/sw_features.parquet",
    timestamp_field="event_timestamp",
    description="Software-level features extracted from benchmarks",
)

# Hardware features source (architecture characteristics)
hw_features_source = FileSource(
    name="slidex_hw_features_source",
    path="s3://features/{isa}/hw_features.parquet",
    timestamp_field="event_timestamp",
    description="Hardware-level features for each ISA",
)

# Target values source
targets_source = FileSource(
    name="slidex_targets_source",
    path="s3://features/{isa}/targets.parquet",
    timestamp_field="event_timestamp",
    description="Target values (clock cycles, execution time, power, area)",
)
