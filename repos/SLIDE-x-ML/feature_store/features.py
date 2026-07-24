"""Feast feature view definitions for SLIDE-x-ML."""

from datetime import timedelta

from feast import FeatureView, Field, FileSource
from feast.types import Float64, Int64, String

from feature_store.entities import benchmark_sample

# Data sources - parquet files from MinIO
halstead_source = FileSource(
    name="halstead_features",
    path="s3://slidex/features/{isa}/latest/halstead.parquet",
    timestamp_field="event_timestamp",
)

structure_source = FileSource(
    name="structure_features",
    path="s3://slidex/features/{isa}/latest/structure.parquet",
    timestamp_field="event_timestamp",
)

derived_source = FileSource(
    name="derived_features",
    path="s3://slidex/features/{isa}/latest/derived.parquet",
    timestamp_field="event_timestamp",
)


# Halstead metrics feature view
halstead_features = FeatureView(
    name="halstead_metrics",
    entities=[benchmark_sample],
    ttl=timedelta(days=90),
    schema=[
        Field(name="Total_Operators", dtype=Int64),
        Field(name="Total_Operands", dtype=Int64),
        Field(name="Distinct_Operators", dtype=Int64),
        Field(name="Distinct_Operands", dtype=Int64),
        Field(name="Vocabulary", dtype=Int64),
        Field(name="Program_Length", dtype=Int64),
        Field(name="Volume", dtype=Float64),
        Field(name="Difficulty", dtype=Float64),
        Field(name="Effort", dtype=Float64),
        Field(name="Program_Level", dtype=Float64),
        Field(name="Time_To_Program", dtype=Float64),
        Field(name="Delivered_Bugs", dtype=Float64),
    ],
    online=True,
    source=halstead_source,
    tags={"category": "halstead", "stability": "stable"},
)


# Structure metrics feature view
structure_features = FeatureView(
    name="structure_metrics",
    entities=[benchmark_sample],
    ttl=timedelta(days=90),
    schema=[
        Field(name="Sloc", dtype=Int64),
        Field(name="Cyclomatic_Complexity", dtype=Int64),
        Field(name="Decision_Point", dtype=Int64),
        Field(name="Global_Variables", dtype=Int64),
        Field(name="Function_Calls", dtype=Int64),
        Field(name="Pointer_Dereferencing", dtype=Int64),
        Field(name="Max_Nesting_Level", dtype=Int64),
        Field(name="GoTo", dtype=Int64),
        Field(name="Declarators", dtype=Int64),
        Field(name="Modifiers", dtype=Int64),
        Field(name="Array_Declarators", dtype=Int64),
        Field(name="Ptr_Declarators", dtype=Int64),
    ],
    online=True,
    source=structure_source,
    tags={"category": "structure", "stability": "stable"},
)


# Derived features view
derived_features = FeatureView(
    name="derived_metrics",
    entities=[benchmark_sample],
    ttl=timedelta(days=90),
    schema=[
        Field(name="operator_ratio", dtype=Float64),
        Field(name="complexity_density", dtype=Float64),
        Field(name="decision_density", dtype=Float64),
        Field(name="function_call_density", dtype=Float64),
        Field(name="pointer_density", dtype=Float64),
        Field(name="global_var_ratio", dtype=Float64),
        Field(name="total_arithmetic_ops", dtype=Int64),
        Field(name="total_comparison_ops", dtype=Int64),
        Field(name="total_logical_ops", dtype=Int64),
        Field(name="total_loops", dtype=Int64),
        Field(name="total_conditionals", dtype=Int64),
        Field(name="nesting_complexity", dtype=Float64),
    ],
    online=True,
    source=derived_source,
    tags={"category": "derived", "stability": "computed"},
)
