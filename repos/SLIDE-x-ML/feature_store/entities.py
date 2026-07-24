"""Feast entity definitions for SLIDE-x-ML."""

from feast import Entity

# Primary entity: benchmark sample
benchmark_sample = Entity(
    name="benchmark_sample",
    join_keys=["sample_id"],
    description="A single SLIDE-x benchmark sample identified by inputName + ISA",
)

# ISA entity for grouping
isa_entity = Entity(
    name="isa",
    join_keys=["isa_type"],
    description="Instruction Set Architecture type",
)

# Function entity for stratification
function_entity = Entity(
    name="function",
    join_keys=["function_name"],
    description="Benchmark function type (KERNEL, RECIPE)",
)
