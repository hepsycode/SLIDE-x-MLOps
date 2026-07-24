"""Feast entity definitions for SLIDE-x."""

from feast import Entity

# Primary entity: benchmark execution
# Represents a unique benchmark run on a specific ISA
benchmark_entity = Entity(
    name="benchmark",
    join_keys=["benchmark_id"],
    description="Unique identifier for a benchmark execution on a specific ISA",
)

# ISA entity for architecture-specific queries
isa_entity = Entity(
    name="isa",
    join_keys=["isa_id"],
    description="Instruction Set Architecture identifier",
)
