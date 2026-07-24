"""Feast feature view definitions for SLIDE-x.

Feature views define the schema and source for features that can be
served online or retrieved offline for training.
"""

from datetime import timedelta

from feast import FeatureView, Field
from feast.types import Float32, Float64, Int64, String

from .entities import benchmark_entity
from .sources import sw_features_source, hw_features_source, targets_source


# =============================================================================
# Software Features View
# Features extracted from benchmark code analysis
# =============================================================================

slidex_sw_features = FeatureView(
    name="slidex_sw_features",
    entities=[benchmark_entity],
    ttl=timedelta(days=365),  # Features don't change frequently
    schema=[
        # Instruction-level features
        Field(name="num_instructions", dtype=Int64,
              description="Total number of instructions"),
        Field(name="num_basic_blocks", dtype=Int64,
              description="Number of basic blocks in CFG"),
        Field(name="num_functions", dtype=Int64,
              description="Number of functions"),

        # Control flow features
        Field(name="cyclomatic_complexity", dtype=Float32,
              description="McCabe cyclomatic complexity"),
        Field(name="loop_depth_max", dtype=Int64,
              description="Maximum loop nesting depth"),
        Field(name="loop_count", dtype=Int64,
              description="Total number of loops"),
        Field(name="branch_count", dtype=Int64,
              description="Number of branch instructions"),
        Field(name="branch_ratio", dtype=Float32,
              description="Ratio of branches to total instructions"),

        # Memory features
        Field(name="memory_read_count", dtype=Int64,
              description="Number of memory read operations"),
        Field(name="memory_write_count", dtype=Int64,
              description="Number of memory write operations"),
        Field(name="memory_ops_ratio", dtype=Float32,
              description="Ratio of memory ops to total instructions"),
        Field(name="stack_usage", dtype=Int64,
              description="Estimated stack usage in bytes"),

        # Arithmetic features
        Field(name="int_ops_count", dtype=Int64,
              description="Integer operation count"),
        Field(name="float_ops_count", dtype=Int64,
              description="Floating point operation count"),
        Field(name="mul_div_count", dtype=Int64,
              description="Multiply/divide operation count"),

        # Data type features
        Field(name="uses_float", dtype=Int64,
              description="Whether benchmark uses floating point (0/1)"),
        Field(name="data_type", dtype=String,
              description="Primary data type (INT/DECIMAL)"),
    ],
    source=sw_features_source,
    online=True,
    tags={"category": "software", "pipeline": "feature_engineering"},
)


# =============================================================================
# Hardware Features View
# Architecture-specific characteristics
# =============================================================================

slidex_hw_features = FeatureView(
    name="slidex_hw_features",
    entities=[benchmark_entity],
    ttl=timedelta(days=365),
    schema=[
        # Core architecture
        Field(name="word_size", dtype=Int64,
              description="Word size in bits (32/64)"),
        Field(name="endianness", dtype=String,
              description="Byte order (little/big)"),
        Field(name="isa_type", dtype=String,
              description="ISA family (arm/riscv/leon3/atmega/thumb/artix7)"),

        # Pipeline characteristics
        Field(name="pipeline_stages", dtype=Int64,
              description="Number of pipeline stages"),
        Field(name="issue_width", dtype=Int64,
              description="Instruction issue width"),

        # Memory hierarchy
        Field(name="l1_cache_size_kb", dtype=Int64,
              description="L1 cache size in KB"),
        Field(name="l2_cache_size_kb", dtype=Int64,
              description="L2 cache size in KB"),
        Field(name="cache_line_size", dtype=Int64,
              description="Cache line size in bytes"),

        # Clock and timing
        Field(name="clock_frequency_mhz", dtype=Int64,
              description="Clock frequency in MHz"),
        Field(name="cpi_base", dtype=Float32,
              description="Base cycles per instruction"),

        # FPGA-specific (for Artix-7)
        Field(name="lut_count", dtype=Int64,
              description="Number of LUTs (FPGA only)"),
        Field(name="ff_count", dtype=Int64,
              description="Number of flip-flops (FPGA only)"),
        Field(name="bram_count", dtype=Int64,
              description="Number of block RAMs (FPGA only)"),
        Field(name="dsp_count", dtype=Int64,
              description="Number of DSP slices (FPGA only)"),
    ],
    source=hw_features_source,
    online=True,
    tags={"category": "hardware", "pipeline": "feature_engineering"},
)


# =============================================================================
# Target Values View
# Multi-target prediction values
# =============================================================================

slidex_targets = FeatureView(
    name="slidex_targets",
    entities=[benchmark_entity],
    ttl=timedelta(days=365),
    schema=[
        Field(name="clock_cycles", dtype=Int64,
              description="Total clock cycles for execution"),
        Field(name="execution_time_us", dtype=Float64,
              description="Execution time in microseconds"),
        Field(name="power_mw", dtype=Float64,
              description="Power consumption in milliwatts"),
        Field(name="area_mm2", dtype=Float64,
              description="Silicon area in mm² (FPGA: resource utilization)"),
        Field(name="energy_uj", dtype=Float64,
              description="Energy consumption in microjoules"),
    ],
    source=targets_source,
    online=True,
    tags={"category": "targets", "pipeline": "training"},
)
