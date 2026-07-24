# SLIDE-x-ML data contract

The formal contract for SLIDE-x-ML datasets: how the data is laid out, how it is split, which
columns are features vs metadata vs targets, and which features are excluded to prevent
leakage. The authoritative definitions live in
[`../config/settings.py`](../config/settings.py) (`DataContractSettings`, `TargetType`); this
document explains them.

## Contents

1. [Dataset layout](#dataset-layout)
2. [Leakage-aware FUNCTION split](#leakage-aware-function-split)
3. [Column categories](#column-categories)
4. [Targets](#targets)
5. [Feature-provenance (leakage) gate](#feature-provenance-leakage-gate)
6. [Data-quality rules](#data-quality-rules)
7. [Versioning and lineage](#versioning-and-lineage)

## Dataset layout

For each ISA, SLIDE-x exports **four** raw CSVs — one per benchmark group `KERNEL`/`RECIPE`
× `DECIMAL`/`INT` — named `<ISA>-<SUITE>-<TYPE>.csv` (e.g. `Arm-KERNEL-INT.csv`). They live in
[`../SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/`](../SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/)
(committed to this repository — see that folder's README).

ISAs (`DEVICE` values): `Arm`, `Thumb`, `Atmega328p`, `Leon3`, `RiscV`, and the Artix-7 device
`xc7a100t-1csg324-Artix-7-200-MHz`. Each row is one **design instance**: one benchmark
`FUNCTION` under one input configuration, one `DATA_TYPE`, one `OPT_FLAG`, one `MV_SIZE`, on
one platform.

## Leakage-aware FUNCTION split

The four CSVs are merged and then split **by the `FUNCTION` column**, not row-wise:

- **Ground-truth (GT) set** — rows whose `FUNCTION` is in the reserved held-out set
  (`{bfs, cnt, fac, insertionsort}` in the paper). Used only for final evaluation and
  model-family auditing.
- **Train/Test pool** — all remaining functions, further split **60/20/20** into
  train/validation/test with `random_state=42`.

Reserving complete functions measures generalization to *unseen kernels*. A row-wise split
would place different configurations of the same function on both sides and mostly measure
interpolation (the paper reports this optimism as a median 14.23× MAE inflation).

## Column categories

Features are numeric, system-level code descriptors (paper Table 1). The main families:

| Family | Examples | Source |
|--------|----------|--------|
| **Input descriptors** | scalar/array/matrix dimensions, declared ranges, data types | `parameters.json`, `values.h`, `inputResume.csv` |
| **Halstead metrics** | `Total_Operators`, `Distinct_Operands`, `Program_Volume`, `Effort`, `Difficulty_Level` | Frama-C |
| **Structural / McCabe** | `Sloc`, `Cyclomatic_Complexity`, `Decision_Point`, `Loop`, `Function_Call`, `Pointer_Dereferencing`, reachability/coverage | Frama-C |
| **Operator & syntax counts** | comparison/logical/arithmetic/bitwise/assignment/unary operators, control-flow keywords, data-type counts | Frama-C + source parsing |
| **Affinity-oriented descriptors** | `CFC`, `IOR`, `CR`, `LR`, `BMR`, `STR`, data ratios (`DR_*`), `A_gpp`, `A_asp` | computed from static counts |
| **Dynamic / compiler-IR counters** | `cInstr`, `cGimple`, `cReleaseSSA`, `cOptimized`, line/branch/call execution % | gcov + GCC tree dumps |

Affinity indicators are defined in the paper (§3.3.1) — note the correct meanings:
**CFC** = Control-Flow Complexity, **LR** = Loop Ratio, **CR** = Conditional Ratio
(`CR = CFC − LR`), **IOR** = I/O Ratio, **BMR** = Bit-Manipulation Ratio, **STR** =
Structure Ratio. They characterize code affinity; they are not measurements of implementation
quality.

### Metadata columns (7, excluded from the feature matrix)

`inputName`, `DEVICE`, `BOARD`, `FUNCTION`, `DATA_TYPE`, `OPT_FLAG`, `MV_SIZE`. Preserved for
grouping/traceability and for the per-category breakdown reports, but never used as numeric
predictors.

## Targets

Target labels come from the slow path. `TargetType` in `settings.py`:

- **SW targets (5):** `text`, `data`, `bss`, `clockCycles`, `assemblyInstr`.
- **HW/HLS targets (9):** `DSP`, `BRAM`, `Flip_Flop`, `Area`, `min_Slack`, `Max_Freq`,
  `Clock_Cycles`, `Time`, `Energy`.

> **Paper scope (26 predictors).** The paper reports four SW targets
> (`clockCycles`, `assemblyInstr`, `text`, `data` — excluding `bss`) and six HLS targets
> (`Clock_Cycles`, `Max_Freq`, `Area`, `Flip_Flop`, `BRAM`, `DSP` — excluding `min_Slack`,
> `Time`, `Energy`). The framework can train the others, but they are outside the paper's
> reported set.

When training a single target, **all** target columns (SW *and* HW) are removed from the
feature matrix, not only the one being predicted — see
`services/validation.split_features_target`.

## Feature-provenance (leakage) gate

Some columns are computed **from a target** and therefore encode slow-path outputs. The
cycle-derived ratios `cc4cs`, `cc4ir`, `cc4ssa`, `cc4opt` (each `= clockCycles / <IR counter>`)
are the canonical example. They are:

- **kept only as diagnostics**, never used as model inputs, and
- **excluded before training and serving** by the provenance gate.

This is why the engineered-feature runs (experiment **E3**) that reintroduced such columns are
reported as a **negative result / leakage audit** rather than an accuracy improvement: a
feature must be available *before* the tool call the predictor is meant to replace.

## Data-quality rules

Applied by `services/validation` before training:

- **Type coercion** — non-numeric feature columns are coerced to numeric (unparseable values
  → NaN, imputed downstream).
- **Missing values** — imputed from **training data only** (median per model); preprocessing
  is fitted on the training split and serialized with the estimator.
- **Outliers** — Z-score threshold 3.0 (configurable).
- **Duplicates** — removed during merge/clean.
- **Required non-null** metadata — `FUNCTION`, `DATA_TYPE`, `OPT_FLAG`, `DEVICE`.

## Versioning and lineage

- **Splits** are written to `splits/<isa>/<version>/` where `<version>` embeds a timestamp
  (e.g. `pipeline_YYYYMMDD_HHMMSS`); the lineage is recorded in `data.splits` /
  `data.ground_truth` (PostgreSQL) and the run in `experiments.runs`.
- **Feature selection** decisions are recorded in `features.registry` / `features.selection_runs`.
- **Seeds** are fixed (`random_state=42`; shift split seed 42) so runs are reproducible.

See [`architecture.md`](architecture.md) for how these tables and buckets fit together, and
the [root README](../../../README.md) for the end-to-end reproduction workflow.
