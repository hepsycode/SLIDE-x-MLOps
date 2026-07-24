# `dataset/` — Raw SLIDE-x dataset (included in this repository)

Raw merged CSVs produced by SLIDE-x — the **input** to the paper's pipeline (E1). Four files
per ISA following the pattern `<ISA>-<SUITE>-<TYPE>.csv` where `SUITE ∈ {KERNEL, RECIPE}` and
`TYPE ∈ {DECIMAL, INT}`, e.g. `Arm-KERNEL-INT.csv`.

> **These CSVs are committed to this repository** (~1.1 GB, every file under GitHub's 100 MB
> limit), so the paper pipeline's inputs are available directly. The only excluded item is
> the superseded `OLD/` folder (older `*_train_test.csv` exports, not used by the current
> pipeline, containing files above the 100 MB limit) — it is git-ignored
> (see [`../../../../../.gitignore`](../../../../../.gitignore)).

## Contents (when populated)

| Item | Description |
|------|-------------|
| `<ISA>-{KERNEL,RECIPE}-{DECIMAL,INT}.csv` | Per-ISA merged design instances: features + tool-derived labels. |
| `OLD/` | Superseded merged `*_train_test.csv` exports kept for provenance; not used by the current pipeline. |

ISAs: `Arm`, `Thumb`, `Atmega328p`, `Leon3`, `RiscV`, and the Artix-7 device
(`xc7a100t-1csg324-Artix-7-200-MHz`).

## Schema and unit of analysis

- **Unit of analysis:** one design instance = one benchmark `FUNCTION` under one input
  configuration, one `DATA_TYPE`, one `OPT_FLAG`, and one target platform.
- **Columns:** system-level code descriptors (Halstead, structural/complexity, operator/
  control-flow/type counts, IR/profiling counters, affinity indicators) plus metadata
  (`FUNCTION`, `BOARD`/`DEVICE`, `DATA_TYPE`, `OPT_FLAG`, `MV_SIZE`) and tool-derived target
  labels. See [`../../../docs/data-contract.md`](../../../docs/data-contract.md).

## How to obtain / regenerate

- **Already included:** the CSVs ship with this repository — a full clone provides them; no
  separate download is needed.
- **Regenerate from source:** run the SLIDE-x slow path (input generation + static analysis +
  profiling + ISS/HLS) — requires the external toolchains (GCC cross-compilers, SimulAVR,
  TSIM, thumbulator, armulator, Spike, PandA-Bambu HLS). See
  [`../../../../../docs/architecture/approach.md`](../../../../../docs/architecture/approach.md).

The small per-candidate **timing** CSVs used by the E5 speedup analysis live in the sibling
`../timing/` folder and *are* version-controlled (~2.6 MB).
