# `dataset/` — Raw SLIDE-x dataset (large, distributed externally)

Raw merged CSVs produced by SLIDE-x — the **input** to the paper's pipeline (E1). Four files
per ISA following the pattern `<ISA>-<SUITE>-<TYPE>.csv` where `SUITE ∈ {KERNEL, RECIPE}` and
`TYPE ∈ {DECIMAL, INT}`, e.g. `Arm-KERNEL-INT.csv`.

> **This folder's data files are NOT committed to the main Git repository.** They total
> **~2.4 GB**, with several files above GitHub's 100 MB hard limit, so they are git-ignored
> (see [`../../../../../.gitignore`](../../../../../.gitignore)). This `README.md` is the only
> tracked file here. Distribute the CSVs via **Git LFS** or an **external archive
> (e.g. Zenodo)** and record the link below.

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

- **Obtain the released archive:** `<add Zenodo/LFS link here>` and unpack into this folder.
- **Regenerate from source:** run the SLIDE-x slow path (input generation + static analysis +
  profiling + ISS/HLS) — requires the external toolchains (GCC cross-compilers, SimulAVR,
  TSIM, thumbulator, armulator, Spike, PandA-Bambu HLS). See
  [`../../../../../docs/architecture/approach.md`](../../../../../docs/architecture/approach.md).

The small per-candidate **timing** CSVs used by the E5 speedup analysis live in the sibling
`../timing/` folder and *are* version-controlled (~2.6 MB).
