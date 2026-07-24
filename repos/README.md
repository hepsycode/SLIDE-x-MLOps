# `repos/` — Bundled frameworks and simulators

This folder holds the frameworks and simulator distributions used by the workflow.

| Sub-repository | Role | Modifiable? |
|----------------|------|-------------|
| [`SLIDE-x/`](SLIDE-x/) | HW/SW simulator framework: input generation, static analysis, profiling, compilation, ISS/HLS-driven dataset extraction (SLIDE-x-CORE, -BENCH, -AGGR, -RES). | **READ-ONLY** — do not modify. |
| [`SLIDE-x-ML/`](SLIDE-x-ML/) | The ML lifecycle framework used for the paper: `slidex-ml` CLI, services, DAGs, the raw dataset, the experiment drivers (`scripts_paper/`), and the exported `reports/`. | Yes. |
| `tsim-eval/` | Cobham Gaisler TSIM evaluation distribution (LEON3 ISS) used by SLIDE-x on the LEON3 backend. Carries its own upstream license. | Third-party. |

The **paper's experiments (E1–E6)** are driven from
[`SLIDE-x-ML/scripts_paper/`](SLIDE-x-ML/scripts_paper/) and write their outputs to
[`SLIDE-x-ML/reports/`](SLIDE-x-ML/reports/). See the [root README](../README.md) for the
full reproduction workflow.
