# Serving and packaging with BentoML

SLIDE-x-ML uses **dual model storage**: **MLflow** for experiment tracking and the internal
model registry, and **BentoML** for portable packaging, distribution, and serving of promoted
models. This document covers the BentoML side; training and registration are in
[training.md](training.md).

> BentoML is part of the operational serving path. It is **not required** to reproduce the
> paper's offline results (E1–E6) — see the [root README](../../../README.md).

## Lifecycle

```
Training → MLflow (tracking + registry) → BentoML (packaging) → serve / distribute
```

The best model per target is saved to BentoML automatically at the end of training, tagged
`slidex-<isa>-<target>:<version>` — so it exists in both MLflow and BentoML.

## Manage models

```bash
slidex-ml list-bentoml-models                         # all packaged models
slidex-ml list-bentoml-models --isa arm               # filter by ISA
slidex-ml list-bentoml-models --target clockCycles    # filter by target
slidex-ml get-best-bentoml-model arm clockCycles      # best packaged model for a target
slidex-ml compare-bentoml-models arm clockCycles      # compare versions
slidex-ml delete-bentoml-model arm clockCycles --version <ver> --yes
```

## Export for distribution

```bash
# Portable BentoML archive (recommended)
slidex-ml export-bentoml-model arm clockCycles ./exports --format bentoml

# Or a plain scikit-learn pickle / ONNX (where supported)
slidex-ml export-bentoml-model arm clockCycles ./exports --format sklearn
slidex-ml export-bentoml-model arm clockCycles ./exports --format onnx
```

## Build and serve

```bash
# Build a deployable Bento (bundles model + dependencies + a REST service)
slidex-ml build-bento arm clockCycles --output-dir ./bentos

# Serve a model locally (BentoML REST endpoint)
slidex-ml serve arm clockCycles --port 3000
```

In the compose stack, the `serving` service (BentoML, port 3000) hosts promoted models; MLflow
remains the internal system of record for experiments and versions.

## Notes

- Model tags follow `slidex-<isa>-<target>`; note that BentoML lowercases tags internally
  (e.g. `slidex-arm-clockcycles`).
- The metrics attached to a packaged model (MAE, RMSE, R², MAPE, NRMSE, and the ranking REL)
  are the same ones reported by the evaluation stage; their meanings are defined in the paper
  and summarized in [data-contract.md](data-contract.md) and the
  [root README](../../../README.md).

See also: [inference.md](inference.md) (fast-path prediction) and the SLIDE-x-ML
[README](../README.md).
