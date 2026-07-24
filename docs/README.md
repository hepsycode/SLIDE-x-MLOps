# Documentation

Detailed documentation for the **SLIDE-x-MLOps** replication package. Start from the
[root README](../README.md) for the overview and the end-to-end reproduction workflow;
this folder holds the longer-form guides.

## Contents

| Document | Purpose |
|----------|---------|
| [architecture/approach.md](architecture/approach.md) | Extended technical description of the two frameworks (SLIDE-x, SLIDE-x-ML), the slow/fast paths, and the containerized MLOps stack. |
| [installation-linux.md](installation-linux.md) | Step-by-step installation and usage on Linux/macOS/WSL (Makefile-based). |
| [installation-windows.md](installation-windows.md) | Step-by-step installation and usage on Windows (PowerShell-based, `commands.ps1`). |
| [reproducibility/testing-guide.md](reproducibility/testing-guide.md) | Full walkthrough of the SLIDE-x-ML `full-pipeline` command: from raw CSVs to trained models, ground-truth evaluation, and the exported CSV reports. |

## Where the paper artifacts live

The exported experiment artifacts that back the paper's tables and figures are versioned
under [`../repos/SLIDE-x-ML/reports/`](../repos/SLIDE-x-ML/reports/). The scripts that
regenerate them (experiments E1–E6) are in
[`../repos/SLIDE-x-ML/scripts_paper/`](../repos/SLIDE-x-ML/scripts_paper/). See the root
README's *Reproducing paper tables and figures* section for the mapping.
