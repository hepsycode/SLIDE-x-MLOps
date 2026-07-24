# `monitoring/` — Monitoring reports (runtime)

Output location for drift/quality monitoring reports produced by the main `slidex`
library's monitoring module (`src/slidex/monitoring/`).

- **Populated at runtime**; only `.gitkeep` is versioned. `monitoring/reports/` is
  git-ignored.

> The **paper's** drift artifacts (E6) are written by the SLIDE-x-ML pipeline to
> [`../repos/SLIDE-x-ML/reports/<isa>-drift/`](../repos/SLIDE-x-ML/reports/), not here.
