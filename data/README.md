# `data/` — Local data cache (runtime)

Placeholder for locally cached raw/processed data used by the main `slidex` library
(bind-mounted into the `worker`/`slidex-ml` containers as `/app/data`).

- **Populated at runtime**; the only versioned entry is `.gitkeep`.
- `data/raw/` and `data/processed/` are git-ignored (see [`../.gitignore`](../.gitignore)).

> The **paper's raw dataset** is not here — it lives, versioned, under
> [`../repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/Collect_Raw_Data_AND_Clean/dataset/`](../repos/SLIDE-x-ML/SLIDE-x-00-Ingestion/).
