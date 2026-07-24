# `configs/` — Runtime configuration (main library)

Optional runtime configuration for the main `slidex` library. Tracked with a `.gitkeep`
placeholder; drop project-specific config files here when overriding defaults.

The **authoritative experiment configuration** for the paper lives elsewhere:

- ISAs, targets, model catalog, split ratios, seeds, thresholds —
  [`../repos/SLIDE-x-ML/config/settings.py`](../repos/SLIDE-x-ML/config/settings.py)
- Training profiles / model hyperparameters —
  [`../repos/SLIDE-x-ML/config/models_config.yaml`](../repos/SLIDE-x-ML/config/models_config.yaml)
- Environment variables — [`../.env.example`](../.env.example)
