# `config/` — SLIDE-x-ML configuration

Authoritative configuration for the SLIDE-x-ML pipeline and the paper experiments. Loaded
by the services ([`../services/`](../services/)), the CLI ([`../cli/main.py`](../cli/main.py)),
and the experiment drivers ([`../scripts_paper/`](../scripts_paper/)).

| File | Role |
|------|------|
| `settings.py` | Central settings and enums. Defines `ISAType` (arm, thumb, atmega328p, leon3, riscv, artix7), `TargetType` with `SW_TARGETS` / `HW_TARGETS`, the `ModelType` catalog and `ModelCategory` groups, per-service settings (MinIO, PostgreSQL, Redis, MLflow, Feast), `TrainingSettings`, and the `DataContractSettings` (metadata/target columns used by the leakage-safe split). Helpers: `get_targets_for_isa`, `is_hw_isa`, `validate_target_for_isa`, `get_all_target_columns`. |
| `models_config.yaml` | Training profiles and per-model hyperparameters. Profiles: `quick`, `linear`, `boosting`, `ensemble`, `all`, `full_light` (the special `full` profile trains the complete catalog). The paper uses `--profile all`. |
| `inference_config.example.json` | Template for batch fast-path inference (`slidex-ml inference-from-csv` / `batch-inference`): benchmark folder, optimization flags, files, and targets. Copy and edit for your inputs. |

## Key defaults (from `settings.py` / `TrainingSettings`)

- Train/val/test split: **60/20/20**, `random_state=42`
- Cross-validation: **5 folds**
- Feature-importance retention and correlation/PCA pruning thresholds
- Outlier detection: Z-score > 3.0
- Drift retraining trigger: **> 30 % drifted columns**

Changing these changes what the pipeline produces; the values above are the ones used for
the paper. See the root README's *Configuration* and *Reproducibility notes* sections.
