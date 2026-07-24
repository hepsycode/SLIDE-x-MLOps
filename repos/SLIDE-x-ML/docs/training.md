# Training guide

How to train models with SLIDE-x-ML: predefined profiles, custom configs, and single-model
runs. Commands use the `slidex-ml` CLI (run inside the `slidex-ml` container). For the
end-to-end pipeline that also prepares data and evaluates on ground truth, use
`slidex-ml full-pipeline` (see the [root README](../../../README.md)); `train` operates on
splits already prepared in MinIO.

## Three ways to train

```bash
# 1) Predefined profile (a named set of models from models_config.yaml)
slidex-ml train arm --target clockCycles --profile all       # paper's 9-model catalog
slidex-ml train arm --target clockCycles --profile quick     # fast sanity check
slidex-ml train arm --target clockCycles --profile boosting  # gradient_boosting/xgboost/lightgbm/catboost

# 2) Custom config file + profile
slidex-ml train arm --target clockCycles --config /app/config/models_config.yaml --profile my_profile

# 3) A single specific model (ignores --config/--profile)
slidex-ml train arm --target clockCycles --model xgboost
```

Train all valid targets of an ISA at once with `slidex-ml train-all <isa>`.

> **For the paper**, use `--profile all` (nine regressor families: linear regression, ridge,
> lasso, elastic net, random forest, gradient boosting, XGBoost, LightGBM, CatBoost). The
> best model per target is selected by **validation MAE** and re-evaluated on the held-out
> ground-truth set.

## Profiles

Defined in [`../config/models_config.yaml`](../config/models_config.yaml):
`quick`, `linear`, `boosting`, `ensemble`, `all`, `full_light`. The special `full` profile is
handled in the trainer and trains the complete model catalog (all supported regressor types).

## Custom configuration format

```yaml
my_profile:
  - model_type: xgboost          # a ModelType enum value (see config/settings.py)
    params:
      n_estimators: 500
      max_depth: 10
      learning_rate: 0.05
  - model_type: random_forest
    params:
      n_estimators: 500
      n_jobs: -1
```

Common hyperparameters (defaults are sensible; override only what you need):

| Model | Key params |
|-------|-----------|
| `xgboost` | `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `n_jobs` |
| `lightgbm` | `n_estimators`, `max_depth`, `learning_rate`, `num_leaves`, `min_data_in_leaf`, `n_jobs` |
| `catboost` | `iterations`, `depth`, `learning_rate`, `l2_leaf_reg`, `verbose` |
| `random_forest` | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `n_jobs` |
| `ridge` / `lasso` / `elastic_net` | `alpha` (and `l1_ratio` for elastic net) |

## Model catalog

The full `ModelType` catalog in [`../config/settings.py`](../config/settings.py) covers many
regressor families (linear, SVM, neighbors, trees, bagging, boosting, stacking/voting,
Gaussian process, MLP, GLM, ARD, kernel ridge). The paper's `all` profile uses the nine
families listed above; the `full` profile trains the complete catalog.

**Adding a model:** add the enum in `config/settings.py` (`ModelType`), add its builder in
`services/training/trainer.py` (`_build_model`), and reference it from a profile.

## Results and selection

- Every trained model is logged to **MLflow** (http://localhost:5000) with hyperparameters,
  metrics (MAE, RMSE, R², MAPE, NRMSE), CV scores, training time, and feature importance.
- The best model is registered as `slidex-<isa>-<target>` and can be promoted
  (`None → Staging → Production`) with `slidex-ml promote <isa> --target <t> <version>
  --stage Production`.
- Model selection is frozen on **validation** data before the ground-truth set is inspected
  (leakage-aware protocol — see [data-contract.md](data-contract.md)).

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `Unknown model type: <x>` | Misspelled model name; use the exact `ModelType` value (e.g. `xgboost`). |
| `Profile '<p>' not found in config` | Profile missing from the YAML; the error lists available profiles. |
| `unexpected keyword argument '<param>'` | Misspelled hyperparameter for that model — see the table above. |
| `No training data found in splits/` | Run `full-pipeline` (or `prepare-training`) first; `train` needs prepared splits. |

See also: [inference.md](inference.md) (fast-path prediction), [serving-bentoml.md](serving-bentoml.md)
(packaging/serving), and the [root README](../../../README.md) (paper reproduction).
