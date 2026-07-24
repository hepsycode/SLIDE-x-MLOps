import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    RandomForestRegressor,
)

# =========================================================
# CONFIG
# =========================================================

ESTIMATORS = 250
DATA_DIR = "Dataset/csv/TrainTest"

OUT_GENERAL = "FeatureImportRes/generalScore"
OUT_ALL = "FeatureImportRes/allCLFscore"
OUT_MEAN = "FeatureImportRes/scoreMean"

REDUCED_PRUNED = "DatasetReduced/Pruned"
REDUCED_TRAIN = "DatasetReduced/Train"
REDUCED_TEST = "DatasetReduced/Test"
REDUCED_TOTAL = "DatasetReduced/TrainTest"

TARGETS = ["DSP", "BRAM", "Flip_Flop", "Area", "min_Slack", "Max_Freq", "clockCycles"]

DROP_COLS = [
    "ID_VAL", "DEVICE", "BOARD", "FUNCTION", "DATA_TYPE",
    "DSP", "BRAM", "Flip_Flop", "Area",
    "min_Slack", "Max_Freq", "Time", "Energy", "clockCycles"
]

CLFS = [
    ExtraTreesRegressor(n_estimators=ESTIMATORS, random_state=42),
    GradientBoostingRegressor(n_estimators=ESTIMATORS, learning_rate=0.1, random_state=42),
    AdaBoostRegressor(learning_rate=0.1, random_state=42),
    RandomForestRegressor(n_estimators=ESTIMATORS, random_state=42),
]

# crea cartelle
for d in [OUT_GENERAL, OUT_ALL, OUT_MEAN,
          REDUCED_PRUNED, REDUCED_TRAIN, REDUCED_TEST, REDUCED_TOTAL]:
    os.makedirs(d, exist_ok=True)

# =========================================================
# DATA CLEANING
# =========================================================

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    # rimuove righe-header duplicate
    df = df[~df.iloc[:, 0].astype(str).str.contains("inputName", na=False)]

    # rimuove colonne duplicate (.1)
    df = df.loc[:, ~df.columns.duplicated()]

    return df


def build_X_y(df: pd.DataFrame):
    y = df[TARGETS].apply(pd.to_numeric, errors="coerce")

    X = df.drop(DROP_COLS, axis=1, errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")

    # rimuove righe non valide
    mask = X.notna().all(axis=1) & y.notna().all(axis=1)
    X = X[mask]
    y = y[mask]

    return X, y


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

def feature_importance(clf, X_train, y_train):
    clf.fit(X_train, y_train)
    return pd.Series(clf.feature_importances_, index=X_train.columns)


# =========================================================
# MAIN LOOP
# =========================================================

for filename in os.listdir(DATA_DIR):
    file_path = os.path.join(DATA_DIR, filename)
    if not os.path.isfile(file_path):
        continue

    name = os.path.splitext(filename)[0]

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    df = pd.read_csv(file_path, sep=";", encoding="utf-8", low_memory=False)
    df = clean_dataset(df)

    X, y_all = build_X_y(df)

    print(f"Dataset pulito: X={X.shape}, y={y_all.shape}")

    for target in TARGETS:
        print(f"\n--- TARGET: {target} ---")

        y = y_all[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        df_all = pd.DataFrame(index=X_train.columns)

        for clf in CLFS:
            clf_name = clf.__class__.__name__
            print(f"  -> {clf_name}")

            imp = feature_importance(clf, X_train, y_train)
            df_all[clf_name] = imp

            # plot singolo
            imp.sort_values().plot.barh(figsize=(10, 12), title=clf_name)
            plt.tight_layout()
            plt.savefig(f"{OUT_GENERAL}/{name}_{target}_{clf_name}.png", dpi=300)
            plt.close()

        # media importanza
        df_all["avg"] = df_all.mean(axis=1)

        df_all.to_csv(f"{OUT_ALL}/{name}_{target}.csv", sep=";")
        df_all[["avg"]].to_csv(f"{OUT_MEAN}/{name}_{target}.csv", sep=";")

        # pruning
        df_pruned = df_all[df_all["avg"] >= 0.05][["avg"]]
        df_pruned.to_csv(f"{REDUCED_PRUNED}/{name}_{target}.csv")

        pruned_features = df_pruned.index.tolist()

        # TRAIN
        X_train_red = X_train.drop(columns=pruned_features, errors="ignore")
        df_train_final = pd.concat([X_train_red, y_train], axis=1)
        df_train_final.to_csv(f"{REDUCED_TRAIN}/{name}_{target}.csv", index=False)

        # TEST
        X_test_red = X_test.drop(columns=pruned_features, errors="ignore")
        df_test_final = pd.concat([X_test_red, y_test], axis=1)
        df_test_final.to_csv(f"{REDUCED_TEST}/{name}_{target}.csv", index=False)

        # TOTAL
        df_total = pd.concat([df_train_final, df_test_final], axis=0)
        df_total.to_csv(f"{REDUCED_TOTAL}/{name}_{target}.csv", index=False)

        print(f"✔ completato {target}")