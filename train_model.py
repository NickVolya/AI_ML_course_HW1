# Обучение модели и сохранение car_price_model.pkl
# Запуск: python train_model.py

import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import CAT_COLS, FEATURE_COLS, NUM_COLS, TARGET_COL, preprocess_raw


def business_metric(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_pred - y_true) / y_true <= 0.1))


def load_data():
    df_train = pd.read_csv("data/cars_train.csv")
    df_test = pd.read_csv("data/cars_test.csv")

    feature_cols = [c for c in df_train.columns if c != TARGET_COL]
    df_train = df_train.drop_duplicates(subset=feature_cols, keep="first")
    df_train = df_train.reset_index(drop=True)
    assert df_train.shape[0] == 5840

    return preprocess_raw(df_train), preprocess_raw(df_test)


def build_pipeline():
    numeric_pipe = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        [("num", numeric_pipe, NUM_COLS), ("cat", categorical_pipe, CAT_COLS)]
    )
    return Pipeline([("preprocess", preprocess), ("model", Ridge())])


def main():
    df_train, df_test = load_data()

    X_train = df_train[FEATURE_COLS]
    y_train = df_train[TARGET_COL]
    X_test = df_test[FEATURE_COLS]
    y_test = df_test[TARGET_COL]

    grid = GridSearchCV(
        estimator=build_pipeline(),
        param_grid={"model__alpha": np.logspace(-3, 3, 20)},
        cv=10,
        scoring="r2",
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    metrics = {
        "r2_train": float(r2_score(y_train, y_train_pred)),
        "r2_test": float(r2_score(y_test, y_test_pred)),
        "mse_train": float(mean_squared_error(y_train, y_train_pred)),
        "mse_test": float(mean_squared_error(y_test, y_test_pred)),
        "business_train": business_metric(y_train, y_train_pred),
        "business_test": business_metric(y_test, y_test_pred),
        "cv_r2_best": float(grid.best_score_),
    }

    bundle = {
        "pipeline": best_model,
        "num_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "feature_cols": FEATURE_COLS,
        "feature_names": best_model.named_steps["preprocess"]
        .get_feature_names_out()
        .tolist(),
        "best_alpha": float(grid.best_params_["model__alpha"]),
        "metrics": metrics,
        "coef": best_model.named_steps["model"].coef_.tolist(),
        "intercept": float(best_model.named_steps["model"].intercept_),
    }

    with open("car_price_model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print(f"Лучший alpha: {bundle['best_alpha']:.4f}")
    print(f"R^2  train: {metrics['r2_train']:.4f}\ttest: {metrics['r2_test']:.4f}")
    print(f"MSE  train: {metrics['mse_train']:,.0f}\ttest: {metrics['mse_test']:,.0f}")
    print(f"Business train: {metrics['business_train']:.4f}\ttest: {metrics['business_test']:.4f}")


if __name__ == "__main__":
    main()
