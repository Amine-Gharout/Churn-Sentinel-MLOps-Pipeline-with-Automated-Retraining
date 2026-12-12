"""
src/models/train.py

Week 2 + Week 3 in a single runnable script:
  1. Load and clean the raw data (same split as prepare.py).
  2. Load the fitted preprocessor from disk (produced by prepare.py).
  3. Tune 3 model families with Optuna on the dev set (train + val).
  4. Pick the best model, tune the decision threshold on OOF predictions.
  5. Log metrics + figures to MLflow.
  6. Bundle preprocessor + model into ONE sklearn Pipeline.
  7. Register the Pipeline in MLflow Registry with the @champion alias.
  8. Freeze raw X_test / y_test for the gate (week 11).

Prerequisite:
    python src/data/prepare.py  # must have been run at least once

Usage:
    python src/models/train.py                    # default: 40 Optuna trials
    python src/models/train.py --n-trials 150     # longer tuning for the final run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow `python src/models/train.py` to find the `src` package
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow.tracking import MlflowClient
from optuna.samplers import TPESampler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.prepare import load_and_clean

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths and constants — anchored on __file__, not on the CWD
# ---------------------------------------------------------------------------
PROJECT_ROOT      = Path(__file__).resolve().parents[2]
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.joblib"
PROCESSED_DIR     = PROJECT_ROOT / "data" / "processed"
MLFLOW_URI        = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

REGISTERED_MODEL_NAME = "churn_classifier"
RANDOM_STATE          = 42
VAL_SIZE              = 0.15
TEST_SIZE             = 0.15


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def make_model(name: str, params: dict):
    """Return an unfitted estimator for the given family and hyperparameters."""
    if name == "random_forest":
        return RandomForestClassifier(**params, n_jobs=-1, random_state=RANDOM_STATE)
    if name == "xgboost":
        return XGBClassifier(
            **params,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    return LogisticRegression(
        **params, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    )


# ---------------------------------------------------------------------------
# Optuna objective — wrapped in a factory so we can pass context
# ---------------------------------------------------------------------------
def make_objective(X_dev, y_dev, cv, neg_pos_ratio):
    def objective(trial: optuna.Trial) -> float:
        name = trial.suggest_categorical(
            "model", ["random_forest", "xgboost", "logistic_regression"]
        )

        if name == "random_forest":
            params = {
                "n_estimators":     trial.suggest_int("rf_n_estimators", 100, 800),
                "max_depth":        trial.suggest_int("rf_max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
                "max_features":     trial.suggest_float("rf_max_features", 0.1, 1.0),
                "class_weight":     trial.suggest_categorical(
                    "rf_class_weight", [None, "balanced", "balanced_subsample"]
                ),
            }
        elif name == "xgboost":
            params = {
                "n_estimators":     trial.suggest_int("xgb_n_estimators", 100, 600),
                "max_depth":        trial.suggest_int("xgb_max_depth", 2, 10),
                "learning_rate":    trial.suggest_float("xgb_learning_rate", 0.01, 0.3, log=True),
                "subsample":        trial.suggest_float("xgb_subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("xgb_min_child_weight", 1, 10),
                "reg_lambda":       trial.suggest_float("xgb_reg_lambda", 1e-3, 10.0, log=True),
                "scale_pos_weight": trial.suggest_categorical(
                    "xgb_scale_pos_weight", [1.0, neg_pos_ratio]
                ),
            }
        else:
            params = {
                "C":            trial.suggest_float("lr_C", 1e-3, 100.0, log=True),
                "penalty":      trial.suggest_categorical("lr_penalty", ["l1", "l2"]),
                "class_weight": trial.suggest_categorical("lr_class_weight", [None, "balanced"]),
            }

        # Store clean params (no prefix) so we can rebuild the model later
        trial.set_user_attr("params", params)

        with mlflow.start_run(run_name=f"trial_{trial.number}_{name}", nested=True):
            mlflow.set_tag("model", name)
            mlflow.log_params(params)

            model  = make_model(name, params)
            scores = cross_val_score(model, X_dev, y_dev, cv=cv, scoring="average_precision")

            mlflow.log_metrics({
                "cv_pr_auc_mean": float(np.mean(scores)),
                "cv_pr_auc_std":  float(np.std(scores)),
            })

        return float(np.mean(scores))

    return objective


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main(n_trials: int = 40) -> None:

    # --- Preprocessor must exist (produced by prepare.py, week 2) ---------
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. "
            "Run `python src/data/prepare.py` first."
        )
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # --- Load + clean data, rebuild the SAME split as prepare.py ----------
    # We use the same RANDOM_STATE and the same split fractions, so the raw
    # split here matches the transformed split produced by prepare_data().
    df = load_and_clean()
    X_raw = df.drop(columns=["Churn"])
    y_raw = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y_raw,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_raw,
    )
    relative_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp,
        test_size=relative_test,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Transform with the SAME preprocessor we will bundle into the Pipeline.
    X_train = preprocessor.transform(X_train_raw)
    X_val   = preprocessor.transform(X_val_raw)
    X_test  = preprocessor.transform(X_test_raw)

    # --- Dev set = train + val -------------------------------------------
    X_dev = pd.concat([X_train, X_val], ignore_index=True)
    y_dev = pd.concat([y_train, y_val], ignore_index=True)

    neg_pos_ratio = round(float((y_dev == 0).sum() / (y_dev == 1).sum()), 3)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # --- MLflow setup -----------------------------------------------------
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("project")
    mlflow.sklearn.autolog(disable=True)
    mlflow.autolog(disable=True)
    client = MlflowClient()

    # --- Parent run: tuning study + registration -------------------------
    with mlflow.start_run(run_name="week3_optuna_study") as parent_run:

        mlflow.set_tags({
            "models": "random_forest, xgboost, logistic_regression",
            "tuning": "optuna-tpe",
            "cv":     "5-fold-stratified",
        })
        mlflow.log_params({
            "seed":               RANDOM_STATE,
            "n_dev_rows":         len(X_dev),
            "n_test_rows":        len(X_test),
            "n_features":         X_dev.shape[1],
            "positive_rate_dev":  round(float(y_dev.mean()), 4),
            "n_trials":           n_trials,
        })

        study = optuna.create_study(
            direction="maximize", sampler=TPESampler(seed=RANDOM_STATE)
        )
        study.optimize(make_objective(X_dev, y_dev, cv, neg_pos_ratio), n_trials=n_trials)

        best_name   = study.best_params["model"]
        best_params = study.best_trial.user_attrs["params"]

        mlflow.log_params({
            "best_model": best_name,
            **{f"best_{k}": v for k, v in best_params.items()},
        })
        mlflow.log_metric("best_cv_pr_auc", study.best_value)

        logger.info("Best model     : %s", best_name)
        logger.info("Best CV PR-AUC : %.4f", study.best_value)
        logger.info("Best params    : %s", best_params)

        # --- OOF threshold selection --------------------------------------
        # OOF = each row predicted by a model that did NOT see it during training.
        # This is the only leak-free way to tune the decision threshold.
        base = make_model(best_name, best_params)
        oof  = cross_val_predict(base, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]

        prec, rec, thr = precision_recall_curve(y_dev, oof)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        threshold = float(thr[np.argmax(f1s)])

        # Refit on full dev set
        best_model = clone(base).fit(X_dev, y_dev)

        # --- Test set evaluation -----------------------------------------
        proba_test = best_model.predict_proba(X_test)[:, 1]
        pred_test  = (proba_test >= threshold).astype(int)

        test_metrics = {
            "test_pr_auc":           float(average_precision_score(y_test, proba_test)),
            "test_roc_auc":          float(roc_auc_score(y_test, proba_test)),
            "test_f1_at_threshold":  float(f1_score(y_test, pred_test)),
            "decision_threshold":    threshold,
        }
        mlflow.log_metrics(test_metrics)

        # Confusion matrix
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, pred_test, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix_test.png")
        plt.close(fig)

        # Feature importances (trees) or |coef| (logreg), top 20
        values = (
            best_model.feature_importances_
            if hasattr(best_model, "feature_importances_")
            else np.abs(best_model.coef_[0])
        )
        imp = pd.Series(values, index=X_dev.columns).sort_values().tail(20)
        fig, ax = plt.subplots(figsize=(6, 6))
        imp.plot.barh(ax=ax, title="Top 20 feature importances")
        fig.tight_layout()
        mlflow.log_figure(fig, "feature_importances.png")
        plt.close(fig)

        # --- Bundle preprocessor + model into ONE Pipeline ----------------
        final_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model",        best_model),
        ])

        # ESSENTIAL: raw in → identical probabilities as transformed in.
        # If this fails, the preprocessor on disk doesn't match the one used
        # to produce X_test → train-serve skew before we even shipped.
        proba_via_pipeline = final_pipeline.predict_proba(X_test_raw)[:, 1]
        assert np.allclose(proba_via_pipeline, proba_test, atol=1e-6), (
            "Pipeline(raw) != model(transformed) → train-serve skew detected"
        )
        logger.info("Sanity check passed: Pipeline(raw) == model(transformed)")

        # Log the Pipeline (not the bare model!)
        mlflow.sklearn.log_model(final_pipeline, artifact_path="model")

        # Register the artifact as a new version
        mv = mlflow.register_model(
            model_uri=f"runs:/{parent_run.info.run_id}/model",
            name=REGISTERED_MODEL_NAME,
        )
        logger.info("Registered %s v%s", REGISTERED_MODEL_NAME, mv.version)

    # --- Set @champion alias (outside the run, it's registry metadata) ----
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", mv.version)
    logger.info("Alias @champion → v%s", mv.version)

    # --- Freeze test set for the gate (week 11) ---------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_test_raw.to_parquet(PROCESSED_DIR / "X_test_raw.parquet")
    y_test.to_frame(name="Churn").to_parquet(PROCESSED_DIR / "y_test.parquet")
    logger.info("Saved raw test set to %s", PROCESSED_DIR)

    # --- Summary ----------------------------------------------------------
    print("\n--- Week 3 summary ---")
    print(f"Best model       : {best_name}")
    print(f"CV PR-AUC (dev)  : {study.best_value:.4f}")
    print(f"Test PR-AUC      : {test_metrics['test_pr_auc']:.4f}")
    print(f"Test ROC-AUC     : {test_metrics['test_roc_auc']:.4f}")
    print(f"Test F1 @ thr={threshold:.3f}: {test_metrics['test_f1_at_threshold']:.4f}")
    print(f"Model URI        : models:/{REGISTERED_MODEL_NAME}@champion")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train and register the churn champion.")
    parser.add_argument(
        "--n-trials", type=int, default=40,
        help="Number of Optuna trials (default: 40 for iteration; 150 for the final run).",
    )
    args = parser.parse_args()
    main(n_trials=args.n_trials)