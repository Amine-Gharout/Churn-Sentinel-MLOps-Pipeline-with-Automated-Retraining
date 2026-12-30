"""
═══════════════════════════════════════════════════════════════════════════════
src/models/train.py — Tune, evaluate, and register the XGBoost churn model
═══════════════════════════════════════════════════════════════════════════════

WHAT THIS SCRIPT DOES (in one sentence):
    It tunes XGBoost with Optuna, finds the optimal decision threshold,
    bundles the preprocessor + model into a single sklearn Pipeline, and
    registers that Pipeline in MLflow's Model Registry under "@champion".

WHY WE DO EACH STEP (the whole story):

    1. Load data
       We rebuild the SAME train/val/test split that prepare.py used, using
       the SAME random_state and the SAME fractions. This guarantees the
       raw test set we save for the gate (week 11) matches what training saw.

    2. Tune XGBoost with Optuna
       40 (or 150) hyperparameter configurations, each evaluated with 5-fold
       cross-validation on the "dev" set (= train + val combined). More data
       → more reliable CV. CV instead of a single val split → less noise.

    3. Pick the best, tune the decision threshold
       The model outputs a PROBABILITY. We convert to 0/1 with a THRESHOLD.
       Default 0.5 is almost never optimal for imbalanced data. We find the
       best threshold on OUT-OF-FOLD predictions (predictions on rows the
       model didn't see during training). The only leak-free way to tune.

    4. Evaluate on test set (only ONCE)
       The test set is sacred. Touched once, at the end. Tuning on it would
       make our reported scores optimistic (data leakage).

    5. Bundle preprocessor + model into ONE Pipeline
       "Raw customer row in → churn probability out". The API 
       receives RAW data; the Pipeline applies the preprocessor + model in
       one .predict() call.

    6. Register in MLflow's Model Registry
       A catalog of named models, each with versions (v1, v2, ...). We
       register the Pipeline as the next version of "churn_classifier".

    7. Set the "@champion" alias
       A named pointer to a version. The API loads
       "models:/churn_classifier@champion" — version-agnostic.

───────────────────────────────────────────────────────────────────────────────
MLFLOW CONCEPTS CHEAT-SHEET (read once, refer back as needed)
───────────────────────────────────────────────────────────────────────────────

    TRACKING SERVER  — Where MLflow stores run data (params, metrics,
                       artifacts). Here: local SQLite "mlflow.db".
    EXPERIMENT       — Named group of runs. Like a folder. Here: "project".
    RUN              — One training session. Logs params, metrics, tags,
                       artifacts. Created via `with mlflow.start_run():`.
    NESTED RUN       — A run belonging to a parent run. Here, each Optuna
                       trial is a nested child of "week3_optuna_study".
    PARAM            — An INPUT of the run (hyperparameter, seed).
    METRIC           — An OUTPUT of the run (PR-AUC, F1).
    TAG              — Free-form METADATA (model family, notes).
    ARTIFACT         — A FILE attached to the run (model, figure).
    MODEL REGISTRY   — Catalog of NAMED models, with versions.
    ALIAS            — Named pointer to a version: @champion → v3.
    PYFUNC           — Universal loader. Works on any ML library.

───────────────────────────────────────────────────────────────────────────────
Usage:
    python src/models/train.py                    # 40 trials (fast iteration)
    python src/models/train.py --n-trials 150     # final longer tuning
───────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# sys.path fix — allow `python src/models/train.py` to import `src.*`
# ─────────────────────────────────────────────────────────────────────────────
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
from sklearn.metrics import ConfusionMatrixDisplay,average_precision_score,f1_score,precision_recall_curve,roc_auc_score
from sklearn.model_selection import StratifiedKFold,cross_val_predict,cross_val_score,train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.data.prepare import load_and_clean
import os
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
# Path anchoring: __file__ = this file; .parents[2] = project root.
# This makes paths work regardless of where the user runs the script from.
PROJECT_ROOT      = Path(__file__).resolve().parents[2]
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.joblib"
PROCESSED_DIR     = PROJECT_ROOT / "data" / "processed"
MLFLOW_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}",
)
REGISTERED_MODEL_NAME = "churn_classifier"
RANDOM_STATE          = 42
VAL_SIZE              = 0.15
TEST_SIZE             = 0.15
THRESHOLD=0
# (train gets the remaining 0.70)


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective (factory pattern)
# ─────────────────────────────────────────────────────────────────────────────
def make_objective(X_dev, y_dev, cv, neg_pos_ratio):

    def objective(trial: optuna.Trial) -> float:


        params = {
            "n_estimators":     trial.suggest_int("xgb_n_estimators", 100, 600),
            "max_depth":        trial.suggest_int("xgb_max_depth", 2, 10),
            "learning_rate":    trial.suggest_float("xgb_learning_rate", 0.01, 0.3, log=True),
            "subsample":        trial.suggest_float("xgb_subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("xgb_min_child_weight", 1, 10),
            "reg_lambda":       trial.suggest_float("xgb_reg_lambda", 1e-3, 10.0, log=True),

            "scale_pos_weight": trial.suggest_categorical("xgb_scale_pos_weight", [1.0, neg_pos_ratio]),
        }

     
        trial.set_user_attr("params", params)

        # ─── MLflow nested run ─────────────────────────────────────────
        # nested=True → this run belongs to the currently active parent run.
        # That's why trials appear as children of "week3_optuna_study" in UI.
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):

            mlflow.log_params(params)

            model =XGBClassifier(**params,tree_method="hist",eval_metric="logloss",n_jobs=-1,random_state=RANDOM_STATE,)
            scores = cross_val_score(
                model, X_dev, y_dev, cv=cv, scoring="average_precision"
            )

            mlflow.log_metrics({
                "cv_pr_auc_mean": float(np.mean(scores)),
                "cv_pr_auc_std":  float(np.std(scores)),
            })

        return float(np.mean(scores))

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def main(n_trials: int = 40) -> None:

    # ─── Precondition: prepare.py must have run first ──────────────────
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. "
            "Run `python src/data/prepare.py` first."
        )

    # Load the FITTED preprocessor. Reusing it (not re-fitting) is what
    # prevents train-serve skew: same object as in prepare.py, same
    # transformations at training time and at serving time.
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    df    = load_and_clean()
    X_raw = df.drop(columns=["Churn"])
    y_raw = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    # First split: train vs (val + test)
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y_raw,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_raw,   # keep ~27% churn rate in both halves
    )
    # Second split: (val + test) → val vs test
    relative_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp,
        test_size=relative_test,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Transform with the SAME preprocessor (columns match training exactly).
    X_train = preprocessor.transform(X_train_raw)
    X_val   = preprocessor.transform(X_val_raw)
    X_test  = preprocessor.transform(X_test_raw)

    # ─── Dev set = train + val (for tuning) ────────────────────────────
    # More data → more reliable CV scores. Test set is untouched.
    X_dev = pd.concat([X_train, X_val], ignore_index=True)
    y_dev = pd.concat([y_train, y_val], ignore_index=True)

    # #neg / #pos ratio → used by scale_pos_weight in XGBoost.
    neg_pos_ratio = round(float((y_dev == 0).sum() / (y_dev == 1).sum()), 3)

    # StratifiedKFold: same class ratio in each fold.
    # shuffle=True: needed for tabular data (default is no shuffle → folds
    # depend on row order, which is bad).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ─── MLflow setup ──────────────────────────────────────────────────
    mlflow.set_tracking_uri(MLFLOW_URI)   # where runs/artifacts live
    mlflow.set_experiment("project")      # named group of runs

    # Disable autolog: we log manually for full control.
    mlflow.sklearn.autolog(disable=True)
    mlflow.autolog(disable=True)

    # Registry operations (aliases etc.) require a client — module-level
    # mlflow.* functions only cover tracking.
    client = MlflowClient()

    # ─── Parent run: the whole study lives inside it ───────────────────
    with mlflow.start_run(run_name="optuna_study") as parent_run:

        mlflow.set_tags({
            "model":  "xgboost",
            "tuning": "optuna-tpe",
            "cv":     "5-fold-stratified",
        })

        # Context params — useful to reproduce exactly.
        mlflow.log_params({
            "seed":               RANDOM_STATE,
            "n_dev_rows":         len(X_dev),
            "n_test_rows":        len(X_test),
            "n_features":         X_dev.shape[1],
            "positive_rate_dev":  round(float(y_dev.mean()), 4),
            "n_trials":           n_trials,
        })

        # ─── Run the Optuna study ──────────────────────────────────────
        # TPESampler = Bayesian optimizer. Smarter than random: it uses
        # past trials to focus on promising regions of the search space.
        # direction="maximize" because we want to MAXIMIZE PR-AUC.
        study = optuna.create_study(
            direction="maximize", sampler=TPESampler(seed=RANDOM_STATE)
        )
        study.optimize(make_objective(X_dev, y_dev, cv, neg_pos_ratio), n_trials=n_trials)

        # The CLEAN params (no xgb_ prefix) of the best trial.
        best_params = study.best_trial.user_attrs["params"]

        # Log the winner's params at the PARENT level so they're visible
        # without opening child runs.
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_pr_auc", study.best_value)

        logger.info("Best CV PR-AUC : %.4f", study.best_value)
        logger.info("Best params    : %s", best_params)

        # ─── Threshold tuning via OOF predictions ──────────────────────
        # OOF = out-of-fold. Each row's prediction comes from a model that
        # did NOT see it during training. The only leak-free way to tune
        # the decision threshold.
        base= XGBClassifier(**best_params,tree_method="hist",eval_metric="logloss",n_jobs=-1,random_state=RANDOM_STATE,)
        oof  = cross_val_predict(base, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]

        # Compute F1 at every threshold, pick the one that maximizes F1.
        # prec/rec have one MORE element than thr (last point has no
        # threshold), hence prec[:-1] and rec[:-1].
        prec, rec, thr = precision_recall_curve(y_dev, oof)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        threshold = float(thr[np.argmax(f1s)])

        # Refit on the FULL dev set (train + val). clone() gives a fresh
        # unfitted copy with the same params.
        best_model = clone(base).fit(X_dev, y_dev)

        # ─── Test set evaluation (touch it ONCE) ───────────────────────
        # The ONLY time we look at the test set. Its score is the honest
        # estimate of production performance.
        proba_test = best_model.predict_proba(X_test)[:, 1]
        pred_test  = (proba_test >= threshold).astype(int)

        test_metrics = {
            "test_pr_auc":          float(average_precision_score(y_test, proba_test)),
            "test_f1_at_threshold": float(f1_score(y_test, pred_test)),
            "decision_threshold":   threshold,
        }
        mlflow.log_metrics(test_metrics)
        global THRESHOLD
        THRESHOLD= threshold
        # ─── Figures (logged as ARTIFACTS) ─────────────────────────────
        # Confusion matrix: FP vs FN trade-off at the chosen threshold.
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, pred_test, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix_test.png")
        plt.close(fig)   # free memory

        # Feature importances (XGBoost exposes .feature_importances_).
        # Top 20 for readability.
        imp = pd.Series(
            best_model.feature_importances_, index=X_dev.columns
        ).sort_values().tail(20)
        fig, ax = plt.subplots(figsize=(6, 6))
        imp.plot.barh(ax=ax, title="Top 20 feature importances")
        fig.tight_layout()
        mlflow.log_figure(fig, "feature_importances.png")
        plt.close(fig)

        # ─── Bundle preprocessor + model into ONE Pipeline ─────────────
        # Pipeline.predict_proba(raw_df)
        #   == best_model.predict_proba(preprocessor.transform(raw_df))
        # The API receives RAW rows; the Pipeline applies the preprocessor
        # internally. Zero chance of forgetting a step at serving time.
        final_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model",        best_model),
        ])

        # ─── SANITY CHECK (essential) ──────────────────────────────────
        # Feed RAW X_test into the Pipeline vs TRANSFORMED X_test into the
        # bare model. If the probabilities don't match, the preprocessor on
        # disk doesn't match the one used to produce X_test → train-serve
        # skew is already present BEFORE shipping. Fail loudly now.
        #
        # np.allclose with atol=1e-6: floating-point equality with tolerance
        # (direct == is unreliable due to rounding).
        proba_via_pipeline = final_pipeline.predict_proba(X_test_raw)[:, 1]
        assert np.allclose(proba_via_pipeline, proba_test, atol=1e-6), (
            "Pipeline(raw) != model(transformed) → train-serve skew detected"
        )
        logger.info("Sanity check passed: Pipeline(raw) == model(transformed)")

        # ─── Log the Pipeline (NOT the bare model) as the artifact ─────
        # input_example lets MLflow infer the schema, adding automatic
        # request validation at serving time.
        # metadata stores the decision threshold INSIDE the artifact, so the
        # API can read it from the loaded model: model.metadata.metadata.
        mlflow.sklearn.log_model(
            final_pipeline,
            artifact_path="model",
            input_example=X_test_raw.head(5),
            metadata={"decision_threshold": threshold},
        )

        # ─── Register the artifact in the Model Registry ───────────────
        # Each register_model call adds a new VERSION (v1, v2, ...).
        mv = mlflow.register_model(
            model_uri=f"runs:/{parent_run.info.run_id}/model",
            name=REGISTERED_MODEL_NAME,
            tags={'decision_threshold':threshold}
        )
        logger.info("Registered %s v%s", REGISTERED_MODEL_NAME, mv.version)

    # ─── Set @champion alias (registry metadata) ───────────────────────
    # This is OUTSIDE the run because aliases live at the registry level.
    # set_registered_model_alias creates OR moves the alias. The switch is
    # atomic: the serving layer picks up the new version instantly, with
    # no redeployment. Rollback = same call with the previous version.
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", mv.version)
    logger.info("Alias @champion → v%s", mv.version)

    # ─── Freeze the test set for the gate ────────────────────
    # Save RAW so the gate can feed the full Pipeline — exactly like the
    # API would. Saving TRANSFORMED would break end-to-end testing.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_train_raw.to_parquet(PROCESSED_DIR / "X_train_raw.parquet")
    X_test_raw.to_parquet(PROCESSED_DIR / "X_test_raw.parquet")
    y_test.to_frame(name="Churn").to_parquet(PROCESSED_DIR / "y_test.parquet")
    logger.info("Saved raw test set to %s", PROCESSED_DIR)

    # ─── Summary ───────────────────────────────────────────────────────
    print("\n--- Week 3 summary ---")
    print(f"Model            : xgboost")
    print(f"CV PR-AUC (dev)  : {study.best_value:.4f}")
    print(f"Test PR-AUC      : {test_metrics['test_pr_auc']:.4f}")
    print(f"Test F1 @ thr={threshold:.3f}: {test_metrics['test_f1_at_threshold']:.4f}")
    print(f"Model URI        : models:/{REGISTERED_MODEL_NAME}@champion")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
        force=True,   # override the config set by MLflow/Optuna at import time
    )
    parser = argparse.ArgumentParser(
        description="Tune, register, and alias the XGBoost churn champion."
    )
    parser.add_argument(
        "--n-trials", type=int, default=40,
        help="Number of Optuna trials (40 for iteration; 150 for the final run).",
    )
    args = parser.parse_args()
    main(n_trials=args.n_trials)