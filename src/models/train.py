"""
═══════════════════════════════════════════════════════════════════════════════
src/models/train.py — Train, evaluate, and register the churn classifier
═══════════════════════════════════════════════════════════════════════════════

WHAT THIS SCRIPT DOES (in one sentence):
    It tunes 3 model families, picks the best one, bundles it with the
    preprocessor into a single sklearn Pipeline, and registers that Pipeline
    in MLflow's Model Registry under the alias "@champion".

WHY WE DO EACH STEP (the whole story):

    1. Load data
       We load the raw CSV and rebuild the SAME train/val/test split that
       prepare.py used. Why rebuild? Because prepare.py returns TRANSFORMED
       features (scaled + encoded), but we also need the RAW split to save
       X_test_raw for the gate (week 11) and to sanity-check the Pipeline.

    2. Tune with Optuna
       We try 40 (or 150) hyperparameter configurations, each evaluated with
       5-fold cross-validation on the "dev" set (= train + val combined).
       Why combine train + val? Because more data → more reliable CV scores.
       Why cross-validation instead of a single val split? Because a single
       split can be lucky or unlucky; CV averages out that noise.

    3. Pick the best, tune the decision threshold
       The model outputs a PROBABILITY of churn. We must convert it to a
       0/1 decision with a THRESHOLD (default 0.5 is almost never optimal
       for imbalanced data). We find the best threshold on OUT-OF-FOLD
       predictions (OOF), which are predictions on rows the model did NOT
       see during training. This is the only leak-free way to tune.

    4. Evaluate on test set (only ONCE)
       The test set is sacred: we touch it once, at the very end. If we
       tuned on it, our reported scores would be optimistic (data leakage).

    5. Bundle preprocessor + model into ONE Pipeline
       The Pipeline = "raw customer row in → churn probability out". Why?
       Because the API (week 4) will receive RAW customer data. If we only
       register the model (trained on transformed data), the API would need
       to also load the preprocessor separately, and any mismatch between
       what the API does and what training did = train-serve skew. A single
       Pipeline = one artifact, one contract, zero skew.

    6. Register it in MLflow's Model Registry
       The Registry is a CATALOG of named models, each with multiple VERSIONS.
       We register our Pipeline as version 1, 2, 3, ... of "churn_classifier".

    7. Set the "@champion" alias
       An ALIAS is a named pointer to a version. The API will load
       "models:/churn_classifier@champion" — it doesn't care which version
       number is current. Promoting a new model = moving the alias. Rolling
       back = moving it back. One API call each, no redeployment.

───────────────────────────────────────────────────────────────────────────────
MLFLOW CONCEPTS CHEAT-SHEET (read this once, refer back as needed)
───────────────────────────────────────────────────────────────────────────────

    TRACKING SERVER  — Where MLflow stores experiment data (params, metrics,
                       artifacts). Here: a local SQLite file "mlflow.db".
                       Set via mlflow.set_tracking_uri().

    EXPERIMENT       — A named group of runs. Like a folder. Here: "project".
                       Set via mlflow.set_experiment().

    RUN              — A single execution (one training session). A run logs
                       params, metrics, tags, artifacts. Every run has a
                       unique run_id. Created via `with mlflow.start_run():`.

    NESTED RUN       — A run that belongs to a parent run. Here: the parent
                       is "week3_optuna_study", and each Optuna trial is a
                       nested child run. This groups all trials under one
                       umbrella in the UI.

    PARAM            — An INPUT of the run (hyperparameter, seed, ...).
                       Logged via mlflow.log_params(dict). String/number only.

    METRIC           — An OUTPUT of the run (F1, PR-AUC, latency, ...).
                       Logged via mlflow.log_metrics(dict). Numeric only.

    TAG              — Free-form METADATA (label, notes). For filtering.
                       Logged via mlflow.set_tag(key, value) or
                       mlflow.set_tags(dict).

    ARTIFACT         — A FILE attached to the run (model, figure, JSON).
                       Logged via mlflow.log_figure(), log_model(), log_dict().
                       Stored on disk/cloud, referenced by the run.

    MODEL REGISTRY   — A separate catalog of NAMED models. Each model has
                       versions (v1, v2, ...). Not the same as the runs'
                       artifacts: registration promotes an artifact into the
                       catalog for serving. Via mlflow.register_model().

    ALIAS            — A named pointer to a VERSION in the Registry. Example:
                       @champion → v3. The serving layer loads by alias, not
                       by version, so promoting is just moving the alias.
                       (Old "stages" Staging/Production are DEPRECATED.)
                       Via client.set_registered_model_alias().

    PYFUNC           — A universal model loader. mlflow.pyfunc.load_model()
                       works on sklearn, xgboost, pytorch, etc. You don't
                       need to know the underlying library to load it.

───────────────────────────────────────────────────────────────────────────────
Usage:
    python src/models/train.py                    # 40 trials (default, fast iteration)
    python src/models/train.py --n-trials 150     # final longer tuning
───────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# sys.path fix
# ─────────────────────────────────────────────────────────────────────────────
# When running `python src/models/train.py`, Python adds "src/models/" to the
# import path — NOT the project root. So `from src.data.prepare import ...`
# would fail with ModuleNotFoundError.
# This block adds the project root to sys.path, so the import works.
# When running `python -m src.models.train`, this block is skipped (__package__
# is set, so the condition is False) — but the module path is already correct.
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

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
# Path(__file__).resolve().parents[2]:
#   __file__       = this file's path (relative or absolute, depends on how launched)
#   .resolve()     = make it absolute, resolve ".." and symlinks
#   .parents[0]    = src/models/     (directory containing this file)
#   .parents[1]    = src/            (one level up)
#   .parents[2]    = project root    (two levels up) ← THIS is the anchor
# Anchoring on __file__ (not on CWD) makes paths work no matter where the
# user runs the script from.
PROJECT_ROOT      = Path(__file__).resolve().parents[2]
PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.joblib"
PROCESSED_DIR     = PROJECT_ROOT / "data" / "processed"
MLFLOW_URI        = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

REGISTERED_MODEL_NAME = "churn_classifier"   # name in the Registry
RANDOM_STATE          = 42                    # reproducibility
VAL_SIZE              = 0.15
TEST_SIZE             = 0.15
# (train gets the remaining 0.70)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────
def make_model(name: str, params: dict):
    """
    Return an UNFITTED estimator for the given family and hyperparameters.

    Why a factory? Because we build the same model twice:
      - once per Optuna trial (with trial-suggested params)
      - once at the end, with the BEST params
    The factory keeps that one place.

    n_jobs=-1  → use all CPU cores
    random_state → reproducible results
    """
    if name == "random_forest":
        return RandomForestClassifier(**params, n_jobs=-1, random_state=RANDOM_STATE)
    if name == "xgboost":
        return XGBClassifier(
            **params,
            tree_method="hist",       # fastest tree-building method for tabular data
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    return LogisticRegression(
        **params,
        solver="liblinear",           # supports both L1 and L2 penalties
        max_iter=1000,
        random_state=RANDOM_STATE,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Optuna objective (factory pattern)
# ─────────────────────────────────────────────────────────────────────────────
def make_objective(X_dev, y_dev, cv, neg_pos_ratio):
    """
    Return an objective function closed over the training context.

    Why a factory (again)? Optuna requires `objective(trial) -> float`.
    But the objective needs access to X_dev, y_dev, cv, and neg_pos_ratio.
    A closure captures those, so Optuna sees a single-argument function.

    WHAT A TRIAL DOES (in MLflow terms):
      - Suggests a model family + hyperparameters
      - Creates a NESTED run (child of the parent "week3_optuna_study")
      - Logs the suggested params as MLflow PARAMS
      - Runs 5-fold CV → produces 5 PR-AUC scores
      - Logs their mean and std as MLflow METRICS
      - Returns the mean to Optuna (it compares trials and picks the best)
    """
    def objective(trial: optuna.Trial) -> float:
        # trial.suggest_* tells Optuna to pick a value for this hyperparameter.
        # The name ("rf_n_estimators", ...) is the key in the MLflow run.
        name = trial.suggest_categorical(
            "model", ["random_forest", "xgboost", "logistic_regression"]
        )

        # Build the params dict — one entry per hyperparameter of THAT family.
        # Note the prefixes (rf_, xgb_, lr_): they prevent Optuna from
        # confusing the same parameter name across families (e.g. "max_depth"
        # exists in both RF and XGB, but with different ranges).
        if name == "random_forest":
            params = {
                "n_estimators":     trial.suggest_int("rf_n_estimators", 100, 800),
                "max_depth":        trial.suggest_int("rf_max_depth", 3, 20),
                "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 1, 10),
                # max_features as a FRACTION avoids sklearn's int-deprecation warning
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
                # scale_pos_weight ≈ #neg / #pos is XGBoost's principled way
                # to handle class imbalance (analogous to class_weight="balanced"
                # in sklearn). Letting Optuna try both makes it a hyperparameter.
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

        # Store the CLEAN params (without the rf_/xgb_/lr_ prefix) as a trial
        # user attribute. We'll retrieve them later to rebuild the best model.
        # (params themselves contain the prefixed keys for MLflow; user_attrs
        # is a separate bag Optuna keeps for us.)
        trial.set_user_attr("params", params)

        # ─── MLflow nested run ─────────────────────────────────────────
        # nested=True means "this run belongs to the currently active parent
        # run". The parent is created in main() further down. This is why
        # Optuna trials show up as children of "week3_optuna_study" in the UI.
        with mlflow.start_run(run_name=f"trial_{trial.number}_{name}", nested=True):

            # TAG: free-form metadata. Here we record WHICH model family was
            # tried, so we can filter runs by model family in the MLflow UI.
            mlflow.set_tag("model", name)

            # PARAMS: the hyperparameters Optuna suggested for THIS trial.
            # One call with a dict is cleaner than N calls one per param.
            mlflow.log_params(params)

            # Run 5-fold CV. Scoring="average_precision" = PR-AUC, which is
            # the right metric on imbalanced data (accuracy would be ~73% even
            # for a naive "always predict No" model — useless).
            model  = make_model(name, params)
            scores = cross_val_score(
                model, X_dev, y_dev, cv=cv, scoring="average_precision"
            )

            # METRICS: the numeric results of this trial. We log the mean
            # (for Optuna comparison and UI ranking) AND the std (to detect
            # unstable configs: high std = the score depends on which fold).
            mlflow.log_metrics({
                "cv_pr_auc_mean": float(np.mean(scores)),
                "cv_pr_auc_std":  float(np.std(scores)),
            })

        # Return the number Optuna maximizes. Higher = better trial.
        return float(np.mean(scores))

    return objective


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def main(n_trials: int = 40) -> None:

    # ─── Preconditions ─────────────────────────────────────────────────
    # prepare.py must have run first: it produces preprocessor.joblib.
    # If it's missing, fail fast with a clear message (not a cryptic
    # FileNotFoundError deep inside joblib.load).
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. "
            "Run `python src/data/prepare.py` first."
        )

    # Load the FITTED preprocessor. This is the exact same object prepare.py
    # saved, and the exact same one we'll bundle into the Pipeline later.
    # Reusing it (not re-fitting) is what prevents train-serve skew.
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    # ─── Load raw data + rebuild the SAME split as prepare.py ─────────
    # load_and_clean() = same cleaning logic as prepare.py:
    #   - validates with TelcoRawSchema
    #   - imputes TotalCharges=0 where tenure=0 (does NOT drop rows)
    #   - drops customerID
    # We use the SAME RANDOM_STATE and the SAME fractions, so the split here
    # is byte-identical to the one prepare.py used. That's how we can save
    # X_test_raw that matches the transformed X_test.
    df = load_and_clean()
    X_raw = df.drop(columns=["Churn"])
    y_raw = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    # First split: train vs (val + test)
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X_raw, y_raw,
        test_size=(VAL_SIZE + TEST_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_raw,   # keep the ~27% churn rate in BOTH parts
    )
    # Second split: (val + test) → val vs test
    relative_test = TEST_SIZE / (VAL_SIZE + TEST_SIZE)
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp,
        test_size=relative_test,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    # Transform with the SAME preprocessor → columns match training exactly.
    # After this:
    #   X_train = transformed train, X_val = transformed val, X_test = transformed test
    #   X_train_raw = raw train,  X_val_raw = raw val,  X_test_raw = raw test
    X_train = preprocessor.transform(X_train_raw)
    X_val   = preprocessor.transform(X_val_raw)
    X_test  = preprocessor.transform(X_test_raw)

    # ─── Dev set = train + val ─────────────────────────────────────────
    # We COMBINE them for tuning. Why? More data → more reliable CV.
    # The test set is NOT touched until the very end.
    X_dev = pd.concat([X_train, X_val], ignore_index=True)
    y_dev = pd.concat([y_train, y_val], ignore_index=True)

    # The #neg / #pos ratio. XGBoost's scale_pos_weight uses this value to
    # counteract the class imbalance during training.
    neg_pos_ratio = round(float((y_dev == 0).sum() / (y_dev == 1).sum()), 3)

    # StratifiedKFold = same class ratio in each of the 5 folds.
    # shuffle=True is needed for tabular data (default is no shuffle, which
    # would make folds dependent on row order — bad).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # ─── MLflow setup ──────────────────────────────────────────────────
    # tracking_uri: WHERE MLflow stores experiments (runs, metrics, artifacts).
    # Here: a local SQLite file at the project root. Alternate options:
    #   - "file:./mlruns"     → local directory (default)
    #   - "http://host:5000"  → a tracking server
    #   - "databricks"        → Databricks-managed
    mlflow.set_tracking_uri(MLFLOW_URI)

    # experiment: a NAMED GROUP of runs. All our runs go under "project".
    # If the experiment doesn't exist, MLflow creates it automatically.
    mlflow.set_experiment("project")

    # autolog: MLflow can automatically log params/metrics/models.
    # We DISABLE it because we log manually and want full control
    # (autolog also logs intermediate steps which clutter the UI).
    mlflow.sklearn.autolog(disable=True)
    mlflow.autolog(disable=True)

    # MlflowClient: a PROGRAMMATIC client for Registry operations
    # (get_model_version_by_alias, set_registered_model_alias, etc.).
    # The module-level functions (mlflow.log_*, mlflow.start_run) can't
    # do registry operations — you need the client for that.
    client = MlflowClient()

    # ─── Parent run: the whole tuning study lives inside it ────────────
    # Everything between this `with` and its end is one "run" in MLflow.
    # Optuna trials are NESTED children of this run.
    with mlflow.start_run(run_name="week3_optuna_study") as parent_run:

        # TAGS: metadata for filtering in the UI.
        mlflow.set_tags({
            "models": "random_forest, xgboost, logistic_regression",
            "tuning": "optuna-tpe",
            "cv":     "5-fold-stratified",
        })

        # PARAMS: context about THIS study (not a model's hyperparameters).
        # Useful to reproduce exactly: with these values and the same CSV,
        # you get the same result.
        mlflow.log_params({
            "seed":               RANDOM_STATE,
            "n_dev_rows":         len(X_dev),
            "n_test_rows":        len(X_test),
            "n_features":         X_dev.shape[1],
            "positive_rate_dev":  round(float(y_dev.mean()), 4),
            "n_trials":           n_trials,
        })

        # ─── Run the Optuna study ──────────────────────────────────────
        # TPESampler = Tree-structured Parzen Estimator: a Bayesian
        # optimizer. Much smarter than random search — it learns from past
        # trials which regions of the hyperparameter space are promising.
        # direction="maximize" because we want to MAXIMIZE PR-AUC.
        study = optuna.create_study(
            direction="maximize", sampler=TPESampler(seed=RANDOM_STATE)
        )
        study.optimize(make_objective(X_dev, y_dev, cv, neg_pos_ratio), n_trials=n_trials)

        # study.best_params: the params of the best trial (with prefixes).
        # study.best_trial.user_attrs["params"]: the CLEAN params we stashed.
        # We want the clean ones to rebuild the model.
        best_name   = study.best_params["model"]
        best_params = study.best_trial.user_attrs["params"]

        # Log the winner's identity and params at the PARENT level, so
        # it's visible without opening child runs.
        mlflow.log_params({
            "best_model": best_name,
            **{f"best_{k}": v for k, v in best_params.items()},
        })
        mlflow.log_metric("best_cv_pr_auc", study.best_value)

        logger.info("Best model     : %s", best_name)
        logger.info("Best CV PR-AUC : %.4f", study.best_value)
        logger.info("Best params    : %s", best_params)

        # ─── Threshold tuning via OOF predictions ──────────────────────
        # OOF = "out-of-fold". For each row, the prediction comes from a
        # model that did NOT see it during training (because it was in the
        # held-out fold). This is the ONLY leak-free way to tune a threshold.
        #
        # If we tuned on predictions from a model trained on the SAME rows,
        # the probabilities would be over-confident and the threshold too low.
        base = make_model(best_name, best_params)
        oof  = cross_val_predict(base, X_dev, y_dev, cv=cv, method="predict_proba")[:, 1]

        # precision_recall_curve returns arrays:
        #   prec[i], rec[i], thr[i] — for every threshold
        # We compute F1 at every threshold, then pick the threshold that
        # maximizes F1. Note: prec/rec have one MORE element than thr (the
        # last point has no threshold), hence prec[:-1] and rec[:-1].
        prec, rec, thr = precision_recall_curve(y_dev, oof)
        f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        threshold = float(thr[np.argmax(f1s)])

        # Refit on the FULL dev set (train + val) using the chosen params.
        # clone() gives a fresh unfitted copy — same params, no fitted state.
        best_model = clone(base).fit(X_dev, y_dev)

        # ─── Test set evaluation (touch it ONCE) ───────────────────────
        # This is the ONLY time we look at the test set. Its score is the
        # honest estimate of how the model will perform in production.
        proba_test = best_model.predict_proba(X_test)[:, 1]
        pred_test  = (proba_test >= threshold).astype(int)

        test_metrics = {
            "test_pr_auc":           float(average_precision_score(y_test, proba_test)),
            "test_roc_auc":          float(roc_auc_score(y_test, proba_test)),
            "test_f1_at_threshold":  float(f1_score(y_test, pred_test)),
            "decision_threshold":    threshold,
        }
        mlflow.log_metrics(test_metrics)

        # ─── Figures (logged as ARTIFACTS on the run) ──────────────────
        # mlflow.log_figure(fig, filename): saves the matplotlib figure as
        # an image file attached to the run. Visible in the UI's "Artifacts"
        # tab, downloadable, and included in exported reports.

        # Confusion matrix: shows FP vs FN trade-off at the chosen threshold.
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, pred_test, ax=ax)
        mlflow.log_figure(fig, "confusion_matrix_test.png")
        plt.close(fig)   # free memory — important if you generate many figures

        # Feature importances:
        #   - Tree models (RF, XGB) expose .feature_importances_
        #   - Linear models (LogReg) expose .coef_ (use absolute value)
        # We take the top 20 to keep the plot readable.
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

        # ─── Bundle preprocessor + model into ONE Pipeline ─────────────
        # Both components are ALREADY fitted. The Pipeline just chains them:
        #   Pipeline.predict_proba(raw_df)
        #     == best_model.predict_proba(preprocessor.transform(raw_df))
        #
        # Why? Because the API (week 4) will receive RAW rows. If we
        # registered only the bare model, the API would have to load the
        # preprocessor separately and apply it manually. Any mismatch in
        # that manual step = train-serve skew = silent production failure.
        final_pipeline = Pipeline([
            ("preprocessor", preprocessor),   # the fitted preprocessor
            ("model",        best_model),     # the fitted model
        ])

        # ─── SANITY CHECK (essential) ──────────────────────────────────
        # We verify that feeding RAW X_test into the Pipeline gives the SAME
        # probabilities as feeding TRANSFORMED X_test into the bare model.
        # If this fails, the preprocessor on disk doesn't match the one used
        # to produce X_test — meaning train-serve skew is already present
        # BEFORE we ship anything. Fail loudly now, not in production.
        #
        # np.allclose with atol=1e-6: floating-point equality with tolerance.
        # Direct == comparison on floats is unreliable due to rounding.
        proba_via_pipeline = final_pipeline.predict_proba(X_test_raw)[:, 1]
        assert np.allclose(proba_via_pipeline, proba_test, atol=1e-6), (
            "Pipeline(raw) != model(transformed) → train-serve skew detected"
        )
        logger.info("Sanity check passed: Pipeline(raw) == model(transformed)")

        # ─── Log the Pipeline (NOT the bare model) as the artifact ─────
        # mlflow.sklearn.log_model(pipeline, artifact_path="model"):
        #   - serialises the Pipeline to disk (pickle + metadata)
        #   - attaches it to this run as an ARTIFACT under the "model" folder
        # The run_id and the artifact path together form the model_uri:
        #   runs:/<run_id>/model
        mlflow.sklearn.log_model(final_pipeline, artifact_path="model", input_example=X_test_raw.head(5))

        # ─── Register the artifact in the Model Registry ───────────────
        # register_model(model_uri, name):
        #   - adds a NEW VERSION of the named model to the catalog
        #   - version numbers are sequential (v1, v2, ...)
        #   - the returned `mv` object has .version, .name, .run_id
        # The model is now discoverable in the UI's "Models" tab.
        mv = mlflow.register_model(
            model_uri=f"runs:/{parent_run.info.run_id}/model",
            name=REGISTERED_MODEL_NAME,
        )
        logger.info("Registered %s v%s", REGISTERED_MODEL_NAME, mv.version)

    # ─── Set the @champion alias (registry metadata) ───────────────────
    # We set this OUTSIDE the run because aliases are a registry-level
    # concern, not a run-level one. But either place works.
    #
    # set_registered_model_alias(name, alias, version):
    #   - creates OR moves the alias to point to `version`
    #   - multiple aliases per version allowed (e.g. @champion, @stable)
    #   - atomic: the switch is instant, no redeployment
    #   - rollback = the same call with the previous version number
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", mv.version)
    logger.info("Alias @champion → v%s", mv.version)

    # ─── Freeze the test set for the gate (week 11) ────────────────────
    # The gate (champion vs challenger) needs a SHARED, FROZEN test set.
    # We save RAW so the gate can feed the full Pipeline (preprocessor +
    # model) — exactly as the API would. If we saved TRANSFORMED, we'd
    # lose the ability to test the full pipeline end-to-end.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    X_test_raw.to_parquet(PROCESSED_DIR / "X_test_raw.parquet")
    y_test.to_frame(name="Churn").to_parquet(PROCESSED_DIR / "y_test.parquet")
    logger.info("Saved raw test set to %s", PROCESSED_DIR)

    # ─── Summary ───────────────────────────────────────────────────────
    print("\n--- Week 3 summary ---")
    print(f"Best model       : {best_name}")
    print(f"CV PR-AUC (dev)  : {study.best_value:.4f}")
    print(f"Test PR-AUC      : {test_metrics['test_pr_auc']:.4f}")
    print(f"Test ROC-AUC     : {test_metrics['test_roc_auc']:.4f}")
    print(f"Test F1 @ thr={threshold:.3f}: {test_metrics['test_f1_at_threshold']:.4f}")
    print(f"Model URI        : models:/{REGISTERED_MODEL_NAME}@champion")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s", force=True)    
    parser = argparse.ArgumentParser(
        description="Train and register the churn champion."
    )
    parser.add_argument(
        "--n-trials", type=int, default=40,
        help="Number of Optuna trials (40 for iteration; 150 for the final run).",
    )
    args = parser.parse_args()
    main(n_trials=args.n_trials)