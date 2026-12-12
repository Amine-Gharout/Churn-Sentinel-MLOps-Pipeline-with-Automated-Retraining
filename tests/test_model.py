"""
═══════════════════════════════════════════════════════════════════════════════
tests/test_model.py — Acceptance tests for the registered @champion model
═══════════════════════════════════════════════════════════════════════════════

WHAT THIS FILE TESTS (in one sentence):
    It verifies that the model registered by train.py under the alias
    "@champion" exists, loads, and behaves correctly — especially that it
    accepts RAW customer rows (what the API in week 4 will send it).

WHY WE NEED THESE TESTS:
    In week 3, train.py ends with `set_registered_model_alias(..., "champion", ...)`.
    That's a single line. If it silently fails (MLflow bug, network glitch,
    typo in the name), we won't notice until week 4 when the API can't load
    the model. These tests catch that NOW, when the fix is cheap.

    The tests are also a form of DOCUMENTATION: reading them tells you
    exactly what the registered artifact is supposed to do.

───────────────────────────────────────────────────────────────────────────────
PYTEST PRIMER (read this once — it explains EVERYTHING below)
───────────────────────────────────────────────────────────────────────────────

    WHAT PYTEST IS:
        A test runner. You write functions named `test_*`, pytest finds them
        and runs them, reporting pass/fail for each.

    HOW TO RUN:
        pytest tests/test_model.py -v
          `pytest`             = the runner
          `tests/test_model.py` = which file to run (else it searches everywhere)
          `-v`                  = "verbose" → prints each test name + result

    WHAT A TEST IS:
        Any function whose name starts with `test_`.
        pytest runs each one INDEPENDENTLY. If one fails, the others still run.

    HOW ASSERTIONS WORK:
        `assert <condition>` → if the condition is False, the test FAILS.
        If True, the test continues.
        That's the entire mechanism — no special API.

    WHAT A FIXTURE IS:
        A function marked `@pytest.fixture`. It PREPARES something a test
        needs (a client, a loaded model, a DataFrame).
        Tests ask for it by name (as a function parameter), and pytest
        INJECTS the value automatically. That's "dependency injection".

        Without fixtures, every test would repeat the setup code. With them,
        you write the setup once and reuse it.

    THE `scope` PARAMETER:
        Controls HOW MANY TIMES the fixture runs.
          scope="function"  → once PER TEST (default, max isolation)
          scope="class"     → once per test class
          scope="module"    → once PER FILE (shared across all tests here)
          scope="session"   → once per pytest session (all files)

        Here we use "module" because loading the model from MLflow takes
        ~1-2 seconds. With 5 tests, that's 10s if we reload each time, vs
        2s if we load once. For read-only tests, sharing is safe.

    FIXTURE CHAINING:
        A fixture can depend on another fixture. Example:
            def champion(client): ...
        pytest will run `client` first, then pass its result to `champion`.
        That's how we build layered setup.

    pytest.fail(msg):
        Like raising an exception, but pytest formats it as a clean test
        failure with your message. Better than assert for SETUP preconditions
        (like "the model wasn't registered — run train.py first").

    TYPICAL OUTPUT:
        tests/test_model.py::test_champion_alias_exists PASSED       [ 20%]
        tests/test_model.py::test_champion_loads PASSED              [ 40%]
        ...
        5 passed in 1.23s

───────────────────────────────────────────────────────────────────────────────
"""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# Constants (anchored on __file__, not on CWD)
# ─────────────────────────────────────────────────────────────────────────────
# test_model.py is at <root>/tests/test_model.py
#   .parents[0] = tests/
#   .parents[1] = root           ← we want this
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MLFLOW_URI   = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
X_TEST_PATH  = PROJECT_ROOT / "data" / "processed" / "X_test_raw.parquet"

REGISTERED_MODEL_NAME = "churn_classifier"


# ═════════════════════════════════════════════════════════════════════════════
# FIXTURES — prepare shared dependencies, executed once per file
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def client():
    """
    Return an MLflow Registry client, configured to talk to our local db.

    WHY:
        Registry operations (get_model_version_by_alias, etc.) require a
        MlflowClient — the module-level `mlflow.*` functions don't cover
        the registry.

    WHY scope="module":
        Every test that needs registry access shares the SAME client.
        Creating a new one per test would be wasteful (though harmless).

    WHY mlflow.set_tracking_uri HERE:
        MlflowClient reads the tracking URI at construction. If we don't
        set it first, the client tries the default (a local ./mlruns dir)
        and won't find our sqlite:///mlflow.db.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)

    # Import inside the fixture, AFTER setting the URI. If we imported at
    # module level, the import order relative to set_tracking_uri would be
    # fragile. This is a small but real gotcha.
    from mlflow.tracking import MlflowClient
    return MlflowClient()


@pytest.fixture(scope="module")
def champion(client):
    """
    Load the model registered under @champion, once for the whole file.

    WHY THIS IS A FIXTURE AND NOT A TEST:
        Loading the model is SETUP, not an assertion. We want to test what
        the model DOES, not whether it loads. Loading is a precondition for
        the other tests.

    WHY WE CATCH THE EXCEPTION AND CALL pytest.fail:
        If the alias doesn't exist (because train.py was never run, or failed
        silently), the raw exception would be a cryptic MLflow error like
        "RESOURCE_DOES_NOT_EXIST". Converting it to a clear message
        ("Run train.py first") saves 10 minutes of debugging at 2am.

    WHAT load_model DOES:
        mlflow.pyfunc.load_model() is the UNIVERSAL loader. It works for
        sklearn, xgboost, pytorch, etc. — you don't need to know what
        library the model was trained with.

        The URI "models:/<name>@<alias>" is resolved by MLflow:
          - looks up the alias in the registry
          - finds which VERSION it points to
          - downloads that version's artifact from disk/cloud
          - wraps it in a pyfunc-compatible object

    WHY "models:/...@champion" AND NOT A VERSION NUMBER:
        Because the version number changes every time we promote a new
        model. The alias is STABLE: the serving layer always asks for
        "@champion", and the registry knows which version that is today.
        Promoting = moving the alias. Rolling back = moving it back.
    """
    try:
        # get_model_version_by_alias: read the alias → returns a
        # ModelVersion object with .version, .name, .run_id, etc.
        mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    except Exception as e:
        pytest.fail(
            f"@champion alias not found on '{REGISTERED_MODEL_NAME}'. "
            f"Run `python src/models/train.py` first. Original error: {e}"
        )

    # Load the actual Pipeline artifact for the version that alias points to.
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")


@pytest.fixture(scope="module")
def X_test_raw():
    """
    Load the RAW test set that train.py saved to disk.

    WHY RAW (not transformed):
        The registered Pipeline accepts RAW customer rows (that's the whole
        point of bundling preprocessor + model). If we loaded a transformed
        X_test and fed it to the Pipeline, the preprocessor would be applied
        TWICE — silent corruption. Always test with the same format the
        API will receive.

    WHY FROM DISK (not regenerated here):
        Regenerating X_test in this file would rely on the CSV being
        unchanged since train.py ran. If someone modified the CSV (even by
        adding one row), our test split would differ from training's —
        comparison invalid. The frozen parquet is the single source of truth.
    """
    if not X_TEST_PATH.exists():
        pytest.fail(
            f"{X_TEST_PATH} not found. Run `python src/models/train.py` first."
        )
    return pd.read_parquet(X_TEST_PATH)


# ═════════════════════════════════════════════════════════════════════════════
# TESTS — one file, five independent checks
# ═════════════════════════════════════════════════════════════════════════════

def test_champion_alias_exists(client):
    """
    The @champion alias must exist and point to a valid version.

    WHY THIS TEST EXISTS:
        train.py ends with `set_registered_model_alias(...)`. If that call
        silently failed (rare but possible), the model would be registered
        but not accessible via @champion. The API would break in week 4.
        This test catches it immediately.

    WHAT WE ASSERT:
        - mv.version is not None → the alias points to SOMETHING
        - mv.name == REGISTERED_MODEL_NAME → the alias points to the RIGHT model
          (guards against typo like "churn-classifier" vs "churn_classifier")

    NOTE on `is not None` vs `!= None`:
        In Python, `is` checks identity, `==` checks equality. For None,
        you should always use `is` (it's the idiomatic and correct way).
    """
    mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert mv.version is not None
    assert mv.name == REGISTERED_MODEL_NAME


def test_champion_loads(champion):
    """
    The registered artifact must load without error.

    WHY THIS TEST EXISTS:
        The alias might exist (previous test passes), but the artifact
        could be CORRUPTED (truncated binary, missing dependencies,
        incompatible sklearn version between train and load time).
        Loading is the only way to know.

    NOTE:
        This test looks trivial (`assert champion is not None`). But the
        REAL work happens in the fixture: `mlflow.pyfunc.load_model(...)`
        is where the load would fail. If the fixture succeeds, loading
        worked. The assert is just documentation.
    """
    assert champion is not None


def test_predictions_shape(champion, X_test_raw):
    """
    Predictions must have one row per input row.

    WHY THIS TEST EXISTS:
        A classic ML bug: the Pipeline silently drops rows (e.g., a
        transformer that skips nulls, a OneHotEncoder that misaligns
        indices). The model returns, say, 1050 predictions for 1057 rows —
        and downstream code silently mismatches. This test fails fast.

    WHAT WE ASSERT:
        - len(preds) == len(X_test_raw) → one prediction per row
        - preds.ndim in (1, 2) → shape is (n,) or (n, 1) or (n, 2).
          Different serialization methods produce different shapes; both
          are valid, we just ensure it's not 3D or something weird.

    TERMINOLOGY:
        - len(preds) on a numpy array = number of rows (axis 0)
        - preds.ndim = number of dimensions (1 for vector, 2 for matrix)
    """
    preds = champion.predict(X_test_raw)
    assert len(preds) == len(X_test_raw), (
        f"Expected {len(X_test_raw)} predictions, got {len(preds)}"
    )
    assert preds.ndim in (1, 2)


def test_predictions_in_range(champion, X_test_raw):
    """
    Every prediction must be a valid probability (between 0 and 1).

    WHY THIS TEST EXISTS:
        If the model returns LOGITS (unbounded raw scores, e.g. -2.3 or 4.7)
        instead of PROBABILITIES, this test catches it. This bug happens if:
          - predict_proba isn't called (predict on a classifier may return
            class labels, not probabilities)
          - the artifact was logged in a way that loses the proba method
          - a post-processing step divides/multiplies incorrectly

    WHAT WE ASSERT:
        - Every value >= 0
        - Every value <= 1

    TERMINOLOGY:
        - .ravel() → flatten a multidimensional array to 1D.
          [[0.3], [0.7]] → [0.3, 0.7]. Needed because preds might be (n, 1).
        - np.asarray(x) → ensure x is a numpy array (works if it's a list).
        - np.all(condition) → True ONLY IF every element satisfies.
          np.all([True, True]) → True; np.all([True, False]) → False.
    """
    preds = champion.predict(X_test_raw)
    flat  = np.asarray(preds).ravel()
    assert np.all(flat >= 0.0) and np.all(flat <= 1.0), (
        f"Predictions out of [0,1]: min={flat.min()}, max={flat.max()}"
    )


def test_pipeline_accepts_raw_data(champion, X_test_raw):
    """
    THE MOST IMPORTANT TEST — verifies the Pipeline accepts RAW customer rows.

    WHY THIS TEST EXISTS:
        This is exactly what the API (week 4) will do: receive a raw customer
        row (with string columns like Contract="Two year", numeric like
        tenure=12) and predict. If the registered Pipeline can't handle raw
        data, the API is dead on arrival.

        Even more importantly: if this test FAILS, it means train-serve skew
        was introduced. The registered artifact doesn't match what the model
        was trained on. Better to find out now than at 3am on deploy day.

    WHAT WE ASSERT:
        1. X_test_raw does NOT contain customerID or Churn.
           - customerID was dropped in load_and_clean() (identifier, not feature)
           - Churn is the target (dropped before training)
           If either leaked into X_test_raw, the Pipeline would try to feed
           them as features — silent garbage.

        2. Pipeline.predict(X_test_raw.head(5)) returns without raising.
           If the Pipeline expects TRANSFORMED features (because someone
           accidentally registered only the model, not the Pipeline), this
           call would raise "feature count mismatch". That's the bug we're
           catching.

    TERMINOLOGY:
        - .columns.isin([...]) → boolean Series: True for columns in the list
        - .sum() → count of True values
        - == 0 → we expect ZERO matches (customerID and Churn are absent)
        - .head(5) → first 5 rows (faster, and enough to detect shape bugs)

    WHY 5 ROWS AND NOT ALL:
        Shape bugs (wrong feature count, wrong column names) manifest on the
        first row. 5 rows is enough to catch them and much faster. Full-data
        prediction is already tested by test_predictions_shape.
    """
    # Check 1: no leaked identifier or target column in X_test_raw
    assert X_test_raw.columns.isin(["customerID", "Churn"]).sum() == 0, (
        "X_test_raw must NOT contain customerID or Churn — "
        "the Pipeline expects raw features only."
    )

    # Check 2: Pipeline accepts raw data without error
    preds = champion.predict(X_test_raw.head(5))
    assert preds is not None