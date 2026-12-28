"""Run from the project root with:  python -m pytest"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
META = json.loads((ROOT / "models" / "metadata.json").read_text(encoding="utf-8"))
MODEL = joblib.load(ROOT / "models" / "breast_cancer_model.joblib")
FEATURES = META["features"]


def test_reported_holdout_metrics_can_be_reproduced():
    """Refit on the 80% training split only, then score the 114 held-out patients."""
    data = pd.read_csv(ROOT / "data" / "breast_cancer_wisconsin.csv")
    x, y = data[FEATURES], data.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=META["random_state"]
    )
    predicted = clone(MODEL).fit(x_train, y_train).predict(x_test)
    assert len(y_test) == META["holdout_samples"]
    assert accuracy_score(y_test, predicted) == pytest.approx(META["holdout_metrics"]["accuracy"])
    assert recall_score(y_test, predicted) == pytest.approx(META["holdout_metrics"]["recall"])


def test_missing_values_are_imputed():
    row = pd.DataFrame([META["medians"]])[FEATURES]
    row.loc[0, FEATURES[:5]] = np.nan
    assert 0 <= MODEL.predict_proba(row)[0, 1] <= 1


def test_extreme_values_change_the_prediction():
    low = pd.DataFrame([META["minimums"]])[FEATURES]
    high = pd.DataFrame([META["maximums"]])[FEATURES]
    assert MODEL.predict_proba(low)[0, 1] < 0.1
    assert MODEL.predict_proba(high)[0, 1] > 0.9
