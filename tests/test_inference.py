"""Dobles explícitos del estimador y SHAP: pruebas de contrato, no de rendimiento."""

import numpy as np
import pandas as pd
import pytest

import src.inference as inference
from src.config import CONTRACT_VERSION, DEFAULT_RISK_LIMITS
from src.schema import FEATURE_COLUMNS


class SyntheticEstimator:
    classes_ = np.array([1, 0])

    def predict_proba(self, frame):
        return np.tile([0.7, 0.3], (len(frame), 1))


def synthetic_bundle() -> dict:
    return {
        "pipeline": SyntheticEstimator(),
        "feature_columns": list(FEATURE_COLUMNS),
        "model_name": "synthetic_test_only",
        "model_version": "test",
        "contract_version": CONTRACT_VERSION,
        "decision_threshold": 0.7,
        "risk_limits": DEFAULT_RISK_LIMITS.copy(),
    }


def test_score_matches_row_and_batch_with_explicit_shap_double(customer, monkeypatch):
    monkeypatch.setattr(
        inference,
        "explain_customer",
        lambda row, bundle: [
            {
                "feature": "Contract",
                "value": row.iloc[0]["Contract"],
                "direction": "aumenta",
                "contribution": 0.1,
                "label": "Contrato",
                "scale": "synthetic_test_only",
            },
        ],
    )
    frame = pd.DataFrame([{**customer, "customerID": "same"}] * 2)
    batch = inference.score_customers(frame, synthetic_bundle())
    individual = inference.score_customers(frame.iloc[[0]], synthetic_bundle())
    assert batch.loc[0, "churn_probability"] == 0.7
    assert batch.loc[0, "predicted_churn"] == 1
    assert batch.loc[0, "risk_level"] == "Alto"
    assert batch.loc[0, "priority_score"] == 56
    pd.testing.assert_series_equal(batch.iloc[0], individual.iloc[0])
    assert len(batch.attrs["validation_warnings"]) == 2


def test_training_ranges_from_bundle_warn_without_clipping(customer, monkeypatch):
    monkeypatch.setattr(inference, "explain_customer", lambda row, bundle: [])
    bundle = synthetic_bundle()
    bundle["training_ranges"] = {"tenure": {"min": 0, "max": 3}}
    scored = inference.score_customers(pd.DataFrame([customer]), bundle)
    warnings = scored.attrs["validation_warnings"]
    assert [(item.column, item.row) for item in warnings] == [("tenure", 1)]
    assert scored.loc[0, "tenure"] == customer["tenure"]


def test_scoring_does_not_silently_fake_explanations(customer_frame):
    risks = inference.score_customer_risks(customer_frame, synthetic_bundle())
    assert risks.loc[0, "churn_probability"] == 0.7
    assert "top_factors" not in risks
    assert "recommendations" not in risks
    with pytest.raises(NotImplementedError, match="SHAP"):
        inference.score_customers(customer_frame, synthetic_bundle())


def test_completion_preserves_row_order_and_reuses_factors_for_duplicate_ids(customer, monkeypatch):
    bundle = synthetic_bundle()
    profiles = pd.DataFrame(
        [{**customer, "customerID": "duplicado", "tenure": age} for age in (3, 12)]
    )
    risks = inference.score_customer_risks(profiles, bundle).iloc[::-1]
    explained = []

    def explain(row, _bundle):
        explained.append(row.index[0])
        return []

    monkeypatch.setattr(inference, "explain_customer", explain)
    completed = inference.complete_customer_scores(risks, bundle, factors_by_row={1: []})
    assert explained == [0]
    assert completed.index.tolist() == [1, 0]
    assert completed["top_factors"].tolist() == [[], []]
    assert completed.loc[1, "recommendations"] == []
    assert completed.loc[0, "recommendations"]
    assert "top_factors" not in risks


def test_bundle_validation_and_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        inference.load_model_bundle(str(tmp_path / "absent.joblib"))
    bundle = synthetic_bundle()
    bundle["risk_limits"]["medium"] = 0.9
    with pytest.raises(ValueError, match="rango"):
        inference.validate_model_bundle(bundle)
