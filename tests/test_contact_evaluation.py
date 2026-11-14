import numpy as np
import pandas as pd
import pytest

from src.contact_evaluation import evaluate_predictions, recall_at_capacity, select_contacts


def test_contact_capacity_rounds_up_and_breaks_ties_in_input_order():
    probabilities = np.array([0.2, 0.9, 0.9, 0.8, 0.9, 0.3])
    assert select_contacts(probabilities).tolist() == [False, True, True, False, False, False]
    assert recall_at_capacity(np.array([0, 1, 0, 1, 1, 0]), probabilities) == pytest.approx(1 / 3)


def test_group_metrics_use_the_global_contact_selection():
    frame = pd.DataFrame(
        {
            "Churn": ["Yes", "No", "No", "Yes", "No"],
            "gender": ["Female", "Female", "Male", "Male", "Male"],
            "SeniorCitizen": [1, 1, 0, 0, 0],
        },
        index=[6, 1, 14, 4, 8],
    )
    result = evaluate_predictions(frame, np.array([0.8, 0.1, 0.4, 0.7, 0.2]))
    assert result["contacts"] == result["true_positives"] == 1
    assert result["recall"] == 0.5
    assert result["groups"]["gender"]["Female"]["recall"] == 1
    assert result["groups"]["gender"]["Male"]["recall"] == 0
    assert result["groups"]["gender"]["Male"]["precision"] is None


@pytest.mark.parametrize("probabilities", [[], [float("nan")], [-0.1], [1.1]])
def test_invalid_probabilities_are_rejected(probabilities):
    with pytest.raises(ValueError, match="probabilidades"):
        select_contacts(probabilities)
