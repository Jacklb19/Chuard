"""Compare contact policies on development data and report aggregate results."""

import argparse
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold

from src.config import (
    MODEL_MANIFEST_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPRODUCTION_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.data import read_customer_csv
from src.evaluate import probability_metrics
from src.reporting import verify_file
from src.schema import FEATURE_COLUMNS
from src.train import (
    CALIBRATION_METHOD,
    SCALED_FAMILIES,
    base_estimator,
    build_candidate,
    make_pipeline,
    positive_probability,
    search_space,
)

CONTACT_FRACTION = 0.20
OUTER_FOLDS = 3
REPEATS = 2
INNER_FOLDS = 3
SEARCH_ITERATIONS = 6
POSITIVE_WEIGHT_OPTION = 3.0
CANDIDATES = {
    "xgboost__sin_derivadas": ("xgboost", False),
    "random_forest__sin_derivadas": ("random_forest", False),
    "logistic_regression__con_derivadas": ("logistic_regression", True),
}
GROUP_COLUMNS = ("gender", "SeniorCitizen")


def select_contacts(probabilities: np.ndarray) -> np.ndarray:
    """Select the same capacity for each model, breaking ties by input order."""
    probabilities = np.asarray(probabilities, dtype=float)
    if (
        probabilities.ndim != 1
        or not len(probabilities)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
    ):
        raise ValueError("Se requieren probabilidades finitas entre cero y uno.")
    count = math.ceil(len(probabilities) * CONTACT_FRACTION)
    selected = np.zeros(len(probabilities), dtype=bool)
    selected[np.argsort(-probabilities, kind="stable")[:count]] = True
    return selected


def recall_at_capacity(target: np.ndarray, probabilities: np.ndarray) -> float:
    positive = np.asarray(target) == 1
    return float(positive[select_contacts(probabilities)].sum() / positive.sum())


def summarize_contacts(target: np.ndarray, probabilities: np.ndarray, selected: np.ndarray) -> dict:
    positive = target == 1
    tp = int(np.count_nonzero(selected & positive))
    fp = int(np.count_nonzero(selected & ~positive))
    positives = int(positive.sum())
    negatives = len(target) - positives
    return {
        "rows": len(target),
        "positives": positives,
        "contacts": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": positives - tp,
        "recall": tp / positives if positives else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "false_positive_rate": fp / negatives if negatives else None,
        "observed_rate": float(positive.mean()),
        "mean_probability": float(probabilities.mean()),
        "brier": float(np.mean((target - probabilities) ** 2)),
    }


def evaluate_predictions(frame: pd.DataFrame, probabilities: np.ndarray) -> dict:
    target = frame["Churn"].eq("Yes").to_numpy(dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    selected = select_contacts(probabilities)
    return {
        **summarize_contacts(target, probabilities, selected),
        **probability_metrics(target, probabilities),
        "groups": {
            column: {
                str(value): summarize_contacts(
                    target[positions], probabilities[positions], selected[positions]
                )
                for value, positions in frame.groupby(column, sort=True).indices.items()
            }
            for column in GROUP_COLUMNS
        },
    }


def evaluate_repeated(training: pd.DataFrame) -> dict:
    """Tune and calibrate within each outer training fold; score its held-out rows."""
    x = training.loc[:, list(FEATURE_COLUMNS)]
    y = training["Churn"].eq("Yes").to_numpy(dtype=int)
    outer = RepeatedStratifiedKFold(
        n_splits=OUTER_FOLDS, n_repeats=REPEATS, random_state=RANDOM_STATE
    )
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(recall_at_capacity, response_method="predict_proba")
    results = {key: [] for key in CANDIDATES}
    for fit, holdout in outer.split(x, y):
        fit_target = y[fit]
        for key, (family, derived) in CANDIDATES.items():
            search = RandomizedSearchCV(
                make_pipeline(
                    base_estimator(family), use_derived=derived, scale=family in SCALED_FAMILIES
                ),
                search_space(family, POSITIVE_WEIGHT_OPTION),
                scoring=scorer,
                n_iter=SEARCH_ITERATIONS,
                cv=inner,
                refit=False,
                error_score="raise",
                random_state=RANDOM_STATE,
            ).fit(x.iloc[fit], fit_target)
            candidate = build_candidate(
                family, derived, search.best_params_, CALIBRATION_METHOD
            ).fit(x.iloc[fit], fit_target)
            probabilities = positive_probability(candidate, x.iloc[holdout])
            results[key].append(
                {
                    "hyperparameters": search.best_params_,
                    **evaluate_predictions(training.iloc[holdout], probabilities),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara modelos con el mismo cupo del 20% usando datos de desarrollo."
    )
    parser.add_argument(
        "--saved-only", action="store_true", help="Consulta la validación guardada."
    )
    args = parser.parse_args()
    model = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    verify_file(RAW_DATA_PATH, model["dataset_sha256"])
    verify_file(SPLIT_MANIFEST_PATH, model["split_manifest_sha256"])
    splits = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
    data = read_customer_csv(RAW_DATA_PATH, mode="training").data
    validation = data.iloc[splits["validation"]]
    probability_path = REPRODUCTION_DIR / "validation_probabilities.csv"
    provenance_path = REPRODUCTION_DIR / "reproduction_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if (
        provenance["dataset_sha256"] != model["dataset_sha256"]
        or provenance["split_manifest_sha256"] != model["split_manifest_sha256"]
    ):
        raise ValueError("La validación guardada no corresponde a los datos congelados.")
    verify_file(probability_path, provenance["output_sha256"][probability_path.name])
    saved = pd.read_csv(probability_path)
    if len(saved) != len(validation):
        raise ValueError("La cantidad de probabilidades no coincide con validación.")
    result = {
        "contact_fraction": CONTACT_FRACTION,
        "dataset_sha256": model["dataset_sha256"],
        "split_manifest_sha256": model["split_manifest_sha256"],
        "saved_validation": {
            key: evaluate_predictions(validation, saved[key].to_numpy()) for key in CANDIDATES
        },
    }
    if not args.saved_only:
        result.update(
            repeated_training_validation=evaluate_repeated(data.iloc[splits["train"]]),
            random_state=RANDOM_STATE,
            outer_folds=OUTER_FOLDS,
            repeats=REPEATS,
            search_iterations=SEARCH_ITERATIONS,
            inner_search_folds=INNER_FOLDS,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
