"""Measure frozen-model scoring on synthetic portfolios with and without SHAP."""

import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from src.application import EXAMPLE_PATH, UI_BATCH_LIMIT, load_application_model
from src.config import REPORT_METRICS_ATOL
from src.inference import score_customers
from src.schema import FEATURE_COLUMNS, validate_customers
from src.train import positive_probability


def benchmark_portfolio() -> dict:
    bundle = load_application_model()
    sample = pd.read_csv(EXAMPLE_PATH)
    results = []
    for size in (len(sample), 25, UI_BATCH_LIMIT):
        customers = sample.iloc[np.arange(size) % len(sample)].reset_index(drop=True)
        customers["customerID"] = [f"BENCH-{index + 1:03}" for index in range(size)]
        probability_seconds = []
        for _ in range(5):
            started = perf_counter()
            validated = validate_customers(customers, training_ranges=bundle["training_ranges"])
            probabilities = positive_probability(
                bundle["pipeline"], validated.data.loc[:, list(FEATURE_COLUMNS)]
            )
            probability_seconds.append(perf_counter() - started)

        started = perf_counter()
        scored = score_customers(customers, bundle)
        full_seconds = perf_counter() - started
        np.testing.assert_allclose(
            probabilities, scored["churn_probability"], atol=REPORT_METRICS_ATOL, rtol=0
        )
        results.append(
            {
                "rows": size,
                "validation_and_probability_seconds": median(probability_seconds),
                "full_scoring_seconds": full_seconds,
                "first_shap_call_included": size == len(sample),
            }
        )
    return {
        "model_version": bundle["model_version"],
        "environment": f"{platform.system()} / Python {platform.python_version()}",
        "sample": "repeated synthetic example profiles with distinct IDs",
        "measurements": results,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark_portfolio(), indent=2))
