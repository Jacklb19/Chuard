"""Measure frozen-model scoring on synthetic portfolios with and without SHAP."""

import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from src.application import EXAMPLE_PATH, UI_BATCH_LIMIT, load_application_model
from src.config import REPORT_METRICS_ATOL
from src.inference import score_customer_risks, score_customers


def benchmark_portfolio() -> dict:
    bundle = load_application_model()
    sample = pd.read_csv(EXAMPLE_PATH)
    results = []
    for size in (len(sample), 25, UI_BATCH_LIMIT):
        customers = sample.iloc[np.arange(size) % len(sample)].reset_index(drop=True)
        customers["customerID"] = [f"BENCH-{index + 1:03}" for index in range(size)]
        risk_seconds = []
        for _ in range(5):
            started = perf_counter()
            risks = score_customer_risks(customers, bundle)
            risk_seconds.append(perf_counter() - started)

        started = perf_counter()
        scored = score_customers(customers, bundle)
        full_seconds = perf_counter() - started
        np.testing.assert_allclose(
            risks["churn_probability"],
            scored["churn_probability"],
            atol=REPORT_METRICS_ATOL,
            rtol=0,
        )
        results.append(
            {
                "rows": size,
                "risk_scoring_seconds": median(risk_seconds),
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
