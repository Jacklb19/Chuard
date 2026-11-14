"""Session-scoped explanations and CSV preparation for a scored portfolio."""

import pandas as pd
import streamlit as st

from src.application import export_customers
from src.explain import ExplanationResult, get_explanation_service
from src.inference import complete_customer_scores
from src.schema import FEATURE_COLUMNS


def clear_portfolio_results() -> None:
    for key in ("scored", "selected_row", "portfolio_explanations", "portfolio_exports"):
        st.session_state.pop(key, None)
    st.session_state.portfolio_revision = st.session_state.get("portfolio_revision", 0) + 1


def row_explanation(view: pd.DataFrame, row_id: int, bundle: dict) -> ExplanationResult:
    explanations = st.session_state.setdefault("portfolio_explanations", {})
    if row_id not in explanations:
        profile = view.loc[[row_id], list(FEATURE_COLUMNS)]
        explanations[row_id] = get_explanation_service(bundle).explain(profile)
    return explanations[row_id]


def explained_customer(
    view: pd.DataFrame, row_id: int, bundle: dict
) -> tuple[pd.Series, ExplanationResult] | None:
    try:
        with st.spinner("Calculando la explicación de este cliente…"):
            explanation = row_explanation(view, row_id, bundle)
            completed = complete_customer_scores(
                view.loc[[row_id]], bundle, factors_by_row={row_id: explanation.factors(0)}
            )
    except (RuntimeError, ValueError) as error:
        st.error(f"No se pudo explicar el cliente: {error}")
        return None
    return completed.iloc[0], explanation


def show_complete_export(view: pd.DataFrame, bundle: dict, *, key: str, filename: str) -> None:
    rows = tuple(view.index)
    exports = st.session_state.setdefault("portfolio_exports", {})
    prepared = exports.get(key)
    if prepared is None or prepared[0] != rows:
        st.caption("El CSV completo incluye las explicaciones y sugerencias de la vista actual.")
        if not st.button("Exportar CSV completo", key=f"prepare_{key}"):
            return
        try:
            with st.spinner("Preparando el CSV y calculando las explicaciones restantes…"):
                factors = {
                    row_id: row_explanation(view, row_id, bundle).factors(0) for row_id in rows
                }
                completed = complete_customer_scores(view, bundle, factors_by_row=factors)
                prepared = (rows, export_customers(completed))
                exports[key] = prepared
        except (RuntimeError, ValueError) as error:
            st.error(f"No se pudo preparar el CSV completo: {error}")
            return
    st.download_button(
        "Descargar CSV completo",
        prepared[1],
        filename,
        "text/csv",
        key=f"download_{key}",
        on_click="ignore",
    )
