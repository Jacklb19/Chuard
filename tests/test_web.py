"""Exercise the real Streamlit application with the approved frozen model."""

import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.application import EXAMPLE_PATH, export_customers, load_application_model
from src.inference import score_customers
from src.schema import InputValidationError


def click_label(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


@pytest.fixture
def app():
    instance = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=90).run()
    assert not instance.exception
    return instance


def test_project_analysis_loads_saved_results_and_explains_a_fictitious_profile(app):
    app.switch_page("ui/views/analysis.py").run()
    assert not app.exception
    assert not app.error
    assert len(app.selectbox[0].options) == 9
    assert len(app.dataframe[0].value) == 10
    assert any("**300** abandonos detectados" in item.value for item in app.markdown)
    assert "analysis_example" not in app.session_state

    click_label(app, "Calcular explicación del ejemplo")
    assert not app.error
    row, _ = app.session_state["analysis_example"]
    assert row.customerID == "DEMO-001"
    assert row.top_factors
    assert any("Alerta de revisión" in item.value for item in app.markdown)


def test_individual_prediction_is_invalidated_on_edit_and_services_stay_coherent(app):
    app.switch_page("ui/views/prediction.py").run()
    click_label(app, "Calcular predicción")
    result = app.session_state["individual_result"].iloc[0]
    assert 0 <= result.churn_probability <= 1
    assert len(result.top_factors) == 5
    assert any("Alerta de revisión" in item.value for item in app.markdown)
    assert any("sin un plazo futuro validado" in item.value for item in app.caption)
    app.number_input(key="individual_MonthlyCharges").set_value(101.0).run()
    assert "individual_result" not in app.session_state
    app.selectbox(key="individual_InternetService").select("No").run()
    assert app.selectbox(key="individual_TechSupport").value == "No internet service"
    app.selectbox(key="individual_PhoneService").select("No").run()
    assert app.selectbox(key="individual_MultipleLines").value == "No phone service"
    assert not app.exception


def test_portfolio_explanation_retention_navigation_and_session_clear(app):
    app.switch_page("ui/views/portfolio.py").run()
    click_label(app, "Probar con datos ficticios")
    click_label(app, "Analizar cartera")
    scored = app.session_state["scored"]
    profiles = pd.read_csv(EXAMPLE_PATH)
    assert len(scored) == len(profiles)
    assert "top_factors" not in scored and "recommendations" not in scored
    assert "portfolio_explanations" not in app.session_state
    assert app.dataframe[0].value.churn_probability.is_monotonic_decreasing
    for segment in ("Internet", "Antigüedad", "Contrato"):
        app.radio[0].set_value(segment).run()
        assert not app.exception
    app.selectbox(key="portfolio_contract").select("Two year").run()
    assert app.dataframe[0].value.Contract.eq("Dos años").all()
    app.selectbox(key="portfolio_contract").select("Todos").run()
    selected = int(scored.churn_probability.idxmax())
    app.session_state[app.dataframe[0].key] = {"selection": {"rows": [0]}}
    app.run()
    assert not app.exception
    explanation = app.session_state["portfolio_explanations"][selected]
    assert set(app.session_state["portfolio_explanations"]) == {selected}
    assert len(explanation.factors(0)) == 5
    assert explanation.explained_values[0] == pytest.approx(
        scored.loc[selected, "churn_probability"], abs=1e-6
    )
    app.switch_page("ui/views/explanation.py").run()
    app.radio[0].set_value("Cliente").run()
    assert not app.exception
    assert app.selectbox[0].value == selected
    assert app.session_state["portfolio_explanations"][selected] is explanation
    app.switch_page("ui/views/retention.py").run()
    assert not app.exception
    displayed = app.dataframe[0].value
    assert len(displayed) == scored.Churn.eq("No").sum()
    assert displayed.priority_score.is_monotonic_decreasing
    assert set(app.session_state["portfolio_explanations"]) == {selected}
    assert not app.download_button
    click_label(app, "Exportar CSV completo")
    active_rows, active_csv = app.session_state["portfolio_exports"]["retention"]
    assert len(active_rows) == scored.Churn.eq("No").sum()
    assert set(app.session_state["portfolio_explanations"]) == set(active_rows)
    assert app.session_state["portfolio_explanations"][selected] is explanation
    assert app.download_button(key="download_retention").label == "Descargar CSV completo"
    full_scores = score_customers(profiles, load_application_model())
    active_order = (
        full_scores.loc[full_scores.Churn.eq("No")]
        .sort_values("priority_score", ascending=False, kind="stable")
        .index
    )
    assert tuple(active_order) == active_rows
    assert active_csv == export_customers(full_scores.loc[active_order])
    app.switch_page("ui/views/portfolio.py").run()
    assert len(app.session_state["scored"]) == len(scored)
    assert "portfolio" not in app.session_state["portfolio_exports"]
    click_label(app, "Exportar CSV completo")
    ranked_rows, ranked_csv = app.session_state["portfolio_exports"]["portfolio"]
    ranked_order = full_scores.sort_values(
        "churn_probability", ascending=False, kind="stable"
    ).index
    assert tuple(ranked_order) == ranked_rows
    assert ranked_csv == export_customers(full_scores.loc[ranked_order])
    assert app.download_button(key="download_portfolio").label == "Descargar CSV completo"
    app.selectbox(key="portfolio_contract").select("Two year").run()
    assert "download_portfolio" not in {button.key for button in app.download_button}
    click_label(app, "Exportar CSV completo")
    filtered_rows, filtered_csv = app.session_state["portfolio_exports"]["portfolio"]
    assert len(filtered_rows) == 2
    assert pd.read_csv(io.BytesIO(filtered_csv)).Contract.eq("Two year").all()
    assert app.session_state["portfolio_explanations"][selected] is explanation
    click_label(app, "Borrar datos de esta sesión")
    assert "scored" not in app.session_state
    assert "portfolio_explanations" not in app.session_state
    assert "portfolio_exports" not in app.session_state


def test_invalid_new_source_removes_old_results_before_parsing(app):
    # Run the source transition inside a real Streamlit script context.
    transition = AppTest.from_string(
        "from ui.pages import replace_source\n"
        "import streamlit as st\n"
        "st.session_state.scored = 'previous customer results'\n"
        "st.session_state.selected_row = 5\n"
        "st.session_state.portfolio_explanations = {5: 'old explanation'}\n"
        "st.session_state.portfolio_exports = {'portfolio': ((5,), b'old csv')}\n"
        "replace_source(b'broken,csv\\n1,2\\n', 'invalid.csv')\n"
    ).run()
    assert not transition.exception
    assert "scored" not in transition.session_state
    assert "selected_row" not in transition.session_state
    assert "portfolio_explanations" not in transition.session_state
    assert "portfolio_exports" not in transition.session_state
    assert isinstance(transition.session_state["source_error"], InputValidationError)
