"""Present the saved study and an optional explanation of a fictitious profile."""

import json

import streamlit as st

from src.application import EXAMPLE_PATH
from src.config import PROJECT_ROOT, SPLIT_MANIFEST_PATH
from src.data import read_customer_csv
from src.inference import score_customers
from src.schema import CATEGORY_LABELS
from ui.app import application_model
from ui.components import bar_chart, metrics, page_header, result_card
from ui.pages import read_report

SECTIONS = (
    ("datos", "Datos y exploración"),
    ("metodologia", "Metodología"),
    ("seleccion", "Selección del modelo"),
    ("prueba-final", "Prueba final"),
    ("explicabilidad", "Explicabilidad"),
    ("aplicacion", "Aplicación y alcance"),
)
EDA_TITLES = (
    "Distribución del abandono",
    "Abandono por contrato",
    "Abandono por método de pago",
    "Abandono por tipo de internet",
    "Abandono por soporte técnico",
    "Antigüedad por grupo",
    "Cargo mensual por grupo",
    "Cargo acumulado por grupo",
    "Correlaciones",
)
MODEL_LABELS = {
    "logistic_regression": "Regresión logística",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "svm": "SVM",
}


def format_number(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def show_figure(relative_path: str, caption: str) -> None:
    st.image(str(PROJECT_ROOT / relative_path), caption=caption, width="stretch")


def show_data(quality: dict) -> None:
    st.header("Datos y exploración", anchor="datos")
    st.write(
        "La auditoría del archivo completo revisó las columnas, los valores vacíos y los "
        "duplicados. La exploración del abandono se hizo con los datos de entrenamiento."
    )
    chart, findings = st.columns([3, 2], gap="large")
    with chart, st.container(border=True):
        st.subheader("Abandono por tipo de contrato")
        contracts = read_report("reports/data/segments_Contract.csv")
        labels = contracts["Contract"].map(CATEGORY_LABELS)
        bar_chart(
            labels, contracts["churn_rate"], title="Tasa de abandono por contrato", percent=True
        )
        rates = [
            f"{label}: {format_number(row.churn_rate * 100, 1)} % ({format_number(row.n)} clientes)"
            for label, row in zip(labels, contracts.itertuples(), strict=True)
        ]
        st.caption(" · ".join(rates))
    with findings, st.container(border=True):
        st.subheader("Qué se encontró y cómo se limpió")
        st.write(
            f"**{quality['column_count']} columnas:** 19 describen al cliente, una lo identifica "
            "y otra registra si abandonó."
        )
        missing = quality["total_charges_zero_normalizations"]
        st.write(
            f"**{missing} cargos acumulados vacíos.** Todos correspondían a clientes con "
            "antigüedad de cero meses y se registraron como cero en la copia de trabajo."
        )
        st.write(
            f"**{quality['duplicate_rows']} filas duplicadas y "
            f"{quality['duplicate_customer_ids']} identificadores duplicados.** "
            "Se conservaron clientes distintos con perfiles iguales."
        )
        st.caption(
            f"Archivo completo: {format_number(quality['target_counts']['Yes'])} abandonos "
            f"y {format_number(quality['target_counts']['No'])} permanencias."
        )
    st.caption(
        "El abandono fue más frecuente en los contratos mensuales de esta muestra. "
        "La diferencia observada no mide el efecto de cambiar de contrato."
    )
    with st.expander("Explorar las nueve gráficas"):
        eda = json.loads((PROJECT_ROOT / "reports/data/eda_manifest.json").read_text("utf-8"))
        figures = dict(zip(EDA_TITLES, eda["figures"], strict=True))
        selected = st.selectbox("Gráfica de entrenamiento", list(figures))
        show_figure(f"reports/data/{figures[selected]}", selected)


def show_methodology(splits: dict) -> None:
    st.header("Metodología", anchor="metodologia")
    st.write(
        "El reparto fue aleatorio y conservó una proporción similar de abandonos en los "
        "tres grupos. Cada grupo tuvo una función diferente."
    )
    for column, (key, label, description) in zip(
        st.columns(3),
        (
            (
                "train",
                "60 % · Entrenamiento",
                "Explorar los datos, ajustar los modelos y calibrar.",
            ),
            ("validation", "20 % · Validación", "Elegir el umbral de alerta y el mejor candidato."),
            ("test", "20 % · Prueba final", "Medir el desempeño del ganador ya elegido."),
        ),
        strict=True,
    ):
        with column, st.container(border=True):
            st.markdown(f"**{label}**")
            st.write(f"{format_number(len(splits[key]))} clientes")
            st.caption(description)
    st.write(
        "Se compararon cinco tipos de modelo, con y sin variables derivadas. "
        "Para cada candidato se probaron 20 configuraciones y se conservó la de mayor "
        "F1 promedio en cinco rondas dentro de entrenamiento."
    )
    with st.expander("Variables derivadas, calibración y umbral"):
        st.markdown(
            "**Variables derivadas.** Número de servicios, cliente nuevo, contrato mensual, "
            "pago automático, ausencia de soporte técnico con internet y cargo por servicio."
        )
        st.markdown(
            "**Calibración.** Se ajustaron las probabilidades para acercarlas a las frecuencias "
            "observadas. Para el ganador se aplicó una corrección llamada sigmoide."
        )
        st.markdown(
            "**Umbral.** En validación se probaron cortes entre 5 % y 95 % para cada candidato. "
            "Se eligió el que mejor equilibró la precisión de las alertas "
            "y la detección de abandonos."
        )


def show_selection(candidates) -> None:
    st.header("Selección del modelo", anchor="seleccion")
    st.write(
        "El F1 mide el equilibrio entre detectar abandonos y acertar en las alertas. "
        "Los candidatos suficientemente cercanos en F1 se compararon por ROC-AUC y luego "
        "por recall, la proporción de abandonos detectados. El margen fue de 0,005 por criterio."
    )
    st.markdown(
        "**Ganador: XGBoost sin variables derivadas.** Random Forest sin derivadas obtuvo el "
        "mayor F1. XGBoost quedó dentro del margen en F1 y ROC-AUC, y ganó por detectar el "
        "mayor porcentaje de abandonos entre los candidatos que pasaron ambos filtros."
    )
    family, variant = candidates["candidate"].str.split("__", expand=True).to_numpy().T
    labels = [
        f"{MODEL_LABELS[name]} · {kind.replace('_', ' ')}"
        for name, kind in zip(family, variant, strict=True)
    ]
    table = candidates.assign(Candidato=labels).set_index("Candidato")
    st.caption("Diez candidatos · métricas del conjunto de validación.")
    st.dataframe(
        table[["f1", "roc_auc", "recall", "precision", "accuracy", "decision_threshold"]]
        .rename(
            columns={
                "f1": "F1",
                "roc_auc": "ROC-AUC",
                "recall": "Recall",
                "precision": "Precisión",
                "accuracy": "Exactitud",
                "decision_threshold": "Umbral",
            }
        )
        .round(4),
        width="stretch",
    )
    with st.expander("Comparación con y sin derivadas, curvas y matrices de validación"):
        versions = candidates.assign(
            Modelo=[MODEL_LABELS[name] for name in family], Variante=variant
        ).pivot(index="Modelo", columns="Variante", values="f1")
        versions["Diferencia"] = versions["con_derivadas"] - versions["sin_derivadas"]
        st.caption(
            "F1 con y sin derivadas. La diferencia es positiva si las derivadas mejoraron F1."
        )
        st.dataframe(
            versions.rename(
                columns={"con_derivadas": "Con derivadas", "sin_derivadas": "Sin derivadas"}
            )
            .loc[:, ["Sin derivadas", "Con derivadas", "Diferencia"]]
            .round(5),
            width="stretch",
        )
        comparisons = {
            "Comparación de candidatos": "comparacion_validacion",
            "Curva ROC del ganador": "roc_ganador_validacion",
            "Calibración del ganador": "calibracion_ganador_validacion",
        }
        comparisons.update(
            (f"Matriz · {label}", f"matriz_validacion_{key}")
            for label, key in zip(labels, candidates["candidate"], strict=True)
        )
        figure = st.selectbox("Gráfica de validación", list(comparisons))
        show_figure(f"reports/evaluation/{comparisons[figure]}.png", figure)


def show_final_test(test) -> None:
    st.header("Prueba final", anchor="prueba-final")
    threshold = format_number(test["decision_threshold"] * 100)
    st.write(
        f"XGBoost sin derivadas se evaluó con {format_number(test['rows'])} clientes "
        f"reservados. El umbral de {threshold} % se había elegido en validación."
    )
    chart, counts = st.columns([3, 2], gap="large")
    with chart, st.container(border=True):
        show_figure(
            "reports/evaluation/matriz_prueba_final_guardada.png",
            "Matriz de confusión · prueba final",
        )
    with counts, st.container(border=True):
        st.subheader(f"Resultados al corte de {threshold} %")
        for key, label in (
            ("true_positives", "abandonos detectados"),
            ("false_positives", "falsas alertas"),
            ("false_negatives", "abandonos sin detectar"),
            ("true_negatives", "permanencias bien clasificadas"),
        ):
            st.write(f"**{format_number(test[key])}** {label}")
        st.caption(
            f"Precisión: {format_number(test['precision'] * 100, 2)} % · "
            f"Recall: {format_number(test['recall'] * 100, 2)} % · "
            f"Exactitud: {format_number(test['accuracy'] * 100, 2)} % · "
            f"F1: {format_number(test['f1'], 4)}"
        )


def show_explanations() -> None:
    st.header("Explicabilidad", anchor="explicabilidad")
    st.write(
        "SHAP muestra cuánto subió o bajó la probabilidad estimada a partir de los datos de "
        "cada cliente. En la muestra de 100 perfiles, el tipo de contrato tuvo los aportes "
        "de mayor magnitud en promedio, seguido por la antigüedad."
    )
    show_figure(
        "reports/explain/shap_global.png", "Aportes por variable · muestra de entrenamiento"
    )
    with st.expander("Explicación de un cliente ficticio"):
        st.write("Perfil de ejemplo: seis meses de antigüedad, contrato mensual y fibra óptica.")
        if st.button("Calcular explicación del ejemplo"):
            bundle = application_model()
            try:
                with st.spinner("Calculando la explicación del ejemplo…"):
                    customer = read_customer_csv(EXAMPLE_PATH).data.head(1)
                    row = score_customers(customer, bundle).iloc[0]
            except (RuntimeError, ValueError) as error:
                st.error(f"No se pudo calcular la explicación del ejemplo: {error}")
            else:
                st.session_state["analysis_example"] = (row, bundle)
        if "analysis_example" in st.session_state:
            row, bundle = st.session_state["analysis_example"]
            result_card(row, bundle)
            if row["recommendations"]:
                st.markdown("**Sugerencias de retención**")
                for suggestion in row["recommendations"]:
                    st.write(suggestion)


def project_analysis() -> None:
    page_header(
        "Estudio",
        "Análisis del proyecto",
        "Datos, metodología y resultados para estimar el abandono "
        "de clientes de telecomunicaciones.",
    )
    st.markdown(" · ".join(f"[{label}](#{anchor})" for anchor, label in SECTIONS))
    try:
        quality = json.loads((PROJECT_ROOT / "reports/data/quality_report.json").read_text("utf-8"))
        splits = json.loads(SPLIT_MANIFEST_PATH.read_text("utf-8"))["splits"]
        candidates = read_report("reports/evaluation/validacion_candidatos.csv")
        test = read_report("reports/evaluation/prueba_final.csv").iloc[0]
        metrics(
            [
                ("Clientes", format_number(quality["rows"]), "Dataset Telco"),
                ("Entrenamiento", format_number(len(splits["train"])), "Filas para ajustar"),
                ("Candidatos", format_number(len(candidates)), "Cinco familias y dos variantes"),
                ("ROC-AUC", format_number(test["roc_auc"], 4), "Prueba final"),
            ]
        )
        show_data(quality)
        show_methodology(splits)
        show_selection(candidates)
        show_final_test(test)
        show_explanations()
    except (OSError, ValueError, KeyError):
        st.error("Parte de los resultados del proyecto no está disponible.")
    st.header("Aplicación y alcance", anchor="aplicacion")
    st.write(
        "**Predicción** estima el riesgo de un cliente. **Cartera CSV** ordena los perfiles por "
        "probabilidad de abandono. **Retención** prioriza por probabilidad multiplicada por el "
        "cargo mensual y ofrece sugerencias para revisión."
    )
    st.page_link("ui/views/prediction.py", label="Predicción individual")
    st.page_link("ui/views/portfolio.py", label="Cartera CSV")
    st.page_link("ui/views/retention.py", label="Retención")
    st.caption(
        "Las cifras corresponden a datos históricos de Telco. Quedan por validar el plazo de "
        "abandono, el efecto de las ofertas y el desempeño con datos de otra empresa."
    )
