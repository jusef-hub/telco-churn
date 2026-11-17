"""App de Streamlit · Telco Churn.

Flujo: caso nuevo -> modelo (p) -> reglas (decisión) -> webhook de n8n -> acción.

Hace dos cosas:
    1. Evalúa con el TEST el modelo elegido (métricas + matriz de confusión).
    2. Predice un cliente nuevo y enseña la p junto a la decisión de las reglas.

Ejecutar desde la raíz del proyecto:
    streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path

# Añade la raíz del proyecto al PYTHONPATH para importar los módulos de src/
# y deserializar correctamente el Pipeline guardado con joblib (crear_variables).
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import reglas
from src.n8n import enviar_a_n8n

# ---------------------------------------------------------------------------
# 1. RUTAS Y CONFIGURACIÓN DE LA PÁGINA
# ---------------------------------------------------------------------------
RUTA_MODELO = RAIZ / "models" / "mejor_modelo.joblib"
RUTA_X_TEST = RAIZ / "data" / "processed" / "x_test.csv"
RUTA_Y_TEST = RAIZ / "data" / "processed" / "y_test.csv"

st.set_page_config(page_title="Telco Churn", page_icon="📈", layout="wide")


# ---------------------------------------------------------------------------
# 2. FUNCIONES DE CARGA Y EVALUACIÓN (CACHEADAS)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    """Carga desde disco el Pipeline entrenado (preprocesado + modelo).

    Devuelve
    --------
    sklearn.pipeline.Pipeline
        Pipeline completo serializado en ``models/mejor_modelo.joblib``.
    """
    return joblib.load(RUTA_MODELO)


@st.cache_data
def cargar_test():
    """Lee el conjunto de test reservado desde ``data/processed/``.

    Devuelve
    --------
    tuple of (pandas.DataFrame, pandas.Series)
        ``(x_test, y_test)`` con las variables predictoras y la etiqueta binaria
        de abandono (``0`` = No abandona, ``1`` = Abandona).
    """
    x = pd.read_csv(RUTA_X_TEST)
    y = pd.read_csv(RUTA_Y_TEST).iloc[:, 0]
    return x, y


@st.cache_data
def evaluar_test(_modelo, x_test, y_test):
    """Evalúa el modelo elegido sobre el conjunto de test y calcula métricas.

    Parámetros
    ----------
    _modelo : sklearn.pipeline.Pipeline
        Pipeline entrenado (el prefijo ``_`` evita que Streamlit intente hashearlo).
    x_test : pandas.DataFrame
        Características de los clientes del conjunto de test.
    y_test : pandas.Series
        Etiquetas reales de abandono del conjunto de test.

    Devuelve
    --------
    tuple of (dict, numpy.ndarray, numpy.ndarray)
        - ``metricas``: diccionario con ``Precisión``, ``Recall``, ``F1``, ``AUC``
            y los cuatro cuadrantes de la matriz de confusión (``tn``, ``fp``, ``fn``, ``tp``).
        - ``pred``: array binario con las clases predichas (0/1).
        - ``prob``: array con las probabilidades estimadas de abandono ``p``.
    """
    pred = _modelo.predict(x_test)
    prob = _modelo.predict_proba(x_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    metricas = {
        "Precisión": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "AUC": roc_auc_score(y_test, prob),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    return metricas, pred, prob


def opciones(x_test, columna, por_defecto):
    """Obtiene los valores únicos de una columna categórica para los selectores.

    Parámetros
    ----------
    x_test : pandas.DataFrame
        DataFrame de referencia del que extraer las categorías observadas.
    columna : str
        Nombre de la columna a consultar.
    por_defecto : list
        Lista de respaldo en caso de que la columna no exista o esté vacía.

    Devuelve
    --------
    list
        Lista ordenada de valores únicos sin nulos, o ``por_defecto``.
    """
    if columna in x_test.columns:
        valores = sorted(x_test[columna].dropna().unique().tolist())
        if valores:
            return valores
    return por_defecto


# ---------------------------------------------------------------------------
# 3. INICIALIZACIÓN DE MODELO Y DATOS
# ---------------------------------------------------------------------------
try:
    modelo = cargar_modelo()
    x_test, y_test = cargar_test()
except FileNotFoundError as e:
    st.error(f"Falta un fichero: {e.filename}. Revisa que existan models/mejor_modelo.joblib "
            "y data/processed/x_test.csv / y_test.csv.")
    st.stop()

umbral = getattr(modelo, "best_threshold_", 0.5)

st.title("📈 Predicción de baja de clientes · Telco")
st.caption("Modelo → probabilidad p → reglas → decisión → n8n → acción")

tab_test, tab_nuevo = st.tabs(["📊 Evaluación en test", "🧑 Cliente nuevo"])

# ---------------------------------------------------------------------------
# 4. PESTAÑA 1: EVALUACIÓN ÚNICA EN EL CONJUNTO DE TEST
# ---------------------------------------------------------------------------
with tab_test:
    st.subheader("Resultados del modelo elegido en el conjunto de test")
    m, pred, prob = evaluar_test(modelo, x_test, y_test)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precisión", f"{m['Precisión']:.3f}")
    c2.metric("Recall", f"{m['Recall']:.3f}")
    c3.metric("F1", f"{m['F1']:.3f}")
    c4.metric("AUC", f"{m['AUC']:.3f}")

    col_graf, col_txt = st.columns([1, 1])
    with col_graf:
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            pred,
            display_labels=["no abandona", "abandona"],
            ax=ax,
            cmap="Blues",
        )
        ax.set_title("Matriz de confusión (test)")
        st.pyplot(fig)

    with col_txt:
        st.markdown("**Qué significan los errores para la empresa**")
        st.markdown(
            f"- ✅ **{m['tp']}** clientes que se iban y el modelo detectó: se les puede ofrecer algo.\n"
            f"- ❌ **{m['fn']}** clientes que se iban y el modelo no vio: **se pierden sin intentar retenerlos**.\n"
            f"- ⚠️ **{m['fp']}** clientes que se quedaban pero el modelo marcó: "
            "reciben una oferta o llamada que no hacía falta (coste de retención malgastado).\n"
            f"- ✅ **{m['tn']}** clientes estables correctamente ignorados."
        )
        st.caption("Para la empresa suele ser más caro perder a un cliente que regalarle un "
                    "descuento de más, por eso el modelo se evalúa sobre todo con recall y F1.")

    # Distribución orientativa de decisiones sobre test (sin reajustar umbrales)
    with st.expander("Cómo reparten las reglas a los clientes del test"):
        filas = []
        for (_, fila), p in zip(x_test.iterrows(), prob):
            res = reglas.aplicar_reglas({**fila.to_dict(), "p": float(p)})
            filas.append(res["decision"])
        reparto = pd.Series(filas).value_counts().rename("clientes")
        st.bar_chart(reparto)
        st.caption("Solo informativo: no uses esta tabla para reajustar los límites con el test.")

# ---------------------------------------------------------------------------
# 5. PESTAÑA 2: INFERENCIA Y DECISIÓN PARA UN CLIENTE NUEVO
# ---------------------------------------------------------------------------
with tab_nuevo:
    st.subheader("Datos del cliente")
    SI_NO = ["No", "Yes"]
    SERV = ["No", "Yes", "No internet service"]

    # Formulario dividido en 3 columnas: perfil/línea, servicios extra y contrato/facturación
    a, b, c = st.columns(3)
    with a:
        gender = st.selectbox("gender", opciones(x_test, "gender", ["Female", "Male"]))
        senior = st.selectbox("SeniorCitizen", [0, 1], format_func=lambda v: "Sí" if v else "No")
        partner = st.selectbox("Partner", opciones(x_test, "Partner", SI_NO))
        dependents = st.selectbox("Dependents", opciones(x_test, "Dependents", SI_NO))
        phone = st.selectbox("PhoneService", opciones(x_test, "PhoneService", SI_NO))
        lines = st.selectbox("MultipleLines", opciones(
            x_test, "MultipleLines", ["No", "Yes", "No phone service"]))
        internet = st.selectbox("InternetService", opciones(
            x_test, "InternetService", ["DSL", "Fiber optic", "No"]))
    with b:
        seguridad = st.selectbox("OnlineSecurity", opciones(x_test, "OnlineSecurity", SERV))
        backup = st.selectbox("OnlineBackup", opciones(x_test, "OnlineBackup", SERV))
        proteccion = st.selectbox("DeviceProtection", opciones(x_test, "DeviceProtection", SERV))
        soporte = st.selectbox("TechSupport", opciones(x_test, "TechSupport", SERV))
        tv = st.selectbox("StreamingTV", opciones(x_test, "StreamingTV", SERV))
        movies = st.selectbox("StreamingMovies", opciones(x_test, "StreamingMovies", SERV))

    with c:
        contrato = st.selectbox("Contract", opciones(
            x_test, "Contract", ["Month-to-month", "One year", "Two year"]))
        paperless = st.selectbox("PaperlessBilling", opciones(x_test, "PaperlessBilling", SI_NO))
        pago = st.selectbox("PaymentMethod", opciones(x_test, "PaymentMethod", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)"]))
        tenure = st.number_input("tenure (meses)", min_value=-12, max_value=120, value=12,
                                help="Admite negativos solo para probar la regla de seguridad R1.")
        mensual = st.number_input("MonthlyCharges", min_value=-50.0, max_value=300.0,
                                value=70.0, step=0.5,
                                help="Admite negativos solo para probar la regla de seguridad R1.")
        total_manual = st.checkbox("Escribir TotalCharges a mano")
        if total_manual:
            total = st.number_input("TotalCharges", min_value=-1000.0, value=float(tenure * mensual))
        else:
            total = float(tenure * mensual)
            st.caption(f"TotalCharges estimado = tenure × MonthlyCharges = {total:,.2f}")

    cliente = {
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, "OnlineSecurity": seguridad, "OnlineBackup": backup,
        "DeviceProtection": proteccion, "TechSupport": soporte, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contrato, "PaperlessBilling": paperless,
        "PaymentMethod": pago, "MonthlyCharges": mensual, "TotalCharges": total,
    }

    if st.button("🔮 Predecir y decidir", type="primary"):
        # Mismas columnas y orden que en el entrenamiento (si falta alguna, queda como nulo)
        fila = pd.DataFrame([{col: cliente.get(col, np.nan) for col in x_test.columns}])
        try:
            p = float(modelo.predict_proba(fila)[0, 1])
        except Exception as e:  # noqa: BLE001
            st.error(f"El modelo no pudo predecir este caso: {e}")
            st.stop()
        st.session_state["caso"] = {
            "p": p, "cliente": cliente,
            "resultado": reglas.aplicar_reglas({**cliente, "p": p}),
        }
        st.session_state.pop("envio", None)

    caso = st.session_state.get("caso")
    if caso:
        res, p = caso["resultado"], caso["p"]
        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilidad de baja (p)", f"{p:.1%}")
        r2.metric("Riesgo", (res["riesgo"] or "—").upper())
        r3.metric("Regla que decide", res["regla"] or "—")

        texto = f"### Decisión: {res['decision']}\n{res['porque'].capitalize()}."
        if res["regla"] == "R1":
            st.error(texto)
        elif res["decision"] == "NO HACER NADA":
            st.success(texto)
        elif res["riesgo"] == "alto":
            st.warning(texto)
        else:
            st.info(texto)

        with st.expander("Reglas que han saltado"):
            st.dataframe(pd.DataFrame(res["disparadas"]), hide_index=True)
            st.caption("Si saltan varias reglas con decisión, gana la de mayor prioridad.")

        st.subheader("Enviar a n8n")
        if st.button("📤 Enviar decisión al webhook"):
            st.session_state["envio"] = enviar_a_n8n(res, p, caso["cliente"])
        if "envio" in st.session_state:
            ok, msg = st.session_state["envio"]
            (st.success if ok else st.error)(msg)