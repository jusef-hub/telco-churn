"""Funciones auxiliares de ingeniería de variables y preprocesado (telco_churn).

Define las transformaciones limpias dentro de un Pipeline de scikit-learn para
evitar fuga de datos (data leakage) entre entrenamiento y test.
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as PipelineSMOTE
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Criterios decididos en el EDA (01_eda.ipynb)
COL_TOTAL = ["TotalCharges"]                  # nulos -> 0 (clientes con tenure 0)
COLS_MEDIA = ["tenure", "MonthlyCharges"]     # nulos -> media de train
COLS_PROTECCION = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]


def crear_variables(X):
    """Añade las variables nuevas definidas en el EDA.

    Crea la columna ``n_proteccion``, que contabiliza cuántos servicios de
    protección y soporte tiene contratados cada cliente (valores de 0 a 4) a
    partir de ``OnlineSecurity``, ``OnlineBackup``, ``DeviceProtection`` y
    ``TechSupport``. Al calcularse fila a fila, no introduce fuga de datos.

    Parámetros
    ----------
    X : pandas.DataFrame
        Conjunto de datos de entrada con las columnas originales del cliente.

    Devuelve
    --------
    pandas.DataFrame
        Copia del DataFrame original con la nueva columna ``n_proteccion``.
    """
    X = X.copy()
    X["n_proteccion"] = (X[COLS_PROTECCION] == "Yes").sum(axis=1)
    return X


def _resto_numericas(X):
    """Selecciona las columnas numéricas sin tratamiento específico (p. ej. SeniorCitizen).

    Parámetros
    ----------
    X : pandas.DataFrame
        DataFrame tras la creación de variables derivadas.

    Devuelve
    --------
    list of str
        Nombres de las columnas numéricas no incluidas en ``COL_TOTAL`` ni en ``COLS_MEDIA``.
    """
    especiales = set(COL_TOTAL + COLS_MEDIA)
    return [c for c in X.select_dtypes("number").columns if c not in especiales]


def crear_pipeline(modelo=None, smote_si=False):
    """Devuelve un Pipeline sin entrenar: preprocesado + modelo.

    Preprocesado:
        - TotalCharges: imputa 0.0 y escala (StandardScaler).
        - tenure y MonthlyCharges: imputa la media de train y escala.
        - Resto de numéricas: imputa la mediana (por seguridad) y escala.
        - Categóricas (gender, Partner, InternetService, StreamingTV y el
        resto de columnas de texto): imputa 'Desconocido' y aplica
        OneHotEncoder.

    Al estar dentro del Pipeline, las medias se calculan solo con los datos
    de train al hacer fit() y se reutilizan en test al hacer predict().

    Parámetros
    ----------
    modelo : estimador de sklearn, opcional
        Por defecto LogisticRegression(max_iter=1000).
    """
    if modelo is None:
        modelo = LogisticRegression(max_iter=1000)

    # Sub-pipelines numéricos según el patrón de nulos detectado en el EDA
    num_total = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
    ])
    num_media = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
    ])
    num_resto = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Sub-pipeline categórico con tolerancia a categorías nuevas en inferencia
    categoricas = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Desconocido")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocesado = ColumnTransformer([
        ("total", num_total, COL_TOTAL),
        ("media", num_media, COLS_MEDIA),
        ("num_resto", num_resto, _resto_numericas),
        ("cat", categoricas,
        make_column_selector(dtype_include=["object", "category", "string"])),
    ])

    if smote_si:
        return PipelineSMOTE([
            ("variables", FunctionTransformer(crear_variables)),
            ("preprocesado", preprocesado),
            ("smote", SMOTE(random_state=42, sampling_strategy=0.8)),
            ("modelo", modelo),
        ])
    else:
        return Pipeline([
            ("variables", FunctionTransformer(crear_variables)),
            ("preprocesado", preprocesado),
            ("modelo", modelo),
        ])