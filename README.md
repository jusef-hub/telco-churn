# Detector de bajas de clientes · Telco Churn

Sistema que avisa a una operadora de telecomunicaciones de qué clientes están a punto de darse de baja y decide automáticamente qué acción comercial lanzar. **El modelo detecta 8 de cada 10 clientes que se iban** (recall en validación: 0,81) y cada caso termina en una acción distinta en n8n: llamada VIP, email con descuento, oferta de plan anual, etc.

**Herramientas:** Python · pandas · matplotlib · seaborn · scikit-learn · imbalanced-learn (SMOTE) · XGBoost · Keras · MLflow · SHAP · Streamlit · n8n

---

## El problema

Una operadora de telecomunicaciones tiene 7.043 clientes en el dataset y **el 26,5 % se dio de baja** (unos 1.870 clientes). Hoy se entera cuando el cliente ya se ha ido, y entonces no hay nada que hacer: captar un cliente nuevo cuesta más que retener uno actual.

**Objetivo:** predecir qué clientes tienen más probabilidad de darse de baja para que el equipo de retención actúe antes y la oferta sea proporcionada a cada cliente (no se regala un descuento a quien ya es estable).

| | |
|---|---|
| Tipo de problema | Clasificación binaria (abandona / se queda) |
| Quién lo usa | El equipo de retención de clientes, que recibe la acción recomendada para cada caso |
| Otra empresa que hace algo parecido | Los gimnasios o las plataformas de streaming avisan a los usuarios que dejan de usar el servicio antes de que cancelen la suscripción |

## Qué hemos construido

```mermaid
graph LR
    A[Datos del cliente en Streamlit] --> B[Modelo XGBoost: probabilidad de baja p]
    B --> C[Reglas R1-R10: decisión]
    C --> D[Webhook de n8n]
    D --> E[Una rama por decisión: acción]
```

El modelo calcula la probabilidad `p` de que el cliente abandone. El motor de reglas (`src/reglas.py`) convierte esa `p` y los datos del cliente (contrato, antigüedad, factura mensual) en una decisión. `src/n8n.py` envía la decisión por POST JSON al webhook de n8n, que ejecuta la acción correspondiente.

**Tipo de IA.** Es una IA débil: hace una sola tarea, predecir si un cliente de la operadora se da de baja, y solo con lo que ha aprendido de este dataset. No sabría atender una llamada, fijar precios o predecir las bajas en otra empresa. Una IA fuerte, capaz de razonar sobre cualquier ámbito igualando o superando la inteligencia humana, hoy no existe.

**Tipo de aprendizaje.** Es aprendizaje supervisado, de clasificación: los datos vienen con la respuesta correcta (`Churn` = Sí/No) y el modelo aprende a reproducirla para clientes nuevos. En el aprendizaje no supervisado no hay esa columna objetivo y el modelo solo busca estructura, por ejemplo agrupar clientes parecidos, sin poder decir quién se va a ir.

**Para qué sirve cada herramienta**

| Herramienta | Para qué la usamos |
|---|---|
| pandas, matplotlib, seaborn | Explorar los datos y hacer los gráficos del EDA |
| scikit-learn | Pipeline de preprocesado, modelos, validación cruzada y `GridSearchCV` |
| imbalanced-learn | SMOTE para las clases desbalanceadas |
| XGBoost | Modelo elegido |
| Keras | Red neuronal MLP y sus experimentos |
| MLflow | Registrar y comparar todos los modelos y experimentos |
| SHAP | Explicar qué variables pesan más en el modelo elegido |
| Streamlit | Evaluar con test y predecir un caso nuevo con su decisión |
| n8n | Ejecutar la acción comercial según la decisión |

## Los datos

Dataset **Telco Customer Churn** (Kaggle, versión modificada para EDA): 7.043 filas y 21 columnas. La variable objetivo es `Churn`. Hay 8.261 valores nulos repartidos en 6 columnas.

| Campo | Qué significa | Tipo | Nulos |
|---|---|---|---|
| `customerID` | Identificador del cliente (se descarta) | texto | 0 % |
| `gender` | Género del cliente | categórica | 10,65 % |
| `SeniorCitizen` | Si es mayor (0 = no, 1 = sí) | binaria | 0 % |
| `Partner` | Si tiene pareja | categórica | 14,2 % |
| `Dependents` | Si tiene dependientes | categórica | 0 % |
| `tenure` | Meses que lleva en la empresa | numérica | 35,5 % |
| `PhoneService` | Si tiene servicio telefónico | categórica | 0 % |
| `MultipleLines` | Si tiene varias líneas | categórica | 0 % |
| `InternetService` | Tipo de internet (DSL, fibra, no) | categórica | 14,2 % |
| `OnlineSecurity` | Si tiene seguridad online | categórica | 0 % |
| `OnlineBackup` | Si tiene copia de seguridad online | categórica | 0 % |
| `DeviceProtection` | Si tiene protección de dispositivo | categórica | 0 % |
| `TechSupport` | Si tiene soporte técnico | categórica | 0 % |
| `StreamingTV` | Si tiene streaming de TV | categórica | 21,3 % |
| `StreamingMovies` | Si tiene streaming de películas | categórica | 0 % |
| `Contract` | Mes a mes, un año o dos años | categórica | 0 % |
| `PaperlessBilling` | Si usa factura sin papel | categórica | 0 % |
| `PaymentMethod` | Método de pago | categórica | 0 % |
| `MonthlyCharges` | Cargo mensual en $ | numérica | 21,3 % |
| `TotalCharges` | Cargos acumulados en $ | numérica | 0,16 % |
| `Churn` | **Variable objetivo:** si abandonó | binaria | 0 % |
| `n_proteccion` | **Variable nueva:** nº de servicios de protección contratados (0 a 4) | numérica | 0 % |

Quitamos `customerID` porque solo identifica al cliente y no aporta información predictiva. No hay duplicados de `customerID`, ni valores imposibles (antigüedad negativa o cargos ≤ 0).

**Lo más importante que descubrimos**

- **Las clases están desbalanceadas:** solo el 26,5 % abandona. Un modelo que dijera siempre «no abandona» acertaría el 73,5 %, así que la *accuracy* no sirve y trabajamos con recall, F1 y AUC.
- **Los nulos no son aleatorios.** Los de `Partner` e `InternetService` coinciden en las mismas filas, y lo mismo pasa con `StreamingTV` y `MonthlyCharges`. Los 11 nulos de `TotalCharges` son todos clientes con `tenure` = 0, es decir, que aún no han recibido ninguna factura. Por eso los rellenamos con 0; las categóricas con la etiqueta «Desconocido» y `tenure` y `MonthlyCharges` con la media de train, siempre dentro del pipeline para no filtrar información del test.
- Los clientes que abandonan llevan pocos meses y pagan cuotas altas, y **cuantos más servicios de protección tienen, menos abandonan**. De ahí la variable nueva `n_proteccion`.
- 8 filas son duplicadas si se ignora el `customerID`; son clientes distintos con el mismo perfil y las mantenemos.

## Resultados

**Métricas.** Con clases desbalanceadas usamos **recall** (de los que se van, cuántos detectamos), **F1** (equilibrio entre recall y precisión) y **AUC** (cómo de bien ordena el modelo a los clientes de más a menos riesgo). Perder un cliente cuesta toda su facturación futura; contactar a uno que se iba a quedar cuesta una llamada o un email. Por eso priorizamos el recall sin dejar que el F1 se hunda.

Validación cruzada estratificada de 5 pliegues sobre train (6.338 clientes), sacada de MLflow. Para cada modelo mostramos la versión sin tratar el desbalanceo y las mejores con `class_weight`/`scale_pos_weight` y con SMOTE:

| Modelo | F1 train | F1 val | Recall val | AUC val | Tiempo (s) |
|---|---|---|---|---|---|
| Baseline (todos «sí») | 0,419 | 0,419 | 1,000 | 0,500 | – |
| Regresión logística | 0,574 | 0,569 | 0,515 | 0,835 | 0,7 |
| Regresión logística + Balanced | 0,622 | 0,618 | 0,797 | 0,835 | 0,7 |
| Regresión logística + SMOTE | 0,630 | 0,625 | 0,746 | 0,834 | 0,8 |
| KNN | 0,594 | 0,582 | 0,562 | 0,822 | 0,9 |
| KNN + SMOTE | 0,609 | 0,602 | 0,821 | 0,819 | 1,0 |
| Random Forest | 0,615 | 0,554 | 0,481 | 0,840 | 11,5 |
| Random Forest + Balanced | 0,662 | 0,622 | 0,800 | 0,841 | 15,6 |
| Random Forest + SMOTE | 0,658 | 0,621 | 0,690 | 0,836 | 12,9 |
| SVM | 0,580 | 0,553 | 0,472 | 0,815 | 7,9 |
| SVM + Balanced | 0,624 | 0,616 | 0,803 | 0,828 | 14,5 |
| SVM + SMOTE | 0,625 | 0,623 | 0,765 | 0,831 | 23,2 |
| XGBoost | 0,611 | 0,576 | 0,515 | 0,843 | 4,0 |
| **XGBoost + Balanced** | **0,643** | **0,627** | **0,815** | **0,845** | **4,1** |
| XGBoost + SMOTE | 0,637 | 0,628 | 0,688 | 0,841 | 5,7 |
| XGBoost + umbral óptimo | 0,655 | 0,635 | 0,741 | 0,845 | 19,4 |
| MLP (mejor experimento: peso de clase, CV) | 0,637 | 0,617 | 0,771 | 0,835 | 31,6 |


**SMOTE y class_weight.** Tratar el desbalanceo mejora mucho a todos los modelos: el recall de la regresión logística pasa de 0,52 a 0,75-0,80, el de Random Forest de 0,48 a 0,69-0,80. Entre SMOTE y `class_weight` la diferencia es pequeña, pero `class_weight` es más rápido, no genera datos sintéticos y suele dar más recall.

**MLP (Keras).** Partimos de un modelo base (una capa de 16 neuronas) y hicimos 4 experimentos, cada uno para responder a una pregunta:

| Experimento | Por qué lo probamos | F1 val | Recall val |
|---|---|---|---|
| Base: 16 neuronas | Punto de partida | 0,537 | 0,472 |
| 1. Red grande (64-32-16) | ¿Más capas mejoran o la red memoriza? Memoriza: F1 train 0,82 frente a 0,49 en validación | 0,486 | 0,424 |
| 2. + Early stopping | La red grande memoriza, que pare sola en su mejor época | 0,519 | 0,436 |
| 3. + Dropout 30 % | Obligar a no depender de pocas neuronas | 0,539 | 0,469 |
| 4. + Peso de clase | Que fallar con quien abandona pese más, como `balanced` en los otros modelos | 0,615 | 0,748 |

El peso de clase es lo único que de verdad mejora la red. Aun así no supera a XGBoost, y tarda 8 veces más.

**Algo que no vimos en clase.** Probamos `TunedThresholdClassifierCV`, que busca el umbral de decisión que maximiza el F1 en lugar de usar 0,5. Es el modelo con mejor F1 (0,635), pero a cambio baja el recall (0,741 frente a 0,815) y es casi 5 veces más lento, así que no lo elegimos.

### Modelo elegido: XGBoost con `scale_pos_weight` (balanced)

- Tiene el **mayor recall entre los modelos con buen F1** (0,815) y el mejor AUC (0,845, empatado con el umbral óptimo).
- Su F1 (0,627) está dentro del margen de error del mejor (0,635; desviación típica entre pliegues de 0,007 a 0,013).
- Los modelos con algo más de recall (KNN + SMOTE, 0,821) tienen peor F1 y peor AUC, es decir, avisan de muchos clientes que no se iban.
- Entrena en 4 segundos y es compatible con SHAP (`TreeExplainer`), lo que permite explicar cada aviso.
- La regresión logística + Balanced es la alternativa más sencilla y queda muy cerca (recall 0,797, F1 0,618, AUC 0,835). Nos quedamos con XGBoost por el ligero margen en recall y AUC, que con casi 1.900 clientes que se van supone detectar unas decenas más.

### Qué variables pesan más (SHAP con validación)

SHAP calculado con el modelo entrenado en el 80 % del train y explicado sobre el 20 % de validación (nunca con test):

| # | Variable | Impacto medio | Efecto |
|---|---|---|---|
| 1 | `Contract_Month-to-month` | 0,61 | Sube el riesgo: sin permanencia, se puede ir cuando quiera |
| 2 | `tenure` | 0,44 | Menos antigüedad, más riesgo |
| 3 | `Contract_Two year` | 0,24 | Reduce el riesgo: ancla de fidelización |
| 4 | `InternetService_Fiber optic` | 0,22 | Sube el riesgo: cuota alta y más sensibilidad al precio |
| 5 | `PaymentMethod_Electronic check` | 0,19 | Sube el riesgo: menor vinculación que la domiciliación |


Estas son justo las variables que usan las reglas de negocio: el tipo de contrato y la antigüedad.

### Test (una sola vez, en la app)

El conjunto de test (705 clientes, el 10 % estratificado) no se ha usado para elegir modelo. Se evalúa una única vez, con el modelo elegido, en la app de Streamlit.

| Recall | Precisión | F1 | AUC |
|---|---|---|---|
| 0.775 | 0.503 | 0.611 | 0.848 |


**Qué significan los errores para la empresa**

- **Falso negativo** (el cliente se iba y el modelo no avisó): se pierde su facturación futura. Es el error caro, y el que intentamos minimizar con el recall.
- **Falso positivo** (avisamos de un cliente que se iba a quedar): cuesta una acción de retención innecesaria. Es más barato, pero si hay demasiados, el equipo pierde tiempo y se regalan descuentos sin necesidad. Las reglas lo limitan: solo el riesgo alto con perfil VIP o contrato mensual recibe una oferta fuerte.

## Las reglas de negocio

`src/reglas.py` traduce la probabilidad `p` y los datos del cliente en una decisión. Hay **10 reglas**, cada una con prioridad y porqué. Se evalúan encadenadas: las de riesgo (R2-R4) infieren el nivel de riesgo y las de decisión (R5-R10) lo consumen. Si saltan varias decisiones, gana la de mayor prioridad.

Umbrales de negocio: riesgo alto si `p ≥ 0,60`, medio si `0,40 ≤ p < 0,60`, bajo si `p < 0,40`; cliente fiel con 24 o más meses y factura alta desde 80 $/mes.

| Regla | Prioridad | Condición | Decisión / efecto |
|---|---|---|---|
| **R1 (seguridad)** | 10 | Cargos o antigüedad negativos, o `p` fuera de [0, 1] | `REVISAR FICHA (dato erróneo)`: se para todo |
| R2 | 1 | `p ≥ 0,60` | riesgo = alto |
| R3 | 1 | `0,40 ≤ p < 0,60` | riesgo = medio |
| R4 | 1 | `p < 0,40` | riesgo = bajo |
| R5 | 3 | Riesgo alto, ≥ 24 meses y cargo ≥ 80 $ | `LLAMADA VIP GESTOR` |
| R6 | 2 | Riesgo alto y contrato mensual | `EMAIL DESCUENTO 20%` |
| R7 | 2 | Riesgo medio y contrato mensual | `OFERTA CAMBIO PLAN ANUAL` |
| R8 | 1 | Riesgo bajo | `NO HACER NADA` |
| R9 (reserva) | 1 | Riesgo alto sin ser VIP ni contrato mensual | `LLAMADA AGENTE RETENCION` |
| R10 (reserva) | 1 | Riesgo medio con contrato de 1 o 2 años | `EMAIL SEGUIMIENTO` |

Si ninguna regla decide, el motor devuelve `REVISAR FICHA (sin regla aplicable)` como red de seguridad.

## Flujo de n8n

Streamlit envía por POST un JSON con la decisión, la probabilidad `p`, el riesgo, la regla que decide y su porqué, los datos del cliente y la fecha. En n8n, un nodo Webhook recibe el mensaje y una rama distinta ejecuta la acción de cada decisión.

| Decisión | Acción en n8n |
|---|---|
| `LLAMADA VIP GESTOR` | Añadir acción a un excel y Enviar a notion como tarea |
| `EMAIL DESCUENTO 20%` | Añadir acción a un excel y Enviar email con descuento |
| `OFERTA CAMBIO PLAN ANUAL` | Añadir acción a un excel y Enviar email con oferta de cambio de plan |
| `LLAMADA AGENTE RETENCION` | Añadir acción a un excel y Enviar a notion como tarea |
| `EMAIL SEGUIMIENTO` | Añadir acción a un excel y Enviar email de seguimiento |
| `NO HACER NADA` | Añadir acción a un excel |
| `REVISAR FICHA (...)` | Añadir acción a un excel y Enviar a notion como tarea |


## Qué aporta a la empresa

Estimación orientativa con el recall de validación (se actualizará con el de test):

| | |
|---|---|
| Dato de partida | Unos 1.870 clientes se dieron de baja, con una factura media de 64,9 $/mes |
| Suposición | 1 de cada 4 clientes avisados que iban a irse se queda tras la acción de retención |
| Cálculo | 1.870 × 0,81 ≈ 1.520 detectados → 1.520 ÷ 4 ≈ 380 retenidos → 380 × 64,9 $ × 12 meses |
| Mejora | **Unos 296.000 $ al año** en facturación que no se pierde |

La suposición de retención es ilustrativa; el valor real dependería de la tasa de éxito de cada acción.

## Limitaciones y próximos pasos

- Los datos de la tabla tienen muchos nulos (35 % en `tenure`, 21 % en `MonthlyCharges`) rellenados con la media; con datos reales completos el modelo podría mejorar.
- El modelo no sabe cuánto vale cada cliente ni cuánto cuesta cada acción. Un siguiente paso sería optimizar el umbral con costes reales.
- Habría que reentrenar el modelo cada trimestre y vigilar si cambia el perfil de los clientes.
- Los umbrales de las reglas (0,40, 0,60, 80 $, 24 meses) son decisiones de negocio y habría que ajustarlos con el equipo de retención.

## Estructura del proyecto

```
telco-churn/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                 telco_data.csv original
│   └── processed/           x_train, x_test, y_train, y_test
├── notebooks/
│   ├── 01_eda.ipynb         EDA, nulos y separación train/test
│   └── 02_modelos.ipynb     modelos, MLP, MLflow y SHAP
├── src/
│   ├── utils.py             pipeline de sklearn y variables nuevas
│   ├── reglas.py            reglas de negocio
│   └── n8n.py               envío de la decisión al webhook
├── app/
│   └── streamlit_app.py     aplicación
├── models/                  mejor_modelo.joblib (pipeline + XGBoost)
├── n8n/                     flujo.json
└── resultados/              capturas de MLflow, app y n8n
```

## Cómo ejecutarlo

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ver los experimentos (desde notebooks/, donde está modelosReto.db)
mlflow ui --backend-store-uri sqlite:///modelosReto.db

# Abrir la aplicación (con n8n en marcha en localhost:5678)
streamlit run app/streamlit_app.py
```

## Autoría

**Joseba Murua<br>**
**Claudia Garrido**

Proyecto del Curso de Especialización en Inteligencia Artificial y Big Data a · 2026-27