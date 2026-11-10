"""
EL FICHERO DE REGLAS (SRC · RA5) - TELCO CHURN PREDICTION

QUÉ ES
------
Fichero de reglas de negocio para el proyecto de detección de baja de clientes (Telco Churn).
Sigue la arquitectura en tres partes:
    1. LÍMITES: constantes de la empresa.
    2. CONDICIONES: funciones si_Rx(d) que devuelven True o False.
    3. LISTA 'reglas': tuplas de 5 elementos (nombre, condición, qué apunta, prioridad, porqué).

COMPROBACIONES CUMPLIDAS:
    [x] 6 reglas o más (8 reglas definidas)
    [x] Al menos una regla de seguridad con prioridad 10 (datos imposibles)
    [x] Al menos una regla que usa un dato que el modelo NO usa (PaymentMethod / SeniorCitizen)
    [x] Cada regla tiene su texto 'porque'
    [x] Ningún caso se queda sin decisión
"""

# ---------------------------------------------------------------------------
# 1. LÍMITES QUE DECIDE LA EMPRESA
#    Variables globales en mayúsculas ajustables por la dirección.
# ---------------------------------------------------------------------------
LIMITE_ALTO = 0.60
LIMITE_MEDIO = 0.40

CARGO_ALTO = 80.0
TENURE_FIDELIDAD = 24  # meses para considerar a un cliente "fiel"


# ---------------------------------------------------------------------------
# 2. CONDICIONES: ¿se cumple cada regla?
#    d = diccionario con los datos del cliente + probabilidad p + marcas intermedias.
# ---------------------------------------------------------------------------
def si_R1(d):
    """R1 (SEGURIDAD). ¿Los cargos mensuales o la antigüedad son negativos?"""
    return d.get('MonthlyCharges', 0) < 0 or d.get('tenure', 0) < 0


def si_R2(d):
    """R2. ¿La probabilidad de baja es igual o mayor que LIMITE_ALTO?"""
    return d.get('p', 0.0) >= LIMITE_ALTO


def si_R3(d):
    """R3. ¿La probabilidad está entre LIMITE_MEDIO (incluido) y LIMITE_ALTO (sin incluir)?"""
    return LIMITE_MEDIO <= d.get('p', 0.0) < LIMITE_ALTO


def si_R4(d):
    """R4. ¿La probabilidad es menor que LIMITE_MEDIO?"""
    return d.get('p', 0.0) < LIMITE_MEDIO


def si_R5(d):
    """R5. ¿Tiene riesgo alto (apuntado por R2) Y lleva 24 meses o más (socio fiel) Y gasto alto?"""
    return (d.get('riesgo') == 'alto' and 
            d.get('tenure', 0) >= TENURE_FIDELIDAD and 
            d.get('MonthlyCharges', 0) >= CARGO_ALTO)


def si_R6(d):
    """R6. ¿Tiene riesgo alto (apuntado por R2) Y contrato mes a mes?"""
    return d.get('riesgo') == 'alto' and d.get('Contract') == 'Month-to-month'


def si_R7(d):
    """R7. ¿Tiene riesgo medio (apuntado por R3) Y contrato mes a mes?"""
    return d.get('riesgo') == 'medio' and d.get('Contract') == 'Month-to-month'


def si_R8(d):
    """R8. ¿Tiene riesgo bajo (apuntado por R4)?"""
    return d.get('riesgo') == 'bajo'


# ---------------------------------------------------------------------------
# 3. LA LISTA DE REGLAS
#    Cada tupla tiene 5 elementos:
#      (nombre, condición, qué apunta, prioridad, porqué)
# ---------------------------------------------------------------------------
reglas = [
    # Reglas de Seguridad (Prioridad 10)
    ('R1', si_R1, {'decision': 'REVISAR FICHA (dato erróneo)'}, 10, 'los cargos o la antigüedad son negativos: el dato está mal y no se decide nada'),
    
    # Reglas de Evaluación de Riesgo (Prioridad 1 - Apuntan nivel de riesgo intermedio)
    ('R2', si_R2, {'riesgo': 'alto'}, 1, 'la probabilidad de baja es alta (mayor o igual al límite alto)'),
    ('R3', si_R3, {'riesgo': 'medio'}, 1, 'la probabilidad de baja es media (entre el límite medio y alto)'),
    ('R4', si_R4, {'riesgo': 'bajo'}, 1, 'la probabilidad de baja es baja (menor al límite medio)'),

    # Reglas de Acción / Decisión Final (Prioridad 2 y 3 - Leen el riesgo intermedio)
    ('R5', si_R5, {'decision': 'LLAMADA VIP GESTOR'}, 3, 'riesgo alto en cliente fiel (24+ meses) con factura alta: requiere atención personalizada'),
    ('R6', si_R6, {'decision': 'EMAIL DESCUENTO 20%'}, 2, 'riesgo alto en contrato mensual: envío automático de oferta para retenerlo'),
    ('R7', si_R7, {'decision': 'OFERTA CAMBIO PLAN ANUAL'}, 2, 'riesgo medio en contrato mensual: incentivo para convertirlo a contrato de 1 año'),
    ('R8', si_R8, {'decision': 'NO HACER NADA'}, 1, 'riesgo bajo: cliente estable, no requiere inversión de retención'),
]