"""
EL FICHERO DE REGLAS (SRC · RA5) - TELCO CHURN PREDICTION

Arquitectura en tres partes:
    1. LÍMITES: constantes de la empresa.
    2. CONDICIONES: funciones si_Rx(d) que devuelven True o False.
    3. LISTA 'reglas': tuplas (nombre, condición, qué apunta, prioridad, porqué)
       + el motor aplicar_reglas(), que las ejecuta.

CÓMO SE EJECUTAN (motor aplicar_reglas)
    - Fase 1 (seguridad): si salta una regla de prioridad 10, se para y no se decide nada más.
    - Fase 2 (encadenado): se evalúan las demás reglas varias vueltas hasta que no salte
      ninguna nueva. Las reglas R2-R4 apuntan un 'riesgo' y las R5-R10 lo leen.
    - Si varias reglas proponen una 'decision', gana la de MAYOR prioridad.

COMPROBACIONES:
    [x] 6 reglas o más (10 reglas)
    [x] Regla de seguridad con prioridad 10 (datos imposibles)
    [x] Cada regla tiene su texto 'porque'
    [x] Ningún caso se queda sin decisión (R9 y R10 son las reglas de reserva)
"""

# ---------------------------------------------------------------------------
# 1. LÍMITES QUE DECIDE LA EMPRESA
# ---------------------------------------------------------------------------
LIMITE_ALTO = 0.60
LIMITE_MEDIO = 0.40

CARGO_ALTO = 80.0
TENURE_FIDELIDAD = 24  # meses para considerar a un cliente "fiel"
PRIORIDAD_SEGURIDAD = 10


# ---------------------------------------------------------------------------
# 2. CONDICIONES: ¿se cumple cada regla?
#    d = diccionario con los datos del cliente + probabilidad 'p' + marcas ('riesgo').
# ---------------------------------------------------------------------------
def _n(d, clave):
    """Devuelve d[clave] como float, o None si falta o es nulo (NaN/None/texto)."""
    try:
        v = float(d.get(clave))
    except (TypeError, ValueError):
        return None
    return None if v != v else v  # v != v solo es cierto si v es NaN


def si_R1(d):
    """R1 (SEGURIDAD). ¿Hay cargos o antigüedad negativos, o una p imposible (fuera de 0-1)?"""
    for clave in ('MonthlyCharges', 'TotalCharges', 'tenure'):
        v = _n(d, clave)
        if v is not None and v < 0:
            return True
    p = _n(d, 'p')
    return p is None or not 0.0 <= p <= 1.0


def si_R2(d):
    """R2. ¿La probabilidad de baja es igual o mayor que LIMITE_ALTO?"""
    p = _n(d, 'p')
    return p is not None and p >= LIMITE_ALTO


def si_R3(d):
    """R3. ¿La probabilidad está entre LIMITE_MEDIO (incluido) y LIMITE_ALTO (sin incluir)?"""
    p = _n(d, 'p')
    return p is not None and LIMITE_MEDIO <= p < LIMITE_ALTO


def si_R4(d):
    """R4. ¿La probabilidad es menor que LIMITE_MEDIO?"""
    p = _n(d, 'p')
    return p is not None and p < LIMITE_MEDIO


def si_R5(d):
    """R5. ¿Riesgo alto Y 24 meses o más (socio fiel) Y gasto alto?"""
    tenure, cargo = _n(d, 'tenure'), _n(d, 'MonthlyCharges')
    return (d.get('riesgo') == 'alto'
            and tenure is not None and tenure >= TENURE_FIDELIDAD
            and cargo is not None and cargo >= CARGO_ALTO)


def si_R6(d):
    """R6. ¿Riesgo alto Y contrato mes a mes?"""
    return d.get('riesgo') == 'alto' and d.get('Contract') == 'Month-to-month'


def si_R7(d):
    """R7. ¿Riesgo medio Y contrato mes a mes?"""
    return d.get('riesgo') == 'medio' and d.get('Contract') == 'Month-to-month'


def si_R8(d):
    """R8. ¿Riesgo bajo?"""
    return d.get('riesgo') == 'bajo'


def si_R9(d):
    """R9 (RESERVA). ¿Riesgo alto? Solo gana si no salta R5 ni R6 (prioridad menor)."""
    return d.get('riesgo') == 'alto'


def si_R10(d):
    """R10 (RESERVA). ¿Riesgo medio? Solo gana si no salta R7 (prioridad menor)."""
    return d.get('riesgo') == 'medio'


# ---------------------------------------------------------------------------
# 3. LA LISTA DE REGLAS
#      (nombre, condición, qué apunta, prioridad, porqué)
# ---------------------------------------------------------------------------
reglas = [
    # Seguridad (prioridad 10)
    ('R1', si_R1, {'decision': 'REVISAR FICHA (dato erróneo)'}, 10,
     'hay cargos o antigüedad negativos, o una probabilidad imposible: el dato está mal y no se decide nada'),

    # Evaluación de riesgo (prioridad 1: solo apuntan un nivel intermedio)
    ('R2', si_R2, {'riesgo': 'alto'}, 1, 'la probabilidad de baja es alta (mayor o igual al límite alto)'),
    ('R3', si_R3, {'riesgo': 'medio'}, 1, 'la probabilidad de baja es media (entre el límite medio y el alto)'),
    ('R4', si_R4, {'riesgo': 'bajo'}, 1, 'la probabilidad de baja es baja (menor al límite medio)'),

    # Decisión final (leen el riesgo; si hay varias, gana la prioridad más alta)
    ('R5', si_R5, {'decision': 'LLAMADA VIP GESTOR'}, 3,
     'riesgo alto en cliente fiel (24+ meses) con factura alta: requiere atención personalizada'),
    ('R6', si_R6, {'decision': 'EMAIL DESCUENTO 20%'}, 2,
     'riesgo alto en contrato mensual: oferta automática para retenerlo'),
    ('R7', si_R7, {'decision': 'OFERTA CAMBIO PLAN ANUAL'}, 2,
     'riesgo medio en contrato mensual: incentivo para pasarlo a contrato de 1 año'),
    ('R8', si_R8, {'decision': 'NO HACER NADA'}, 1,
     'riesgo bajo: cliente estable, no requiere inversión de retención'),

    # Reglas de reserva: cubren los casos que R5-R7 dejan sin decisión
    ('R9', si_R9, {'decision': 'LLAMADA AGENTE RETENCION'}, 1,
     'riesgo alto sin ser cliente VIP ni de contrato mensual: un agente lo contacta'),
    ('R10', si_R10, {'decision': 'EMAIL SEGUIMIENTO'}, 1,
     'riesgo medio con contrato de 1 o 2 años: basta un email de seguimiento'),
]


# ---------------------------------------------------------------------------
# 4. EL MOTOR
# ---------------------------------------------------------------------------
def aplicar_reglas(datos):
    """Convierte los datos de un cliente (con su probabilidad 'p') en una decisión.

    Parámetros
    ----------
    datos : dict
        Datos del cliente + la clave 'p' (probabilidad de baja del modelo).

    Devuelve
    --------
    dict con:
        decision    : texto de la acción (lo que recibe n8n)
        riesgo      : 'alto' / 'medio' / 'bajo' (None si saltó la seguridad)
        regla       : nombre de la regla que decide
        porque      : explicación de la regla que decide
        disparadas  : lista de dicts (regla, prioridad, porque) con todas las que saltaron
    """
    d = dict(datos)

    # Fase 1: seguridad. Si salta, se para aquí.
    for nombre, cond, apunta, prio, porque in reglas:
        if prio >= PRIORIDAD_SEGURIDAD and cond(d):
            return {'decision': apunta['decision'], 'riesgo': None, 'regla': nombre,
                    'porque': porque,
                    'disparadas': [{'regla': nombre, 'prioridad': prio, 'porque': porque}]}

    # Fase 2: encadenado hasta que no salte ninguna regla nueva.
    disparadas, decisiones, hechas = [], [], set()
    cambio = True
    while cambio:
        cambio = False
        for nombre, cond, apunta, prio, porque in reglas:
            if nombre in hechas or prio >= PRIORIDAD_SEGURIDAD or not cond(d):
                continue
            hechas.add(nombre)
            cambio = True
            disparadas.append({'regla': nombre, 'prioridad': prio, 'porque': porque})
            for clave, valor in apunta.items():
                if clave == 'decision':
                    decisiones.append((prio, nombre, valor, porque))
                else:
                    d[clave] = valor

    if not decisiones:  # red de seguridad: no debería pasar
        return {'decision': 'REVISAR FICHA (sin regla aplicable)', 'riesgo': d.get('riesgo'),
                'regla': None, 'porque': 'ninguna regla ha decidido', 'disparadas': disparadas}

    prio, nombre, decision, porque = max(decisiones, key=lambda x: x[0])  # empate: la primera
    return {'decision': decision, 'riesgo': d.get('riesgo'), 'regla': nombre,
            'porque': porque, 'disparadas': disparadas}
