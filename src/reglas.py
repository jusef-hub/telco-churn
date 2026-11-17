"""Motor de reglas de negocio para retención de clientes (MIA · RA5).

Convierte la probabilidad de abandono ``p`` estimada por el modelo y los datos
del cliente en una acción comercial concreta.

Arquitectura en cuatro bloques:
    1. LÍMITES: umbrales y constantes definidos por el negocio.
    2. CONDICIONES: funciones ``si_Rx(d)`` que evalúan si se cumple cada regla.
    3. REGLAS: lista de tuplas ``(nombre, condición, acción, prioridad, porqué)``.
    4. MOTOR (``aplicar_reglas``):
        - Fase 1 (seguridad): si salta una regla de prioridad >= 10 (``R1``),
          detiene la evaluación y devuelve alerta de revisión.
        - Fase 2 (encadenamiento): evalúa las reglas en bucle hasta alcanzar
          un punto fijo. Las reglas ``R2``–``R4`` infieren el nivel de
          ``riesgo`` y las reglas ``R5``–``R10`` lo consumen para decidir la
          acción. Si saltan varias decisiones, prevalece la de mayor prioridad.
"""

# ---------------------------------------------------------------------------
# 1. LÍMITES Y UMBRALES DE NEGOCIO
# ---------------------------------------------------------------------------
LIMITE_ALTO = 0.60           # Probabilidad >= 60 % se considera riesgo alto
LIMITE_MEDIO = 0.40          # Probabilidad entre 40 % y 60 % se considera riesgo medio

CARGO_ALTO = 80.0            # Facturación mensual ($) a partir de la cual el cliente es de alto valor
TENURE_FIDELIDAD = 24        # Meses mínimos de permanencia para considerar al cliente fiel
PRIORIDAD_SEGURIDAD = 10     # Prioridad reservada para reglas de validación de datos


# ---------------------------------------------------------------------------
# 2. FUNCIONES AUXILIARES Y CONDICIONES DE DISPARO
# ---------------------------------------------------------------------------
def _n(d, clave):
    """Extrae un valor numérico de un diccionario de forma segura.

    Parámetros
    ----------
    d : dict
        Diccionario con los atributos del cliente y la probabilidad ``p``.
    clave : str
        Nombre del campo que se desea convertir a ``float``.

    Devuelve
    --------
    float o None
        Valor convertido a coma flotante, o ``None`` si la clave no existe,
        es ``NaN`` o no puede convertirse a número.
    """
    try:
        v = float(d.get(clave))
    except (TypeError, ValueError):
        return None
    return None if v != v else v  # v != v solo es cierto si v es NaN


def si_R1(d):
    """Evalúa R1 (seguridad): detecta valores imposibles en cargos, antigüedad o ``p``.

    Parámetros
    ----------
    d : dict
        Estado actual del caso (datos del cliente + probabilidad ``p``).

    Devuelve
    --------
    bool
        ``True`` si algún campo numérico es negativo o ``p`` está fuera de ``[0, 1]``.
    """
    for clave in ('MonthlyCharges', 'TotalCharges', 'tenure'):
        v = _n(d, clave)
        if v is not None and v < 0:
            return True
    p = _n(d, 'p')
    return p is None or not 0.0 <= p <= 1.0


def si_R2(d):
    """Evalúa R2: comprueba si la probabilidad de baja alcanza el umbral alto.

    Parámetros
    ----------
    d : dict
        Estado actual del caso con la clave ``p``.

    Devuelve
    --------
    bool
        ``True`` si ``p >= LIMITE_ALTO``.
    """
    p = _n(d, 'p')
    return p is not None and p >= LIMITE_ALTO


def si_R3(d):
    """Evalúa R3: comprueba si la probabilidad de baja está en el tramo medio.

    Parámetros
    ----------
    d : dict
        Estado actual del caso con la clave ``p``.

    Devuelve
    --------
    bool
        ``True`` si ``LIMITE_MEDIO <= p < LIMITE_ALTO``.
    """
    p = _n(d, 'p')
    return p is not None and LIMITE_MEDIO <= p < LIMITE_ALTO


def si_R4(d):
    """Evalúa R4: comprueba si la probabilidad de baja está por debajo del umbral medio.

    Parámetros
    ----------
    d : dict
        Estado actual del caso con la clave ``p``.

    Devuelve
    --------
    bool
        ``True`` si ``p < LIMITE_MEDIO``.
    """
    p = _n(d, 'p')
    return p is not None and p < LIMITE_MEDIO


def si_R5(d):
    """Evalúa R5: riesgo alto en cliente fiel (>= 24 meses) con facturación alta.

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si cumple las tres condiciones de cliente VIP en riesgo.
    """
    tenure, cargo = _n(d, 'tenure'), _n(d, 'MonthlyCharges')
    return (
        d.get('riesgo') == 'alto'
        and tenure is not None
        and tenure >= TENURE_FIDELIDAD
        and cargo is not None
        and cargo >= CARGO_ALTO
    )


def si_R6(d):
    """Evalúa R6: riesgo alto en cliente con contrato mensual (sin permanencia).

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si ``riesgo == 'alto'`` y ``Contract == 'Month-to-month'``.
    """
    return d.get('riesgo') == 'alto' and d.get('Contract') == 'Month-to-month'


def si_R7(d):
    """Evalúa R7: riesgo medio en cliente con contrato mensual.

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si ``riesgo == 'medio'`` y ``Contract == 'Month-to-month'``.
    """
    return d.get('riesgo') == 'medio' and d.get('Contract') == 'Month-to-month'


def si_R8(d):
    """Evalúa R8: cliente clasificado con riesgo bajo.

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si ``riesgo == 'bajo'``.
    """
    return d.get('riesgo') == 'bajo'


def si_R9(d):
    """Evalúa R9 (reserva): riesgo alto sin perfil VIP ni contrato mensual.

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si ``riesgo == 'alto'``. Al tener prioridad 1, solo gana si no
        saltan ``R5`` (prioridad 3) ni ``R6`` (prioridad 2).
    """
    return d.get('riesgo') == 'alto'


def si_R10(d):
    """Evalúa R10 (reserva): riesgo medio con contrato de permanencia (1 o 2 años).

    Parámetros
    ----------
    d : dict
        Estado actual del caso tras inferir la marca ``riesgo``.

    Devuelve
    --------
    bool
        ``True`` si ``riesgo == 'medio'``. Al tener prioridad 1, solo gana si no
        salta ``R7`` (prioridad 2).
    """
    return d.get('riesgo') == 'medio'


# ---------------------------------------------------------------------------
# 3. BASE DE CONOCIMIENTO (REGLAS PRIORIZADAS)
#    Formato: (nombre, condición, consecuente, prioridad, justificación)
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

    # Red de seguridad en caso de que ninguna regla produjera decisión
    if not decisiones:
        return {
            "decision": "REVISAR FICHA (sin regla aplicable)",
            "riesgo": d.get("riesgo"),
            "regla": None,
            "porque": "ninguna regla ha decidido",
            "disparadas": disparadas,
        }

    # Resolución de conflictos: gana la decisión con mayor prioridad (en empate, la primera)
    prio, nombre, decision, porque = max(decisiones, key=lambda x: x[0])
    return {
        "decision": decision,
        "riesgo": d.get("riesgo"),
        "regla": nombre,
        "porque": porque,
        "disparadas": disparadas,
    }