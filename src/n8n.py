"""Cliente HTTP para el envío de decisiones al webhook de n8n (MIA · RA5).

Actúa como puente entre la aplicación de Streamlit (donde se calcula la
probabilidad de baja y se evalúan las reglas de negocio) y el flujo de
automatización en n8n encargado de ejecutar la acción comercial.
"""

import json
from datetime import datetime

import requests

# URL del nodo Webhook de n8n (modo test local)
WEBHOOK_URL = "http://localhost:5678/webhook-test/telco-churn"


def enviar_a_n8n(resultado, p, cliente, timeout=10):
    """Envía la decisión del motor de reglas a un webhook de n8n mediante POST JSON.

    Construye un payload estructurado con la decisión tomada, la probabilidad
    estimada, la trazabilidad de la regla activada, los datos del cliente y la
    marca temporal de ejecución.

    Parámetros
    ----------
    resultado : dict
        Diccionario devuelto por ``reglas.aplicar_reglas()`` con las claves
        ``decision``, ``riesgo``, ``regla`` y ``porque``.
    p : float
        Probabilidad de abandono (entre 0 y 1) estimada por el modelo.
    cliente : dict
        Datos del cliente (valores simples, convertibles a JSON).
    timeout : int
        Segundos de espera máxima.

    Devuelve
    --------
    (ok, mensaje) : bool y texto para enseñar en la app.
    """
    # Construcción del mensaje JSON que recibirá el nodo Webhook en n8n
    payload = {
        "decision": resultado["decision"],
        "p": round(float(p), 4),
        "riesgo": resultado["riesgo"],
        "regla": resultado["regla"],
        "porque": resultado["porque"],
        "cliente": cliente,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }

    try:
        # Se usa default=str para garantizar que cualquier tipo numpy/fecha sea serializable
        r = requests.post(
            WEBHOOK_URL,
            data=json.dumps(payload, default=str),
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        r.raise_for_status()
        return True, f"n8n respondió {r.status_code}"
    except requests.RequestException as e:
        return False, f"No se pudo enviar a n8n: {e}"