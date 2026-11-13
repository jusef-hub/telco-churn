"""Envío de la decisión al webhook de n8n."""

import json
from datetime import datetime

import requests

WEBHOOK_URL = "http://localhost:5678/webhook/telco-churn"

def enviar_a_n8n(resultado, p, cliente, timeout=10):
    """Manda la decisión de las reglas a un webhook de n8n (POST con JSON).

    Parámetros
    ----------
    url : str
        URL del webhook (en n8n: nodo Webhook, método POST).
    resultado : dict
        Lo que devuelve reglas.aplicar_reglas().
    p : float
        Probabilidad de baja que dio el modelo.
    cliente : dict
        Datos del cliente (valores simples, convertibles a JSON).
    timeout : int
        Segundos de espera máxima.

    Devuelve
    --------
    (ok, mensaje) : bool y texto para enseñar en la app.
    """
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
        r = requests.post(WEBHOOK_URL, data=json.dumps(payload, default=str),
                        headers={"Content-Type": "application/json"}, timeout=timeout)
        r.raise_for_status()
        return True, f"n8n respondió {r.status_code}"
    except requests.RequestException as e:
        return False, f"No se pudo enviar a n8n: {e}"
