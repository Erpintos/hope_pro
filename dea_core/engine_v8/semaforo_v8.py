# dea_core/engine_v8/semaforo_v8.py
# ---------------------------------------------
# SEMÁFORO CLÍNICO PINTOS V8 (REGLAS DE ALTO NIVEL)
# ---------------------------------------------

from __future__ import annotations
import math
from typing import Tuple, Dict, Any


def _score_spectral(df_hz, rel_pow_4_10, spec_entropy_bits):
    score = 0
    motivo = []

    # DF 5–7 Hz = típico de FV coarse
    if 5.0 <= df_hz <= 7.0:
        score += 12
        motivo.append("DF_5_7")
    elif 4.0 <= df_hz <= 8.0:
        score += 8
        motivo.append("DF_4_8_parcial")

    # Potencia en banda 4–10 Hz
    if rel_pow_4_10 >= 0.60:
        score += 8
        motivo.append("BANDA_4_10_alta")
    elif rel_pow_4_10 >= 0.40:
        score += 4
        motivo.append("BANDA_4_10_media")

    # Entropía espectral (ruido vs caos organizado)
    if spec_entropy_bits < 4.0:
        score += 5
        motivo.append("ENTROPIA_baja")
    elif spec_entropy_bits < 5.0:
        score += 2
        motivo.append("ENTROPIA_media")

    return score, motivo


def _score_amplitude(amp_pp):
    score = 0
    motivo = []

    # Ojo: el umbral depende de la unidad real. Ajustaremos en pruebas.
    if amp_pp >= 1.2:
        score += 12
        motivo.append("AMP_muy_alta")
    elif amp_pp >= 0.8:
        score += 8
        motivo.append("AMP_alta")
    elif amp_pp >= 0.3:
        score += 3
        motivo.append("AMP_moderada")
    else:
        motivo.append("AMP_baja")

    return score, motivo


def _score_ml(p_rf, p_cnn, p_ens):
    score = 0
    motivo = []

    if p_ens >= 0.8:
        score += 15
        motivo.append("ENS_muy_alto")
    elif p_ens >= 0.6:
        score += 8
        motivo.append("ENS_alto")
    elif p_ens >= 0.4:
        score += 3
        motivo.append("ENS_medio")

    # RF “profe”
    if p_rf >= 0.8:
        score += 5
        motivo.append("RF_confianza_alta")
    elif p_rf >= 0.6:
        score += 2
        motivo.append("RF_confianza_media")

    # CNN “talento”
    if p_cnn >= 0.8:
        score += 5
        motivo.append("CNN_confianza_alta")
    elif p_cnn >= 0.6:
        score += 2
        motivo.append("CNN_confianza_media")

    return score, motivo


def _update_instability(inst_prev, df_hz, rel_pow_4_10, spec_entropy_bits, shock_like):
    """
    Historial de inestabilidad 0–100.
      - Sube si el patrón “suena a problema”.
      - Baja si la señal parece normal.
    """
    inst = float(inst_prev)

    # Subida si hay “ambiente” de FV o taquiarritmia
    if shock_like:
        inst += 10.0
    else:
        # Basado en espectral
        if 5.0 <= df_hz <= 7.0 or rel_pow_4_10 > 0.5:
            inst += 4.0
        elif rel_pow_4_10 > 0.3:
            inst += 2.0
        else:
            inst -= 4.0  # se estabiliza

    # Entropía muy alta → probablemente ruido → no subimos tanto
    if spec_entropy_bits > 5.5:
        inst -= 3.0

    inst = max(0.0, min(100.0, inst))
    return inst


def semaforo_v8_decision(
    *,
    amp_pp: float,
    df_hz: float,
    rel_pow_4_10: float,
    spec_entropy_bits: float,
    p_rf: float,
    p_cnn: float,
    p_ens: float,
    sqi: float,
    rcp_detected: bool,
    impedance_ohms: float | None,
    instability_prev: float,
    state_prev: str = "GREEN",
) -> Tuple[str, str, float, float, Dict[str, Any]]:
    """
    Núcleo del SEMÁFORO V8.

    Entradas (por ventana de 8 s):
      - amp_pp, df_hz, rel_pow_4_10, spec_entropy_bits : features V8
      - p_rf, p_cnn, p_ens                             : probabilidades ML
      - sqi                                           : 0..1
      - rcp_detected                                  : True/False
      - impedance_ohms                                : puede ser None si no hay canal Z aún
      - instability_prev                              : 0..100
      - state_prev                                    : 'GREEN'/'YELLOW'/'RED'

    Salidas:
      - decision  : 'SHOCK_ADVISED' / 'NO_SHOCK' / 'ANALYZE'
      - state_new : 'GREEN' / 'YELLOW' / 'RED'
      - instability_new : float
      - score_total     : 0..100 aprox
      - debug           : dict con todos los detalles
    """

    debug: Dict[str, Any] = {}

    # 0) Filtros de seguridad absolutos
    if rcp_detected:
        return "ANALYZE", "YELLOW", instability_prev, 0.0, {
            "motivo": "RCP_DETECTADA",
            "hard_block": True,
        }

    if sqi < 0.3:
        return "ANALYZE", "YELLOW", instability_prev, 0.0, {
            "motivo": "SQI_BAJO",
            "hard_block": True,
        }

    if impedance_ohms is not None:
        if not (30.0 <= impedance_ohms <= 300.0):
            return "ANALYZE", "YELLOW", instability_prev, 0.0, {
                "motivo": "IMPEDANCIA_ANORMAL",
                "hard_block": True,
            }

    # 1) Puntuaciones por dimensión
    sc_spec, mot_spec = _score_spectral(df_hz, rel_pow_4_10, spec_entropy_bits)
    sc_amp, mot_amp = _score_amplitude(amp_pp)
    sc_ml, mot_ml = _score_ml(p_rf, p_cnn, p_ens)

    score_total = sc_spec + sc_amp + sc_ml
    score_total = float(max(0.0, min(100.0, score_total)))

    debug["sc_spec"] = sc_spec
    debug["sc_amp"] = sc_amp
    debug["sc_ml"] = sc_ml
    debug["mot_spec"] = mot_spec
    debug["mot_amp"] = mot_amp
    debug["mot_ml"] = mot_ml
    debug["score_total_raw"] = score_total

    # 2) Actualizar instability_score
    shock_like = (p_ens >= 0.7) or (df_hz >= 4.5 and rel_pow_4_10 > 0.5)
    instability_new = _update_instability(
        instability_prev,
        df_hz,
        rel_pow_4_10,
        spec_entropy_bits,
        shock_like,
    )
    debug["instability_prev"] = instability_prev
    debug["instability_new"] = instability_new

    # 3) Histéresis de estado (para no parpadear)
    state_new = state_prev

    if state_prev == "GREEN":
        if score_total >= 70 or (score_total >= 60 and instability_new > 50):
            state_new = "RED"
        elif score_total >= 40 or instability_new > 30:
            state_new = "YELLOW"

    elif state_prev == "YELLOW":
        if score_total >= 75 or instability_new > 60:
            state_new = "RED"
        elif score_total < 30 and instability_new < 30:
            state_new = "GREEN"

    elif state_prev == "RED":
        # para salir de ROJO pedimos varias ventanas “buenas”
        if score_total < 40 and instability_new < (instability_prev - 10):
            state_new = "YELLOW"

    # 4) Decisión final
    decision = "NO_SHOCK"
    if state_new == "RED":
        if score_total >= 80 and instability_new >= 40 and p_ens >= 0.6:
            decision = "SHOCK_ADVISED"
        else:
            decision = "ANALYZE"
    elif state_new == "YELLOW":
        decision = "ANALYZE"
    else:
        decision = "NO_SHOCK"

    debug["state_prev"] = state_prev
    debug["state_new"] = state_new
    debug["decision"] = decision

    return decision, state_new, instability_new, score_total, debug