# ============================================================
#   PINTOS V8 – Capa 3 (Reglas Clínicas)
#   VETOS + SCORE SUAVIZADO (0.55 / 0.70 / 0.85)
# ============================================================

import numpy as np


# ------------------------------------------------------------
# VETOS (Líneas rojas, NO SHOCK pase lo que pase)
# ------------------------------------------------------------

def is_asystole(sig_250, amp_threshold=0.20):
    """
    VETO DURO:
    Si la amplitud es < 0.20 mV asumimos asistolia / silencio / ruido extremo.
    Un DEA jamás descarga aquí.
    """
    amp = np.max(sig_250) - np.min(sig_250)
    return amp < amp_threshold


def is_bad_sqi(feats, sqi_index=None, threshold=0.50):
    """
    Veto opcional basado en SQI (si no existe SQI → no se aplica).
    """
    if sqi_index is None:
        return False
    return feats[sqi_index] < threshold


# ------------------------------------------------------------
# SCORE (Evidencias acumulativas para decidir SHOCK)
# ------------------------------------------------------------

def calculate_shock_score(p_ens, df_hz, spectral_power, instability_score):
    """
    Puntaje V8 oficial.
    Corte de shock = 60 puntos.
    """

    score = 0

    # ---- BLOQUE A: Evidencia ML híbrida ----
    if p_ens > 0.85:
        score += 50
    elif p_ens > 0.70:
        score += 40
    elif p_ens > 0.55:
        score += 25

    # ---- BLOQUE B: Evidencias espectrales ----
    if 4.0 < df_hz < 8.0:     # Frecuencia dominante típica FV/TV
        score += 15

    if spectral_power > 0.60:   # Energía ventricular
        score += 15

    # ---- BLOQUE C: Inestabilidad (historia corta) ----
    if instability_score > 0.70:
        score += 20

    return score


# ------------------------------------------------------------
# DECISIÓN FINAL
# ------------------------------------------------------------

def decide_v8(sig_250, feats, v8_inputs):
    """
    Realiza la decisión SHOCK/NO_SHOCK del Pintos V8.
    Entradas:
        sig_250: ventana 250 Hz (8s)
        feats: features RF
        v8_inputs: dict con:
            p_rf, p_cnn, p_ens
            df_hz, spectral_power, instability_score

    Salida:
        ("SHOCK" | "NO_SHOCK", score_final)
    """

    p_ens = v8_inputs["p_ens"]
    df_hz = v8_inputs["df_hz"]
    spectral_power = v8_inputs["spectral_power"]
    instability_score = v8_inputs["instability_score"]

    # ====== 1. VETOS ======
    if is_asystole(sig_250):
        return "NO_SHOCK", 0

    # Aquí puedes activar más vetos (SQI, RCP…)
    # if is_bad_sqi(feats, sqi_index=sqi_index):
    #     return "NO_SHOCK", 0

    # ====== 2. SCORE ======
    score = calculate_shock_score(
        p_ens, df_hz, spectral_power, instability_score
    )

    # ====== 3. DECISIÓN FINAL ======
    if score >= 60:
        return "SHOCK", score

    return "NO_SHOCK", score