from typing import Dict, Any

def detect_pre_arrest_scenario(
    bpm: float,
    resp_pattern: str,   # 'POSSIBLE_AGONAL_BREATHING', 'SEVERE_BRADYPNEA', 'APNEA_OR_NO_BREATH', etc.
    score_caos: float,
    instability: float
) -> Dict[str, Any]:
    """
    Detecta el escenario 'Muerte Inminente / Gasping'.

    Condiciones:
      1. Corazón lento (< 50 bpm).
      2. Respiración ineficaz (Agónica, Apnea o Bradipnea Severa).
      3. Ritmo NO es FV todavía (score_caos bajo/medio).
    """
    # 1. Bradicardia relevante
    is_brady = bpm < 50.0

    # 2. Fallo respiratorio
    is_resp_failure = resp_pattern in [
        "POSSIBLE_AGONAL_BREATHING",
        "SEVERE_BRADYPNEA",
        "APNEA_OR_NO_BREATH",
    ]

    # 3. No estamos ya en “FV clara”
    is_not_vf = score_caos < 3

    if is_brady and is_resp_failure and is_not_vf:
        return {
            "detected": True,
            "mode": "RESPIRATORY_ALERT",
            "reason": "BRADICARDIA_AGONICA",
            "ui_action": "FORCE_CPR_PROMPT",
        }

    return {
        "detected": False,
        "mode": "STANDARD",
        "reason": "",
        "ui_action": "NONE",
    }

    def decision_final_con_mensajes(
    res_amp: dict,
    res_caos: dict,
    res_freq: dict,
    res_resp: dict,
) -> dict:
    """
    Capa final de decisión + mensajes para V10.
    Usa:
      - Scores de tus bloques (amp, caos, frecuencia, respiración)
      - Detección de pre-paro / respiración agónica
    Devuelve:
      - shock (bool)
      - ui_display (str)
      - voice_lines (list[str])
      - action_code (str)
      - debug_data (dict)
    """

    # --- 1. Scores básicos V10 ---
    s_amp = res_amp.get("score_amp_mv", 0)        # amplitud / asistolia
    s_caos = res_caos.get("score_caos", 0)        # caos FV/TV
    s_rate = res_freq.get("score_rate", 0)        # taqui/bradi
    s_resp = res_resp.get("score_resp_rate", 0)   # respiración (vetos / alertas)

    total_score = s_amp + s_caos + s_rate + s_resp
    bpm = float(res_freq.get("bpm", 0.0))

    instability = float(res_caos.get("instability", 0.0))
    sampen = float(res_caos.get("sampen", 0.0))

    resp_pattern = res_resp.get("resp_pattern", "NO_RESP")
    resp_rpm = float(res_resp.get("resp_rpm", 0.0))
    resp_conf = float(res_resp.get("resp_confidence", 0.0))

    # Flags secundarios
    is_asystole = s_amp <= -2
    is_noise = (sampen > 2.5) and (s_caos < 2)

    # --- 2. Detección de PRE-PARO / modo alerta respiratoria ---
    pre_arrest = detect_pre_arrest_scenario(
        bpm=bpm,
        resp_pattern=resp_pattern,
        score_caos=s_caos,
        instability=instability,
    )

    shock_advised = False
    ui_display = ""
    voice_lines: list[str] = []
    action_code = "MONITOR"

    # =========================================================
    # PRIORIDAD 1: ALERTA AGÓNICA / PRE-PARO (override de seguridad)
    # =========================================================
    if pre_arrest["detected"]:
        # NO se recomienda descarga; lo importante es empujar a RCP
        shock_advised = False
        ui_display = "⚠️ PELIGRO INMINENTE - INICIE RCP YA"
        # Frases cortas, claras:
        voice_lines = [
            "Análisis completado. No se recomienda descarga.",
            "Respiración ineficaz detectada.",
            "Inicie compresiones torácicas inmediatamente.",
        ]
        action_code = "START_CPR_URGENT"

    # =========================================================
    # PRIORIDAD 2: ESCENARIO SHOCKABLE (VF / TV)
    # =========================================================
    elif (total_score >= 2) and (not is_asystole):
        shock_advised = True
        # Diferenciamos TV muy rápida con algo de organización
        if bpm > 180 and s_caos < 0:
            # Taquicardia ventricular más organizada
            ui_display = "DESCARGA RECOMENDADA - TAQUICARDIA"
            voice_lines = [
                "Análisis completado. Ritmo rápido detectado.",
                "Descarga recomendada. No toque al paciente.",
            ]
        else:
            # Fibrilación ventricular / TV muy caótica
            ui_display = "DESCARGA RECOMENDADA"
            voice_lines = [
                "Análisis completado. Ritmo desfibrilable.",
                "Descarga recomendada. No toque al paciente.",
            ]

        action_code = "CHARGE_AND_SHOCK"

    # =========================================================
    # PRIORIDAD 3: ASISTOLIA (línea plana / amplitud muy baja)
    # =========================================================
    elif is_asystole:
        shock_advised = False
        ui_display = "NO DESCARGA - INICIE RCP"
        voice_lines = [
            "Análisis completado. No se recomienda descarga.",
            "No se detecta actividad eléctrica efectiva.",
            "Inicie RCP ahora.",
        ]
        action_code = "START_CPR"

    # =========================================================
    # PRIORIDAD 4: RUIDO / ARTEFACTO
    # =========================================================
    elif is_noise:
        shock_advised = False
        ui_display = "INTERFERENCIA - DETENGA EL MOVIMIENTO"
        voice_lines = [
            "Análisis interrumpido por interferencias.",
            "Detenga el movimiento y no toque al paciente.",
        ]
        action_code = "RETRY_ANALYSIS"

    # =========================================================
    # PRIORIDAD 5: RITMO NO SHOCKABLE CON RESPIRACIÓN NORMAL
    # =========================================================
    elif resp_pattern == "NORMAL_BREATHING" and 8.0 <= resp_rpm <= 24.0:
        shock_advised = False
        ui_display = "RITMO SEGURO - MONITORIZANDO"
        voice_lines = [
            "Análisis completado. No se recomienda descarga.",
            "El paciente respira de forma normal.",
            "Mantenga la vigilancia hasta la llegada de los servicios de emergencia.",
        ]
        action_code = "MONITOR"

    # =========================================================
    # PRIORIDAD 6: RITMO NO SHOCKABLE CON RESPIRACIÓN ANORMAL (NO AGÓNICA)
    # =========================================================
    else:
        shock_advised = False
        ui_display = "NO DESCARGA - RESPIRACIÓN ANORMAL"
        voice_lines = [
            "Análisis completado. No se recomienda descarga.",
            "El paciente respira, pero la respiración es anormal.",
            "Espere a los servicios de emergencia y vigile su estado.",
        ]
        action_code = "MONITOR_CLOSE"

    # --- 3. Salida estructurada ---
    return {
        "shock": bool(shock_advised),
        "ui_display": ui_display,
        "voice_lines": voice_lines,
        "action_code": action_code,
        "debug_data": {
            "total_score": float(total_score),
            "s_amp": float(s_amp),
            "s_caos": float(s_caos),
            "s_rate": float(s_rate),
            "s_resp": float(s_resp),
            "bpm": float(bpm),
            "resp_rpm": float(resp_rpm),
            "resp_pattern": resp_pattern,
            "pre_arrest_detected": bool(pre_arrest["detected"]),
            "pre_arrest_reason": pre_arrest["reason"],
            "instability": float(instability),
            "sampen": float(sampen),
        },
    }


como lo llamas o simplemente llamasresultado_final = decision_final_con_mensajes(
    res_amp=res_amp,
    res_caos=res_caos,
    res_freq=res_freq,
    res_resp=res_resp,
)

# Para el firmware:
shock        = resultado_final["shock"]
ui_display   = resultado_final["ui_display"]
voice_lines  = resultado_final["voice_lines"]
action_code  = resultado_final["action_code"]
debug_data   = resultado_final["debug_data"]




    ENGANCHE AL CEREBRO V10

    def cerebro_v10_con_qrs_y_axis(
    ecg_window: np.ndarray,
    fs: int = 250,
    resp_window: Optional[np.ndarray] = None,
    fs_resp: Optional[int] = 50,
) -> Dict[str, Any]:
    """
    Cerebro V10 con:
      - Velocímetro (FC)
      - CAOS
      - RESPIRACIÓN
      - QRS_WIDTH
      - AXIS (estabilidad/polimorfismo)
    """
    # 1) Velocímetro
    vel = bloque_velocimetro(ecg_window, fs)
    hr_bpm = vel.get("lpm", 0)

    # 2) CAOS
    caos = bloque_caos_v10_final(ecg_window, fs)
    score_caos = caos.get("score_caos", 0.0)
    instability = caos.get("instability", 0.0)

    # 3) RESPIRACIÓN
    if resp_window is not None and fs_resp is not None:
        resp = bloque_respiracion_v10(
            resp_window=resp_window,
            fs_resp=fs_resp,
            ecg_window=ecg_window,
            fs_ecg=fs,
            score_caos=score_caos,
            instability=instability,
        )
    else:
        # sin datos resp
        resp = {
            "score_resp_rate": 0,
            "source": "none",
            "resp_rpm": 0.0,
            "resp_confidence": 0.0,
            "resp_pattern": "NO_RESP",
        }

    # 4) QRS_WIDTH
    qrs = bloque_qrs_width_v10(
        ecg_window=ecg_window,
        fs=fs,
        hr_bpm=hr_bpm,
    )
    score_width = qrs.get("score_width", 0)

    # Si tu bloque QRS guarda picos, los pasas; si no, se detectan dentro de Axis:
    r_peaks_for_axis = qrs.get("r_peaks", None)

    # 5) AXIS (nuevo bloque)
    axis = bloque_axis_v10(
        ecg_window=ecg_window,
        fs=fs,
        qrs_peaks=r_peaks_for_axis,
    )
    score_axis = axis.get("score_axis", 0)

    # 6) Pesos de fusión
    scores = {
        "fc": vel.get("score_rate", 0),
        "caos": score_caos,
        "respiration": resp.get("score_resp_rate", 0),
        "qrs_width": score_width,
        "axis": score_axis,
    }

    weights = {
        "fc": 0.10,
        "caos": 0.25,
        "respiration": 0.20,
        "qrs_width": 0.30,  # QRS_WIDTH manda en TV vs SVT
        "axis": 0.15,       # Axis aporta polimorfismo / estabilidad
    }

    # 7) Score base
    base_score = 0.0 
    for k, v in scores.items():
        base_score += float(v) * float(weights.get(k, 0.0))

    final_score = base_score

    # 8) Regla de veto QRS estrecho (la que ya definimos)
    qrs_conf = qrs.get("confidence", 0.0) / 100.0  # si viene en %
    if (
        score_width <= -1 and      # QRS claramente estrecho
        qrs_conf > 0.6 and         # medida fiable
        instability < 7.0          # no FV clarísima
    ):
        # Probable SVT → limitamos hacia NO_SHOCK
        final_score = max(final_score, -1.0)

    # 9) Pequeño boost si Axis detecta POLYMORPHIC con buena confianza
    if axis.get("axis_pattern") == "POLYMORPHIC" and axis.get("confidence", 0.0) >= 70.0:
        # Si ya estamos en zona intermedia, empuja hacia shock
        if final_score >= 1.0:
            final_score += 0.5

    # 10) Decisión
    if final_score >= 2.5:
        decision = "SHOCK_ADVISED"
        reason = "Alta probabilidad de ritmo ventricular shockable."
    elif final_score >= 1.5:
        decision = "SHOCK_CONSIDER"
        reason = "Sospecha de arritmia peligrosa, valorar contexto clínico."
    elif final_score <= -1.5:
        decision = "NO_SHOCK"
        reason = "Baja probabilidad de ritmo shockable."
    else:
        decision = "NO_SHOCK_MONITOR"
        reason = "Ritmo probablemente no shockable, continuar monitorización."

    return {
        "final_decision": decision,
        "final_score": float(final_score),
        "decision_reason": reason,
        "components": {
            "velocity": vel,
            "caos": caos,
            "respiration": resp,
            "qrs_width": qrs,
            "axis": axis,
        },
        "scores": scores,
        "weights": weights,
    }
