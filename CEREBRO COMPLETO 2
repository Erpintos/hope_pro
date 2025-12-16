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


BLOQUE QRS_ WIDTH V10 

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

def _preprocess_ecg_for_qrs(ecg_window: np.ndarray, fs: int) -> np.ndarray:
    """
    Preprocesado para QRS:
      - Quitar línea base (restar mediana).
      - Filtro pasa banda 5–25 Hz aprox (banda QRS).
    """
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs * 3:
        return w

    # Quitar línea base (mediana)
    w = w - np.median(w)

    # Filtro pasa banda 5–25 Hz
    nyq = 0.5 * fs
    low = 5.0 / nyq
    high = 25.0 / nyq
    try:
        b, a = butter(2, [low, high], btype="band")
        w_f = filtfilt(b, a, w)
    except Exception:
        # Fallback: sin filtrar si falla
        w_f = w

    return w_f


def _measure_width_on_template(template: np.ndarray, fs: int) -> tuple[float, float]:
    """
    Mide el ancho del QRS sobre un template:
      - Umbral dinámico según SNR.
      - Devuelve (width_ms, snr_aproximado).
    """
    if template.size < 10:
        return 0.0, 0.0

    # Amplitud pico y ruido aproximado
    max_val = float(np.max(template))
    med_val = float(np.median(template))
    amp_qrs = max_val - med_val

    noise = np.median(np.abs(template - med_val)) + 1e-6
    snr = amp_qrs / noise  # SNR aproximado

    # Umbral dinámico: señal ruidosa → umbral más alto
    if snr < 3.0:
        thr_factor = 0.25  # 25% si hay ruido
    else:
        thr_factor = 0.15  # 15% en señal decente

    threshold = med_val + thr_factor * amp_qrs

    center_idx = template.size // 2

    # Buscar ONSET hacia la izquierda
    onset = center_idx
    for i in range(center_idx, -1, -1):
        if template[i] < threshold:
            onset = i
            break

    # Buscar OFFSET hacia la derecha
    offset = center_idx
    for i in range(center_idx, template.size):
        if template[i] < threshold:
            offset = i
            break

    width_samples = max(1, offset - onset)
    width_ms = (width_samples / fs) * 1000.0

    return float(width_ms), float(snr)


def _compute_qrs_width_basic(
    ecg_window: np.ndarray,
    fs: int,
    instability: float | None = None,
    score_caos: float | None = None,
) -> dict:
    """
    Núcleo del cálculo de QRS_WIDTH con plantilla mediana.

    NOTA: aquí NO se aplica todavía el mapeo a score_width, sólo
    medimos ancho + confianza.
    """
    w_raw = np.asarray(ecg_window, dtype=float)

    # Skip en FV / caos muy alto
    if instability is not None and instability >= 7.0:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": 0,
            "cv_width": 0.0,
            "snr_global": 0.0,
            "clinical_interpretation": "No se estima QRS_WIDTH en ritmo altamente caótico (sospecha de FV).",
        }
    if score_caos is not None and score_caos >= 2.0:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": 0,
            "cv_width": 0.0,
            "snr_global": 0.0,
            "clinical_interpretation": "No se estima QRS_WIDTH en ritmos claramente fibrilatorios.",
        }

    if w_raw.size < fs * 3:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": 0,
            "cv_width": 0.0,
            "snr_global": 0.0,
            "clinical_interpretation": "Ventana ECG demasiado corta para estimar QRS_WIDTH de forma fiable.",
        }

    # Preprocesado
    w = _preprocess_ecg_for_qrs(w_raw, fs)
    abs_w = np.abs(w)

    # Detección de picos R aproximados
    height_th = np.percentile(abs_w, 85)
    min_dist = int(0.25 * fs)  # ≈ 250 ms
    peaks, _ = find_peaks(abs_w, height=height_th, distance=min_dist)

    if peaks.size < 3:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": int(peaks.size),
            "cv_width": 0.0,
            "snr_global": 0.0,
            "clinical_interpretation": "Demasiados pocos QRS detectados para estimar ancho medio.",
        }

    # Construcción de plantilla por mediana con recentrado estricto
    win_samples = int(0.150 * fs)  # ±150 ms
    snippets = []

    for p in peaks:
        # Buscar máximo local alrededor del pico detectado para recentrar
        local_radius = int(0.04 * fs)  # ±40 ms
        start_local = max(0, p - local_radius)
        end_local = min(abs_w.size, p + local_radius)
        local_seg = abs_w[start_local:end_local]
        if local_seg.size == 0:
            continue
        local_max_idx = int(np.argmax(local_seg))
        r_idx = start_local + local_max_idx  # R-peak alineado

        if r_idx - win_samples < 0 or r_idx + win_samples >= abs_w.size:
            continue

        seg = abs_w[r_idx - win_samples : r_idx + win_samples]
        # Normalizar a base cero para evitar offset
        seg = seg - np.min(seg)
        snippets.append(seg)

    if len(snippets) < 3:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": len(snippets),
            "cv_width": 0.0,
            "snr_global": 0.0,
            "clinical_interpretation": "No hay suficientes latidos válidos para plantilla QRS fiable.",
        }

    snippets_arr = np.vstack(snippets)
    template = np.median(snippets_arr, axis=0)

    # Medir ancho en template
    width_ms_template, snr_template = _measure_width_on_template(template, fs)

    # Medir ancho por latido individual (para CV)
    widths = []
    for seg in snippets_arr:
        w_ms, _ = _measure_width_on_template(seg, fs)
        if 20.0 <= w_ms <= 300.0:
            widths.append(w_ms)

    widths = np.array(widths, dtype=float)
    n_complexes = int(widths.size)

    if n_complexes < 3 or width_ms_template <= 0.0:
        return {
            "qrs_width_ms": 0.0,
            "confidence": 0.0,
            "classification": "UNCERTAIN",
            "n_complexes": n_complexes,
            "cv_width": 0.0,
            "snr_global": float(snr_template),
            "clinical_interpretation": "Ancho QRS indeterminado (poca consistencia entre latidos).",
        }

    mean_w = float(np.mean(widths))
    std_w = float(np.std(widths))
    cv_width = float(std_w / mean_w) if mean_w > 0 else 1.0

    # Clamp fisiológico sobre el valor final
    width_ms = float(np.clip(width_ms_template, 40.0, 200.0))

    # Cálculo de confianza global
    #  - nº de complejos
    if n_complexes >= 8:
        count_score = 1.0
    elif n_complexes >= 3:
        count_score = 0.3 + 0.7 * (n_complexes - 3) / 5.0  # 3→0.3, 8→1.0
    else:
        count_score = 0.1

    #  - variabilidad de ancho
    var_score = max(0.0, 1.0 - min(cv_width, 1.0))  # CV bajo → score alto

    #  - SNR
    snr_score = min(1.0, snr_template / 5.0)  # SNR≈5 → 1.0

    conf = 0.4 * count_score + 0.3 * var_score + 0.3 * snr_score
    conf_pct = float(np.clip(conf * 100.0, 0.0, 100.0))

    # Clasificación según ancho
    classification = "UNCERTAIN"
    if conf_pct >= 40.0:
        if width_ms < 100.0:
            classification = "NARROW"
        elif width_ms < 120.0:
            classification = "NARROW"
        elif width_ms < 140.0:
            classification = "BORDERLINE"
        elif width_ms < 160.0:
            classification = "WIDE"
        else:
            classification = "VERY_WIDE"

    # Interpretación clínica breve
    if classification == "NARROW":
        interp = f"QRS estrecho (~{width_ms:.0f} ms), origen supraventricular muy probable."
    elif classification == "BORDERLINE":
        interp = f"QRS en zona gris (~{width_ms:.0f} ms), puede ser supraventricular con bloqueo o ventricular lento."
    elif classification == "WIDE":
        interp = f"QRS ancho (~{width_ms:.0f} ms), alta sospecha de origen ventricular."
    elif classification == "VERY_WIDE":
        interp = f"QRS muy ancho (~{width_ms:.0f} ms), patrón compatible con taquicardia ventricular."
    else:
        interp = "Ancho QRS indeterminado o de baja confianza."

    return {
        "qrs_width_ms": width_ms,
        "confidence": conf_pct,   # 0–100
        "classification": classification,
        "n_complexes": n_complexes,
        "cv_width": cv_width,
        "snr_global": float(snr_template),
        "clinical_interpretation": interp,
    }


def _score_qrs_width_v10(qrs_result: dict, hr_bpm: float | None = None) -> int:
    """
    Mapea ancho QRS a score_width V10:
      -2 a +2 según ancho y confianza.
    """
    width = float(qrs_result.get("qrs_width_ms", 0.0))
    conf = float(qrs_result.get("confidence", 0.0)) / 100.0
    classification = qrs_result.get("classification", "UNCERTAIN")

    if conf < 0.4 or classification == "UNCERTAIN":
        return 0

    # Score base por ancho
    if width < 100.0:
        score = -2
    elif width < 120.0:
        score = -1
    elif width < 140.0:
        score = 0
    elif width < 160.0:
        score = +1
    else:
        score = +2   # Reservamos +3 para futuras versiones

    # Pequeño ajuste por FC alta en QRS ancho
    if hr_bpm is not None and hr_bpm > 150 and score >= 1:
        score = min(2, score + 1)  # nunca > +2

    # Ajuste por confianza moderada (entre 40% y 70%)
    if 0.4 <= conf < 0.7:
        score = int(np.sign(score) * max(0, int(abs(score) * conf)))

    return int(score)


def bloque_qrs_width_v10(
    ecg_window: np.ndarray,
    fs: int = 250,
    hr_bpm: float | None = None,
    instability: float | None = None,
    score_caos: float | None = None,
) -> dict:
    """
    Bloque QRS_WIDTH V10 listo para el cerebro.
    """
    base = _compute_qrs_width_basic(
        ecg_window=ecg_window,
        fs=fs,
        instability=instability,
        score_caos=score_caos,
    )

    score_width = _score_qrs_width_v10(base, hr_bpm=hr_bpm)

    result = {
        "qrs_width_ms": base["qrs_width_ms"],
        "confidence": base["confidence"],      # 0–100
        "classification": base["classification"],
        "score_width": int(score_width),
        "n_complexes": base["n_complexes"],
        "cv_width": base["cv_width"],
        "snr_global": base["snr_global"],
        "clinical_interpretation": base["clinical_interpretation"],
    }

    return result

    y engancharlo al cerebro V10

    def decision_algoritmo_v10(
    ecg_window: np.ndarray,
    fs_ecg: int,
    resp_window: np.ndarray | None = None,
    fs_resp: int | None = None,
    logger=None,
) -> dict:
    """
    Cerebro V10 (versión compacta) con bloque QRS_WIDTH integrado.
    """
    # 1. Bloques básicos
    res_freq = bloque_velocimetro(ecg_window, fs_ecg)          # lpm, score_rate
    res_caos = bloque_caos_v10_final(ecg_window, fs_ecg)       # score_caos, instability, ...
    res_resp = bloque_respiracion_v10(
        resp_window=resp_window,
        fs_resp=fs_resp,
        ecg_window=ecg_window,
        fs_ecg=fs_ecg,
        score_caos=res_caos.get("score_caos", 0.0),
        instability=res_caos.get("instability", 0.0),
    )
    res_amp = bloque_amplitud_v10(ecg_window, fs_ecg)          # score_amp_mv

    # 2. Bloque QRS_WIDTH V10 (nuevo)
    hr_bpm = float(res_freq.get("lpm", 0.0))
    res_qrs = bloque_qrs_width_v10(
        ecg_window=ecg_window,
        fs=fs_ecg,
        hr_bpm=hr_bpm,
        instability=res_caos.get("instability", None),
        score_caos=res_caos.get("score_caos", None),
    )

    # 3. Sumas de scores
    s_amp = float(res_amp.get("score_amp_mv", 0.0))
    s_rate = float(res_freq.get("score_rate", 0.0))
    s_caos = float(res_caos.get("score_caos", 0.0))
    s_resp = float(res_resp.get("score_resp_rate", 0.0))
    s_qrs = float(res_qrs.get("score_width", 0))

    score_global = s_amp + s_rate + s_caos + s_resp + s_qrs

    # 4. Aplicar veto QRS estrecho (clave para SVT/FA rápida)
    score_global = aplicar_veto_qrs_estrecho(
        score_global=score_global,
        qrs_score=int(s_qrs),
        qrs_conf=res_qrs.get("confidence", 0.0) / 100.0,
        instability=res_caos.get("instability", 0.0),
        score_caos=s_caos,
        logger=logger,
    )

    # 5. Decisión base (tus umbrales)
    if score_global >= 2.0:
        decision = "SHOCK_ADVISED"
    elif score_global <= -1.5:
        decision = "NO_SHOCK"
    else:
        decision = "NO_SHOCK_MONITOR"

    return {
        "decision": decision,
        "score_global": score_global,
        "scores": {
            "amp": s_amp,
            "rate": s_rate,
            "caos": s_caos,
            "resp": s_resp,
            "qrs_width": s_qrs,
        },
        "qrs_block": res_qrs,
        "debug": {
            "hr_bpm": hr_bpm,
            "instability": res_caos.get("instability", 0.0),
            "qrs_classification": res_qrs.get("classification"),
            "qrs_interpretation": res_qrs.get("clinical_interpretation"),
        },
    }

    BLOQUE Axis

    import numpy as np
from scipy.signal import find_peaks
from typing import Optional, Dict, Any


def _extraer_qrs_snippets_para_axis(
    ecg_window: np.ndarray,
    fs: int,
    r_peaks: Optional[np.ndarray] = None,
    win_ms: int = 200,
) -> Dict[str, Any]:
    """
    Reutiliza picos R existentes (ideal) o detecta unos sencillos.
    Devuelve los snippets crudos y normalizados para análisis Axis.
    """
    w = np.asarray(ecg_window, dtype=float)
    if w.size < fs * 2:
        return {"snippets_raw": [], "snippets_norm": [], "r_peaks": np.array([], dtype=int)}

    # 1) Si no nos dan r_peaks, los detectamos rápido (no es pan-tompkins, solo algo estable)
    if r_peaks is None or len(r_peaks) < 3:
        # quitar baseline gruesa
        w_detr = w - np.median(w)
        abs_w = np.abs(w_detr)

        height_th = np.percentile(abs_w, 85)
        min_dist = int(0.25 * fs)  # 250 ms

        peaks, _ = find_peaks(abs_w, height=height_th, distance=min_dist)
        r_peaks = peaks

    if r_peaks is None or len(r_peaks) < 3:
        return {"snippets_raw": [], "snippets_norm": [], "r_peaks": np.array([], dtype=int)}

    # 2) Recortar snippets alineados
    half_win = int((win_ms / 1000.0) * fs / 2.0)
    snippets_raw = []
    snippets_norm = []
    valid_peaks = []

    for p in r_peaks:
        start = p - half_win
        end = p + half_win
        if start < 0 or end > len(w):
            continue

        seg = w[start:end].astype(float)
        if seg.size == 0:
            continue

        # Guardamos crudo
        snippets_raw.append(seg.copy())
        valid_peaks.append(p)

        # Normalización robusta para correlaciones
        seg_centered = seg - np.median(seg)
        max_abs = np.max(np.abs(seg_centered)) + 1e-9
        seg_norm = seg_centered / max_abs
        snippets_norm.append(seg_norm)

    if len(snippets_raw) < 3:
        return {"snippets_raw": [], "snippets_norm": [], "r_peaks": np.array([], dtype=int)}

    return {
        "snippets_raw": np.stack(snippets_raw, axis=0),
        "snippets_norm": np.stack(snippets_norm, axis=0),
        "r_peaks": np.asarray(valid_peaks, dtype=int),
    }


def _calcular_metricas_axis(snippets_raw: np.ndarray,
                            snippets_norm: np.ndarray) -> Dict[str, Any]:
    """
    Calcula correlaciones, amplitudes, polaridad, alternancia, etc.
    """
    n_beats, n_samples = snippets_norm.shape

    # 1) Correlación latido a latido
    corrs = []
    for i in range(n_beats - 1):
        a = snippets_norm[i]
        b = snippets_norm[i + 1]
        # correlación de Pearson simple
        num = np.sum(a * b)
        den = np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-9
        corrs.append(num / den)
    corrs = np.asarray(corrs, dtype=float)
    if corrs.size == 0:
        corrs = np.array([0.0])

    axis_stability_index = float(np.clip(np.nanmean(corrs), -1.0, 1.0))

    # 2) Serie de amplitudes (envolvente QRS)
    amps = []
    polarities = []
    for i in range(n_beats):
        seg = snippets_raw[i]
        max_val = float(np.max(seg))
        min_val = float(np.min(seg))
        amp_pp = max_val - min_val  # pico-a-pico
        amps.append(amp_pp)

        # polaridad predominante (positivo vs negativo)
        if abs(max_val) >= abs(min_val):
            polarities.append(1)
        else:
            polarities.append(-1)

    amps = np.asarray(amps, dtype=float)
    polarities = np.asarray(polarities, dtype=int)

    # evitar división por cero
    mean_amp = float(np.mean(amps)) if np.mean(amps) > 0 else 1e-9
    amp_cv = float(np.std(amps) / mean_amp)  # coeficiente de variación

    # 3) índice de alternancia (correlación con patrón +1, -1, +1, -1...)
    alt_pattern = np.array([1 if i % 2 == 0 else -1 for i in range(n_beats)], dtype=float)
    alt_pattern = (alt_pattern - np.mean(alt_pattern)) / (np.std(alt_pattern) + 1e-9)
    amps_z = (amps - np.mean(amps)) / (np.std(amps) + 1e-9)
    alternans_corr = float(np.corrcoef(amps_z, alt_pattern)[0, 1])

    # 4) cambios de polaridad entre latidos
    polarity_switches = int(np.sum(polarities[1:] != polarities[:-1]))

    return {
        "axis_stability_index": axis_stability_index,  # ~1 = muy estable
        "amp_cv": amp_cv,
        "alternans_corr": alternans_corr,
        "polarity_switches": polarity_switches,
        "n_beats": int(n_beats),
        "corrs": corrs,
        "amps": amps,
        "polarities": polarities,
    }


def _clasificar_axis_pattern(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Asigna axis_pattern y score_axis usando las métricas calculadas.
    """
    n_beats = metrics["n_beats"]
    if n_beats < 3:
        return {
            "axis_pattern": "UNDETERMINED",
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "Morfología QRS insuficiente para analizar estabilidad del eje",
        }

    axis_stability = metrics["axis_stability_index"]
    amp_cv = metrics["amp_cv"]
    alternans_corr = metrics["alternans_corr"]
    polarity_switches = metrics["polarity_switches"]

    # 1) Clasificación básica
    if axis_stability > 0.9 and amp_cv < 0.10 and polarity_switches <= 1:
        axis_pattern = "STABLE_AXIS"
        score_axis = 0  # NO decide, solo describe
        base_conf = 0.9
        interp = "Morfología QRS muy estable (patrón monomórfico)."
    elif abs(alternans_corr) > 0.6 and 0.10 <= amp_cv <= 0.40 and polarity_switches <= 2:
        axis_pattern = "ALTERNANS"
        score_axis = 1
        base_conf = 0.8
        interp = "Patrón de alternancia de amplitud QRS (alternans eléctrico)."
    elif (amp_cv >= 0.30 and polarity_switches >= 2) or (axis_stability < 0.4 and amp_cv >= 0.25):
        axis_pattern = "POLYMORPHIC"
        score_axis = 2
        base_conf = 0.85
        interp = "Morfología QRS polimórfica, compatible con TV polimórfica/Torsades."
    else:
        axis_pattern = "UNDETERMINED"
        score_axis = 0
        base_conf = 0.4
        interp = "Patrón morfológico QRS no claramente estable ni polimórfico."

    # 2) Confianza global (beats + base_conf)
    beats_score = min(1.0, n_beats / 8.0)  # 8 latidos = 1.0
    confidence = float(np.clip(0.5 * base_conf + 0.5 * beats_score, 0.0, 1.0))

    # 3) Si confianza baja, recortar score
    if confidence < 0.5:
        score_axis = 0
    elif confidence < 0.7:
        score_axis = int(round(score_axis * confidence))

    clinical_interpretation = f"{interp} [confianza {confidence*100:.0f}%]"

    return {
        "axis_pattern": axis_pattern,
        "score_axis": int(score_axis),
        "confidence": float(confidence * 100.0),  # 0–100%
        "clinical_interpretation": clinical_interpretation,
    }


def bloque_axis_v10(
    ecg_window: np.ndarray,
    fs: int = 250,
    qrs_peaks: Optional[np.ndarray] = None,
    win_ms: int = 200,
) -> Dict[str, Any]:
    """
    BLOQUE AXIS V10 - Analizador de estabilidad/polimorfismo del QRS
    (single-lead).
    
    Inputs:
        - ecg_window: ventana ECG (mismo tramo que QRS_WIDTH / CAOS)
        - fs: frecuencia de muestreo
        - qrs_peaks: opcional, picos R ya detectados por QRS_WIDTH
        - win_ms: duración total aprox. del snippet alrededor de R
    
    Output:
        {
          "axis_pattern": "STABLE_AXIS" | "ALTERNANS" | "POLYMORPHIC" | "UNDETERMINED",
          "axis_stability_index": float (-1..1),
          "amp_cv": float,
          "alternans_corr": float (-1..1),
          "polarity_switches": int,
          "n_beats": int,
          "score_axis": int (-1..+2, en la práctica 0..+2),
          "confidence": float 0-100,
          "clinical_interpretation": str,
          "details": {...}
        }
    """
    if ecg_window is None or len(ecg_window) < fs * 2:
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "Ventana ECG demasiado corta para analizar Axis.",
            "details": {"error": "INSUFFICIENT_DATA"},
        }

    # 1) Extraer snippets alrededor de QRS
    snippets_info = _extraer_qrs_snippets_para_axis(
        ecg_window=ecg_window,
        fs=fs,
        r_peaks=qrs_peaks,
        win_ms=win_ms,
    )

    snippets_raw = snippets_info["snippets_raw"]
    snippets_norm = snippets_info["snippets_norm"]

    if len(snippets_raw) == 0:
        return {
            "axis_pattern": "UNDETERMINED",
            "axis_stability_index": 0.0,
            "amp_cv": 0.0,
            "alternans_corr": 0.0,
            "polarity_switches": 0,
            "n_beats": 0,
            "score_axis": 0,
            "confidence": 0.0,
            "clinical_interpretation": "No se han podido extraer complejos QRS fiables para Axis.",
            "details": {"error": "NO_QRS_SNIPPETS"},
        }

    # 2) Métricas morfológicas
    metrics = _calcular_metricas_axis(
        snippets_raw=snippets_raw,
        snippets_norm=snippets_norm,
    )

    # 3) Clasificación y score
    clasif = _clasificar_axis_pattern(metrics)

    # 4) Resultado final
    result = {
        "axis_pattern": clasif["axis_pattern"],
        "axis_stability_index": metrics["axis_stability_index"],
        "amp_cv": metrics["amp_cv"],
        "alternans_corr": metrics["alternans_corr"],
        "polarity_switches": metrics["polarity_switches"],
        "n_beats": metrics["n_beats"],
        "score_axis": clasif["score_axis"],
        "confidence": clasif["confidence"],
        "clinical_interpretation": clasif["clinical_interpretation"],
        "details": {
            "corrs": metrics["corrs"],
            "amps": metrics["amps"],
            "polarities": metrics["polarities"],
        },
    }

    return result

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
