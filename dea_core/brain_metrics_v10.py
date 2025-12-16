import numpy as np

# ==========
# HELPERS
# ==========

def _safe_std(x):
    x = np.asarray(x, dtype=np.float32)
    return float(np.std(x) + 1e-9)

def _ensure_1d(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).ravel()


def _is_valid_lpm(lpm: float) -> bool:
    return np.isfinite(lpm) and (30.0 <= lpm <= 300.0)



# ==============
# 1) SQI METRIC (tabla 5 niveles)
# ==============

def compute_sqi_metric(sqi: float) -> dict:
    """
    Mapea un SQI (0–1) a la tabla de 5 niveles que hemos definido.

    Rangos:
      - sqi < 0.30        → VERY_LOW        (señal basura)
      - 0.30–0.50         → LOW             (muy pobre, nunca shock)
      - 0.50–0.70         → MID             (dudosa, pequeña penalización)
      - 0.70–0.90         → GOOD            (señal buena)
      - > 0.90            → EXCELLENT       (señal excelente)

    NO hay vetos ni decisiones clínicas aquí.
    Solo clasificación y un score_sqi para que luego Brain Rules lo use.
    """

    if sqi is None:
        return {
            "sqi": 0.0,
            "sqi_level": "UNKNOWN",
            "sqi_score": 0.0,
        }

    # Aseguramos 0–1
    sqi = float(np.clip(sqi, 0.0, 1.0))

    if sqi < 0.30:
        level = "VERY_LOW"
        score = -5.0
    elif sqi < 0.50:
        level = "LOW"
        score = -3.0
    elif sqi < 0.70:
        level = "MID"
        score = -1.0
    elif sqi <= 0.90:
        level = "GOOD"
        score = 0.0
    else:  # sqi > 0.90
        level = "EXCELLENT"
        score = 0.5

    return {
        "sqi": sqi,           # 0–1 físico
        "sqi_level": level,   # VERY_LOW / LOW / MID / GOOD / EXCELLENT
        "sqi_score": score,   # -5 .. +0.5 para mezclar luego en Brain Rules
    }

from typing import Dict, Any, Optional
import numpy as np
from scipy import signal

# =====================================================
# DECISIÓN: ¿ACTIVAR WAVELET? (MODO RESCATE)
# =====================================================

def _should_activate_wavelet(
    lpm_rr: float,
    lpm_acf: float,
    lpm_hilb: float,
    conf: float,
    sqi: Optional[float] = None,
) -> bool:
    """
    Decide si activar el método Wavelet (modo rescate).
    
    Condiciones (OR):
      1. Confianza muy baja (< 0.3)
      2. Discrepancia extrema entre métodos (CV > 0.5)
      3. Señal buena (SQI > 0.6) pero LPM poco fiable (conf < 0.5)
    """
    # 1) Confianza muy baja
    if conf < 0.3:
        return True
    
    # 2) Discrepancia extrema (>50%)
    valid = [l for l in [lpm_rr, lpm_acf, lpm_hilb] if _is_valid_lpm(l)]
    if len(valid) >= 2:
        cv = np.std(valid) / np.mean(valid)
        if cv > 0.5:
            return True
    
    # 3) Señal buena pero LPM raro (si SQI disponible)
    if sqi is not None:
        # SQI escala 0-1
        if sqi > 0.6 and conf < 0.5:
            return True
    
    return False

# ==================
# 7) LPM (heart rate)
# ==================

def metric_lpm_clinical_score(
    lpm: float,
    confidence: float = 1.0,
) -> Dict[str, Any]:
    """
    Aplica la TABLA ACORDADA de LPM → puntuación clínica.
    Puramente matemática, sin vetos, sin reglas complejas.
    
    Args:
        lpm: Latidos por minuto (de compute_lpm_v10)
        confidence: Confianza en el LPM [0-1] (opcional)
    
    Returns:
        Dict con:
        - score_raw: Puntuación según tabla (-3 a +3)
        - score_weighted: Puntuación ponderada por confianza
        - interpretation: Descripción textual
        - confidence: Misma confianza de entrada
        - flags: Flags informativos
    """
    
    # Validación básica
    if not np.isfinite(lpm) or lpm <= 0:
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "LPM no válido",
            "confidence": 0.0,
            "flags": ["LPM_INVALID"],
            "lpm": 0.0,
            "metric_name": "lpm_clinical_score",
        }
    
    # Asegurar confianza en rango [0, 1]
    confidence = float(np.clip(confidence, 0.0, 1.0))
    
    # Inicializar
    score_raw = 0
    interpretation = ""
    flags: List[str] = []
    
    # ===== FILTROS POR VALORES EXTREMOS (ARTEFACTOS) =====
    
    # 1. LPM imposiblemente alto (ruido/artefacto)
    if lpm > 350:  # >350 LPM = RR < 171 ms (imposible fisiológicamente)
        flags.append("LPM_EXTREME_NOISE")
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "Ruido/artefacto extremo (LPM > 350)",
            "confidence": confidence,
            "flags": flags,
            "lpm": float(lpm),
            "metric_name": "lpm_clinical_score",
        }
    
    # 2. LPM extremo pero posible (ej: FV muy rápida)
    elif lpm > 300:  # 300-350 LPM (raro pero posible en FV muy rápida)
        flags.append("LPM_EXTREME_VALUE")
        # No retornamos, continuamos con tabla normal
    
    # 3. LPM imposiblemente bajo (electrodo desconectado)
    if lpm < 20:  # <20 LPM = RR > 3000 ms (imposible)
        flags.append("LPM_EXTREME_LOW")
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "LPM extremo bajo / posible asistolia",
            "confidence": confidence,
            "flags": flags,
            "lpm": float(lpm),
            "metric_name": "lpm_clinical_score",
        }
    
    # ===== APLICAR TABLA ACORDADA =====
    
    if lpm < 40:
        interpretation = "Bradicardia extrema / casi asistolia"
        score_raw = -3
        flags.append("LPM_BRADYCARDIA_EXTREME")
        
    elif lpm < 60:
        interpretation = "Bradicardia"
        score_raw = -2
        flags.append("LPM_BRADYCARDIA")
        
    elif lpm < 100:
        interpretation = "Normal"
        score_raw = -1
        flags.append("LPM_NORMAL")
        
    elif lpm < 150:
        interpretation = "Taquicardia sinusal / SVT"
        score_raw = 0
        flags.append("LPM_SINUS_TACHY_OR_SVT")
        
    elif lpm < 180:
        interpretation = "Zona peligrosa"
        score_raw = +1
        flags.append("LPM_DANGER_ZONE")
        
    else:  # lpm >= 180
        interpretation = "Muy sospechoso TV/FV"
        score_raw = +3
        flags.append("LPM_SUSPICIOUS_VT_VF")
    
    # ===== PONDERAR POR CONFIANZA =====
    # Si confianza baja, reducir impacto de la puntuación
    score_weighted = float(score_raw * confidence)
    
    # ===== FLAGS ADICIONALES POR CONFIANZA =====
    if confidence < 0.3:
        flags.append("LPM_LOW_CONFIDENCE")
    elif confidence < 0.6:
        flags.append("LPM_MEDIUM_CONFIDENCE")
    else:
        flags.append("LPM_HIGH_CONFIDENCE")
    
    return {
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "interpretation": interpretation,
        "confidence": float(confidence),
        "flags": flags,
        "lpm": float(lpm),
        "metric_name": "lpm_clinical_score",
    }

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
metric_df_hz_score.py
=====================
Métrica: Puntuación clínica de Dominant Frequency (DF_HZ).

Transforma DF_HZ física → puntuación shock (-3..+3).
SIN reglas de veto, SIN coherencia LPM.
"""

from typing import Dict, Any, List
import numpy as np


SDNN (ms) a 8 sg. 
Interpretación
Score SDNN
Flags
< 15
Ritmo metronómico (organizado)
-1
SDNN_METRONOMIC
15 – 35
Variabilidad normal / no aporta
0
SDNN_NORMAL
35 – 70
Irregularidad compatible con FV
+1
SDNN_VF_ZONE
> 70
Caos excesivo (FA rápida / artefacto)
0
SDNN_TOO_CHAOTIC_IGNORE


def metric_df_hz_score(df_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aplica TABLA DF_HZ → puntuación shock.
    
    TABLA AJUSTADA:
      DF (Hz)    Ritmo típico                    Score
      < 1.0      Bradicardia / Asistolia         –3
      1.0–2.5    Ritmo sinusal / Taquicardia     –2
      2.5–3.5    Flutter / TV lenta               0
      3.5–5.0    TV rápida / VFL                 +2
      5.0–9.0    FV típica / FV+RCP              +3
      > 9.0      Ruido alta frecuencia           –3
    
    Args:
        df_data: Salida de compute_df_hz_v10
        
    Returns:
        Dict con:
        - score_raw: Puntuación según tabla (-3..+3)
        - score_weighted: Puntuación ponderada por confianza
        - interpretation: Descripción clínica
        - df_hz: Valor original
        - confidence: Confianza del motor
        - flags: Flags informativos
    """
    
    df_hz = df_data.get("df_hz", 0.0)
    df_confidence = df_data.get("df_confidence", 0.0)
    is_valid = df_data.get("is_valid_df", False)
    flags = df_data.get("flags", [])
    
    # ===== 1. VALIDACIÓN (CONFIANZA 0.4 MÍNIMO) =====
    if (not is_valid or df_hz <= 0 or not np.isfinite(df_hz) or 
        df_confidence < 0.4):  # AJUSTE: 0.3 → 0.4
        return {
            "score_raw": 0,
            "score_weighted": 0.0,
            "interpretation": "DF no confiable",
            "df_hz": 0.0,
            "confidence": 0.0,
            "flags": flags + ["DF_LOW_CONFIDENCE_OR_INVALID"],
            "metric_name": "df_hz_score",
        }
    
    # ===== 2. APLICAR TABLA AJUSTADA =====
    score_raw = 0
    interpretation = ""
    metric_flags: List[str] = []
    
    if df_hz < 1.0:
        interpretation = "Bradicardia / Asistolia"
        score_raw = -3
        metric_flags.append("DF_BRADY_ASYSTOLE")
        
    elif df_hz < 2.5:
        interpretation = "Ritmo sinusal / Taquicardia sinusal"
        score_raw = -2
        metric_flags.append("DF_SINUSAL")
        
    elif df_hz < 3.5:
        interpretation = "Flutter / TV lenta (zona gris)"
        score_raw = 0
        metric_flags.append("DF_GRAY_ZONE")
        
    elif df_hz < 5.0:
        interpretation = "TV rápida / VFL"
        score_raw = +2  # SE MANTIENE +2
        metric_flags.append("DF_FAST_VT_VFL")
        
    elif df_hz <= 9.0:  # AJUSTE: 8.0 → 9.0 Hz
        interpretation = "FV típica / FV+RCP"
        score_raw = +3
        metric_flags.append("DF_VF_TYPICAL_OR_RCP")
        
    else:  # df_hz > 9.0  # AJUSTE: 8.0 → 9.0 Hz
        interpretation = "Ruido alta frecuencia"
        score_raw = -3
        metric_flags.append("DF_HIGH_FREQ_NOISE")
    
    # ===== 3. PONDERAR POR CONFIANZA =====
    confidence_weight = float(np.clip(df_confidence, 0.0, 1.0))
    score_weighted = float(score_raw * confidence_weight)
    
    # Flags por confianza
    if df_confidence < 0.6:
        metric_flags.append("DF_MEDIUM_CONFIDENCE")
    else:
        metric_flags.append("DF_HIGH_CONFIDENCE")
    
    # Flag potencia relativa
    df_rel_power = df_data.get("df_rel_power", 0.0)
    if df_rel_power < 0.2:
        metric_flags.append("DF_LOW_REL_POWER")
    elif df_rel_power > 0.4 and 5.0 <= df_hz <= 9.0:
        metric_flags.append("DF_HIGH_POWER_VF_ZONE")  # Refuerzo FV
    
    # Flag espectro plano
    spectral_flatness = df_data.get("spectral_flatness", 1.0)
    if spectral_flatness > 0.8:
        metric_flags.append("DF_HIGH_FLATNESS")
    
    # ===== 4. RESULTADO FINAL =====
    return {
        "score_raw": int(score_raw),
        "score_weighted": float(score_weighted),
        "interpretation": interpretation,
        "df_hz": float(df_hz),
        "confidence": float(df_confidence),
        "rel_power": float(df_rel_power),
        "spectral_flatness": float(spectral_flatness),
        "flags": flags + metric_flags,
        "metric_name": "df_hz_score",
    }


def metric_df_coherence(lpm_data: Dict[str, Any], 
                       df_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Métrica SEPARADA: Coherencia LPM ↔ DF_HZ.
    
    Reglas ajustadas:
      - Si |df_hz - lpm/60| < 0.8 → ritmo organizado
      - Si |df_hz - lpm/60| > 1.5 → ritmo caótico (FV probable)
    """
    lpm = lpm_data.get("lpm", 0.0)
    df_hz = df_data.get("df_hz", 0.0)
    lpm_confidence = lpm_data.get("confidence", 0.0)
    df_confidence = df_data.get("df_confidence", 0.0)
    
    # Validación con confianza mínima 0.4
    if (lpm <= 0 or df_hz <= 0 or 
        lpm_confidence < 0.4 or df_confidence < 0.4):  # AJUSTE: 0.3 → 0.4
        return {
            "coherent": False,
            "difference_hz": 0.0,
            "ratio": 0.0,
            "interpretation": "INVALID_OR_LOW_CONFIDENCE",
            "lpm_hz": 0.0,
            "df_hz": 0.0,
            "metric_name": "df_coherence",
        }
    
    # Cálculos
    lpm_hz = lpm / 60.0
    difference_hz = abs(df_hz - lpm_hz)
    
    # Ratio (0-1, 1=perfecta coherencia)
    ratio = min(lpm_hz, df_hz) / max(lpm_hz, df_hz) if max(lpm_hz, df_hz) > 0 else 0.0
    
    # Interpretación con límite 0.8 Hz
    if difference_hz < 0.8:  # AJUSTE: 0.5 → 0.8 Hz
        interpretation = "HIGHLY_COHERENT"
        coherent = True
        coherence_score = +1.0
    elif difference_hz < 1.2:
        interpretation = "MODERATELY_COHERENT"
        coherent = True
        coherence_score = 0.0
    elif difference_hz < 1.5:
        interpretation = "LOW_COHERENCE"
        coherent = False
        coherence_score = -0.5
    else:
        interpretation = "INCOHERENT"
        coherent = False
        coherence_score = -1.0
    
    return {
        "coherent": bool(coherent),
        "difference_hz": float(difference_hz),
        "ratio": float(ratio),
        "interpretation": interpretation,
        "lpm_hz": float(lpm_hz),
        "df_hz": float(df_hz),
        "coherence_score": float(coherence_score),
        "metric_name": "df_coherence",
    }

from typing import Dict, Any, List, Tuple
import numpy as np


# =====================================================
# CASO ESPECIAL SPEC_POWER > 90% (PARADOJA ESPECTRAL)
# =====================================================

def _score_spec_power_high_case(
    spec_power_4_10: float,
    df_hz: float | None,
    sqi: float | None,
    amp_ptp: float | None,
) -> Tuple[int, List[str]]:
    """
    Maneja casos con >90% de energía en 4–10 Hz.
    Usa contexto (DF, SQI, amplitud) para decidir:
      - FV intensa real
      - Ruido / artefacto
      - Métrica no fiable
    """
    flags: List[str] = ["SPEC_EXTREME_CONCENTRATION"]

    # 1) Frecuencia dominante muy alta → ruido / RCP
    if df_hz is not None and np.isfinite(df_hz) and df_hz > 10.0:
        flags.append("SPEC_VETO_HIGH_FREQ_NOISE")
        return -2, flags  # empuja a NO_SHOCK

    # 2) Señal de mala calidad → no nos fiamos
    if sqi is not None and np.isfinite(sqi) and sqi < 0.6:
        flags.append("SPEC_IGNORE_BAD_SQI")
        return 0, flags  # neutro

    # 3) Amplitud muy baja → ruido de fondo
    if amp_ptp is not None and np.isfinite(amp_ptp) and amp_ptp < 0.2:
        flags.append("SPEC_IGNORE_LOW_AMP")
        return 0, flags  # neutro

    # 4) DF demasiado baja → FV muy fina / patrón raro
    if df_hz is not None and np.isfinite(df_hz) and df_hz < 3.0:
        flags.append("SPEC_WEIRD_LOW_DF_HIGH_POWER")
        return +1, flags  # empuja poco a SHOCK, pero con dudas

    # 5) Caso “de libro”: FV muy intensa y organizada en 4–10 Hz
    if (
        df_hz is not None and np.isfinite(df_hz) and 3.5 <= df_hz <= 8.0 and
        sqi is not None and np.isfinite(sqi) and sqi > 0.8 and
        amp_ptp is not None and np.isfinite(amp_ptp) and amp_ptp > 0.5
    ):
        flags.append("SPEC_PURE_VF")
        return +3, flags

    # 6) Resto → sospechoso pero no decisivo
    flags.append("SPEC_SUSPICIOUS_HIGH_POWER_NEEDS_CONTEXT")
    return +1, flags


# =====================================================
# TABLA SPEC_POWER 4–10 Hz → SCORE
# =====================================================

def score_spec_power(
    spec_power_4_10: float,
    df_hz: float | None = None,
    sqi: float | None = None,
    amp_ptp: float | None = None,
) -> Tuple[int, List[str]]:
    """
    Puntuación de SPEC_POWER en 4–10 Hz, con contexto.

    Entrada:
        spec_power_4_10 : % (0–100)
        df_hz           : frecuencia dominante (Hz) o None
        sqi             : 0–1 (calidad de señal) o None
        amp_ptp         : amplitud pico-pico (mV) o similar

    Devuelve:
        score   : int (-3..+3)  (negativo → NO_SHOCK, positivo → SHOCK)
        flags   : lista de etiquetas de contexto
    """
    flags: List[str] = []

    # Validación básica
    if spec_power_4_10 is None or not np.isfinite(spec_power_4_10):
        return 0, ["SPEC_MISSING"]

    # Clamp 0–100 por seguridad
    sp = float(np.clip(spec_power_4_10, 0.0, 100.0))

    # Valores casi nulos → asistolia / no FV
    if sp < 2.0:
        flags.append("SPEC_ALMOST_NO_FV_POWER")
        return -3, flags

    # 🚨 CASO ESPECIAL: > 90% → usar lógica dedicada
    if sp > 90.0:
        score, extra_flags = _score_spec_power_high_case(sp, df_hz, sqi, amp_ptp)
        return int(score), extra_flags

    # 📊 TABLA BASE 0–90% (ya sabemos que sp ∈ [2, 90])

    # 2–10 %: prácticamente sin FV → sinusal / asistolia / TV muy lenta
    if sp < 10.0:
        flags.append("VERY_LOW_FV_POWER")
        return -2, flags

    # 10–25 %: ritmos organizados rápidos (SVT, flutter, TV lenta)
    if sp < 25.0:
        flags.append("LOW_FV_POWER_ORG_RHYTHM")
        return -1, flags

    # 25–45 %: zona gris FV vs TV → neutro
    if sp < 45.0:
        flags.append("MID_FV_POWER_GRAY_ZONE")
        return 0, flags

    # 45–65 %: FV / TV rápida probable
    if sp < 65.0:
        flags.append("HIGH_FV_POWER_POSSIBLE_SHOCK")
        return +1, flags

    # 65–80 %: FV clara, energía muy centrada en 4–10 Hz
    if sp < 80.0:
        flags.append("VERY_HIGH_FV_POWER_LIKELY_VF")
        return +2, flags

    # 80–90 %: FV muy fuerte probable (ojo con otros bloques)
    flags.append("EXTREME_FV_POWER_CHECK_CONTEXT")
    return +3, flags


# =====================================================
# BLOQUE DE MÉTRICA ESPECTRAL (USA MOTOR v10)
# =====================================================

def metric_spec_power_block(
    spec_data: Dict[str, Any],   # salida de compute_spec_power_v10
    df_data: Dict[str, Any] | None = None,  # opcional: compute_df_hz_v10
    sqi: float | None = None,
    amp_ptp: float | None = None,
) -> Dict[str, Any]:
    """
    Wrapper de métrica para BrainRules.

    Espera:
      spec_data["spec_power_4_10"]  (%)
      spec_data["band_power_total"]
      spec_data["is_valid_spec"]
      spec_data["flags"]
      spec_data["dominant_frequency"]  (opcional, si el motor lo da)

      df_data["df_hz"] (opcional) si quieres usar DF del otro bloque
    """
    # Extraer valor principal
    sp = spec_data.get("spec_power_4_10", 0.0)

    # Fuente de df_hz: primero DF del propio spec, si existe; si no, de df_data
    df_hz = spec_data.get("dominant_frequency")
    if df_hz is None and df_data is not None:
        df_hz = df_data.get("df_hz")

    score, flags = score_spec_power(
        spec_power_4_10=sp,
        df_hz=df_hz,
        sqi=sqi,
        amp_ptp=amp_ptp,
    )

    return {
        "spec_power_4_10": float(sp),
        "score_spec_power": int(score),
        "spec_flags": spec_data.get("flags", []) + flags,
        "band_power_total": float(spec_data.get("band_power_total", 0.0)),
        "dominant_frequency": float(df_hz) if df_hz is not None and np.isfinite(df_hz) else None,
        "is_valid_spec": bool(spec_data.get("is_valid_spec", False)),
        "metric_name": "spec_power_4_10_score",
    }

# ======================
# 3) amp_ptp_mv
# ======================

def amplitude_gate_v10(amp_ptp_mv: float) -> dict:
    """
    LLAVE DE PASO BINARIA POR AMPLITUD (amp_ptp_mv).
    
    Regla:
      - < 0.10 mV  → BLOQUEADO (NO_SHOCK)
      - 0.10–2.50  → PASA al cerebro
      - > 2.50 mV  → BLOQUEADO (NO_SHOCK)
    """
    if not np.isfinite(amp_ptp_mv):
        return {
            "pass_to_brain": False,
            "decision": "NO_SHOCK",
            "reason": "AMP_INVALID"
        }

    if amp_ptp_mv < 0.10:
        return {
            "pass_to_brain": False,
            "decision": "NO_SHOCK",
            "reason": "AMP_TOO_LOW_ASYSTOLE"
        }

    if amp_ptp_mv > 2.50:
        return {
            "pass_to_brain": False,
            "decision": "NO_SHOCK",
            "reason": "AMP_TOO_HIGH_ARTIFACT"
        }

    # Zona fisiológica válida → pasa al cerebro
    return {
        "pass_to_brain": True,
        "decision": "PASS",
        "reason": "AMP_OK_FOR_ANALYSIS"
    }

# ===================
# 4) instability
# ===================
def score_instability_van(inst_data):
    """
    Traduce VAN Index del motor en:
      - score clínico
      - flags
      - confidence estadística

    inst_data debe incluir:
      - van_index
      - mean_segment_amp_mv
      - segment_count
      - is_valid
    """

    flags = []

    # -------------------------------
    # 1. Validación dura
    # -------------------------------
    if not inst_data.get("is_valid", False):
        return 0, ["INST_INVALID"], 0.0

    van = float(inst_data.get("van_index", 0.0))
    seg_count = int(inst_data.get("segment_count", 0))
    mean_amp = float(inst_data.get("mean_segment_amp_mv", 0.0))

    # -------------------------------
    # 2. Score base por VAN
    # -------------------------------
    if van < 0.03:
        score = -3
        flags.append("INST_ULTRA_STABLE")        # Asistolia / sinusal puro

    elif van < 0.08:
        score = -2
        flags.append("INST_VERY_STABLE")         # TV monomórfica clara

    elif van < 0.15:
        score = -1
        flags.append("INST_STABLE")              # TV mono / SVT

    elif van < 0.30:
        score = 0
        flags.append("INST_MODERATE")            # Zona gris

    elif van < 0.50:
        score = +1
        flags.append("INST_HIGH")                # FV fine / TV polimórfica

    elif van < 0.70:
        score = +2
        flags.append("INST_VERY_HIGH")           # FV típica

    else:
        # Hiper-variable → artefacto probable
        score = 0                                # ⚠️ NUNCA SUMA
        flags.append("INST_ARTIFACT_SUSPECTED")

    # -------------------------------
    # 3. Confianza estadística (conservadora)
    # -------------------------------
    # 0.2 por segmento:
    # 2 seg → 0.4
    # 3 seg → 0.6
    # 4 seg → 0.8
    # ≥5    → 1.0
    confidence = min(1.0, seg_count * 0.2)

    # Penalización si amplitud media es muy baja
    if mean_amp < 0.05:
        confidence *= 0.5
        flags.append("INST_LOW_MEAN_AMPLITUDE")

    # -------------------------------
    # 4. Salida final
    # -------------------------------
    return int(score), flags, float(round(confidence, 2))


# ============
# 6) SampEn
# ============

def score_sampen_v10(
    sampen: float,
    confidence: float
) -> Tuple[int, List[str]]:
    """
    Aplica la TABLA CLÍNICA DE ENTROPÍA V10.
    
    Interpretación:
      - Bajo: Ritmo organizado (TV Mono / Sinusal)  -> Frena
      - Medio: Zona gris                            -> Neutral/freno leve
      - Alto: Caos estructurado (FV)                -> Empuja
      - Extremo: Aleatoriedad (Ruido)               -> Neutro
    """
    flags: List[str] = []

    if confidence <= 0.0:
        return 0, ["SAMPEN_CONFIDENCE_ZERO"]

    # --- ZONA ROJA: RITMO ORGANIZADO ---
    if sampen < 0.10:
        flags.append("SAMPEN_ULTRA_REGULAR")
        return -3, flags

    if sampen < 0.60:
        flags.append("SAMPEN_ORGANIZED")
        return -2, flags

    # --- ZONA AMARILLA: TRANSICIÓN ---
    if sampen < 1.00:
        flags.append("SAMPEN_TRANSITION")
        return -1, flags

    # --- ZONA VERDE: FV PROBABLE ---
    if sampen < 1.40:
        flags.append("SAMPEN_MODERATE_CHAOS")
        return +1, flags

    if sampen < 2.20:
        flags.append("SAMPEN_VF_CHAOS")
        return +2, flags

    # --- ZONA NARANJA: ARTEFACTO / RUIDO ---
    flags.append("SAMPEN_EXTREME_RANDOMNESS")
    return 0, flags


# ==============================================================================
# 2. VALIDACIÓN ESTADÍSTICA Y CONFIANZA
# ==============================================================================

def _validate_sampen_stats(
    motor_valid: bool,
    sigma_mv: float,
    matches_m: int,
    flags_motor: List[str]
) -> Tuple[bool, float, List[str]]:
    """
    Calcula la validez y confianza del valor de SampEn.
    """
    flags: List[str] = []

    # 1. Validez dura del motor
    if not motor_valid:
        return False, 0.0, ["SAMPEN_MOTOR_INVALID"]

    # 2. Sin coincidencias → dato matemáticamente inválido
    if matches_m <= 0:
        return False, 0.0, ["SAMPEN_NO_MATCHES"]

    confidence = 1.0

    # 3. Señal débil
    if sigma_mv < 0.05:
        confidence *= 0.7
        flags.append("SAMPEN_LOW_AMPLITUDE")

    # 4. Pocas coincidencias (inestabilidad estadística)
    if matches_m < 20:
        confidence *= 0.5
        flags.append("SAMPEN_FEW_MATCHES")

    # 5. Saturación por clip
    if "SAMPEN_CLIPPED_HIGH" in flags_motor:
        confidence *= 0.7
        flags.append("SAMPEN_CLIPPED")

    return True, float(round(confidence, 3)), flags


# ==============================================================================
# 3. BLOQUE COMPLETO PARA BRAINRULES
# ==============================================================================

def metric_sampen_block(
    sampen_data: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Bloque clínico completo de Entropía para BrainRules (V10).
    """
    # 1. Extraer datos del motor
    val = float(sampen_data.get("sampen", 0.0))
    sigma = float(sampen_data.get("sigma_input_mv", 0.0))
    matches = int(sampen_data.get("matches_m", 0))
    motor_valid = bool(sampen_data.get("is_valid", False))
    motor_flags = sampen_data.get("flags", [])

    # 2. Validez y confianza
    is_valid, conf, val_flags = _validate_sampen_stats(
        motor_valid, sigma, matches, motor_flags
    )

    # 3. Score
    if is_valid:
        raw_score, score_flags = score_sampen_v10(val, conf)

        # Protección del score con confianza (nunca anula por completo)
        if conf < 1.0 and raw_score != 0:
            adjusted_score = int(np.sign(raw_score) * max(1, abs(round(raw_score * conf))))
            if adjusted_score != raw_score:
                score_flags.append(f"SAMPEN_SCORE_DAMPENED_{raw_score}_TO_{adjusted_score}")
            score = adjusted_score
        else:
            score = raw_score
    else:
        score = 0
        score_flags = []

    # 4. Empaquetado final
    return {
        "sampen": round(val, 3),
        "score_sampen": int(score),
        "confidence": conf,
        "sampen_flags": motor_flags + val_flags + score_flags,
        "is_valid": is_valid,
        "metric_name": "sampen_v10"
    }

# ==================
# 9) RPM (resp rate)
# ==================

from typing import List, Tuple

def score_edr_v10(
    rpm: float,
    confidence: float
) -> Tuple[int, List[str]]:
    """
    TABLA CLÍNICA EDR / RPM V10
    
    Filosofía:
      - Este bloque SOLO RESTA (veto de shock).
      - NUNCA empuja al shock.
      - Ignora GASPING para no frenar FV real.
      - Solo veta cuando hay respiración eficaz clara.
    
    Condición previa:
      confidence > 0.40
    """

    flags: List[str] = []

    # -------------------------------------------------
    # 0. FILTRO DE CONFIANZA
    # -------------------------------------------------
    if confidence <= 0.40:
        return 0, ["RPM_LOW_CONFIDENCE_IGNORE"]

    # -------------------------------------------------
    # 1. < 6 RPM → MUY LENTO / APNEA
    # -------------------------------------------------
    if rpm < 6.0:
        flags.append("RPM_TOO_SLOW")
        return 0, flags  # Neutro (puede ser PCR real)

    # -------------------------------------------------
    # 2. 6 – 10 RPM → ZONA GASPING
    # -------------------------------------------------
    if rpm < 10.0:
        flags.append("RPM_GASPING_ZONE")
        return 0, flags  # Neutro (NO vetar shock)

    # -------------------------------------------------
    # 3. 10 – 25 RPM → VIDA / ROSC
    # -------------------------------------------------
    if rpm <= 25.0:
        flags.append("RPM_SIGNS_OF_LIFE")
        return -3, flags  # VETO FUERTE

    # -------------------------------------------------
    # 4. 25 – 35 RPM → TAQUIPNEA
    # -------------------------------------------------
    if rpm <= 35.0:
        flags.append("RPM_TACHYPNEA")
        return -2, flags  # VETO MEDIO

    # -------------------------------------------------
    # 5. > 35 RPM → EXTREMO
    # -------------------------------------------------
    flags.append("RPM_EXTREME_FAST")
    return -1, flags  # VETO SUAVE
    
# ===========================
# 10) Coherencia df_hz vs LPM
# ===========================

def compute_coherence_df_lpm(df_hz, lpm):
    """
    Devuelve un ratio y un flag de incoherencia.
    lpm_teorico = df_hz * 60
    ratio = lpm_teorico / max(lpm,1)
    """
    lpm_theoretical = df_hz * 60.0
    if lpm <= 0:
        return np.inf, True

    ratio = lpm_theoretical / lpm

    # Incoherencia extrema (lo que querías evitar)
    incoherent = (ratio > 2.5) or (ratio < 0.4)
    return float(ratio), bool(incoherent)
