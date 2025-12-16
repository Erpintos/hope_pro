# ============================
# BLOQUE RITMO + VELOCÍMETRO V10.2 (passthrough peaks/RR)
# Inputs:
#   - lpm (ya calculado)
#   - df_hz (ya calculado)
#   - peaks_indices (CRÍTICO: lista de índices)  [opcional pero recomendado]
#   - rr_ms_valid  (opcional)
# Output:
#   - score_ritmo, score_rate, flags, confidence
#   - + PASSTHROUGH: peaks_indices, rr_ms_valid
# ============================

from __future__ import annotations
from typing import Dict, Any, Tuple, List, Optional
import numpy as np


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def score_rate_velocimetro_v10(lpm: float) -> Tuple[int, str]:
    if lpm is None or not np.isfinite(lpm) or lpm <= 0:
        return 0, "DESCONOCIDA"

    if lpm < 40.0:
        return -3, "VERDE_SEGURA"
    elif lpm < 60.0:
        return -2, "VERDE_SEGURA"
    elif lpm < 100.0:
        return -1, "VERDE_SEGURA"
    elif lpm < 135.0:
        return 0, "VERDE_SEGURA"
    elif lpm < 170.0:
        return +1, "AMARILLA_GRIS"
    elif lpm < 250.0:
        return +2, "ROJA_PELIGROSA"
    else:
        return +3, "ROJA_EXTREMA"


def score_df_hz_continuo_v10(df_hz: float) -> float:
    if df_hz is None or not np.isfinite(df_hz) or df_hz <= 0:
        return 0.0

    x = [0.0,  1.0,  2.5,  3.5,  5.0,  7.0,  8.0,  9.0,  12.0]
    y = [-3.0, -3.0, -1.0,  0.0, +2.5, +3.0, +2.0, -4.0, -5.0]
    return float(np.interp(float(df_hz), x, y))


def bonus_peligroso_proporcional(lpm: float, df_hz: float) -> float:
    if lpm is None or df_hz is None:
        return 0.0
    if not (np.isfinite(lpm) and np.isfinite(df_hz)):
        return 0.0

    l = float(lpm)
    d = float(df_hz)

    if not (l > 180.0 and 3.5 <= d <= 8.0):
        return 0.0

    l_int = _clamp((l - 180.0) / 70.0, 0.0, 1.0)
    d_dist = abs(d - 6.0)
    d_int = _clamp(1.0 - (d_dist / 2.5), 0.0, 1.0)

    bonus = 0.6 + 0.6 * (0.6 * l_int + 0.4 * d_int)  # 0.6..1.2
    return float(_clamp(bonus, 0.0, 1.2))


def bloque_ritmo_velocimetro_v10_2(
    lpm: float,
    df_hz: float,
    peaks_indices: Optional[List[int]] = None,
    rr_ms_valid: Optional[List[float]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    flags: List[str] = []

    # Pesos (normalizados)
    w = weights or {"velocimetro": 0.60, "ritmo_peligroso": 0.25, "df_hz": 0.15}
    s = float(sum(w.values())) if sum(w.values()) > 0 else 1.0
    w_vel = float(w.get("velocimetro", 0.60) / s)
    w_pel = float(w.get("ritmo_peligroso", 0.25) / s)
    w_df  = float(w.get("df_hz", 0.15) / s)

    # Validaciones
    lpm_ok = (lpm is not None) and np.isfinite(lpm) and (float(lpm) > 0.0)
    df_ok  = (df_hz is not None) and np.isfinite(df_hz) and (float(df_hz) > 0.0)

    lpm_v = float(lpm) if lpm_ok else np.nan
    df_v  = float(df_hz) if df_ok else np.nan

    # ✅ Mejora: DF extremo (artefacto)
    if df_ok and df_v > 15.0:
        flags.append("DF_EXTREME_VALUE")

    # Flag LPM implausible
    if lpm_ok and lpm_v > 300.0:
        flags.append("RITMO_LPM_IMPLAUSIBLE_GT300")
        return {
            "lpm": lpm_v,
            "df_hz": df_v,
            "peaks_indices": peaks_indices or [],
            "rr_ms_valid": rr_ms_valid or [],
            "score_rate": 0,
            "rate_zone": "DESCONOCIDA",
            "score_df_hz": 0.0,
            "ritmo_peligroso": False,
            "score_ritmo": 0.0,
            "weights": {"velocimetro": w_vel, "ritmo_peligroso": w_pel, "df_hz": w_df},
            "unit_debug": {"unit_vel": 0.0, "unit_bonus": 0.0, "unit_df": 0.0, "unit_score": 0.0},
            "confidence": 0.0,
            "flags": flags,
            "clinical_interpretation": "LPM > 300: implausible (probable artefacto).",
        }

    # 1) VELOCÍMETRO
    score_rate, rate_zone = score_rate_velocimetro_v10(lpm_v if lpm_ok else np.nan)

    # 2) DF_HZ continuo
    score_df = score_df_hz_continuo_v10(df_v) if df_ok else 0.0

    # 3) Flag clínico "ritmo_peligroso"
    ritmo_peligroso = bool(lpm_ok and df_ok and (lpm_v > 180.0) and (3.5 <= df_v <= 8.0))
    if ritmo_peligroso:
        flags.append("RITMO_PELIGROSO_TRUE")

    unit_bonus = bonus_peligroso_proporcional(lpm_v, df_v) if (lpm_ok and df_ok) else 0.0

    # Unificar escalas
    unit_vel = float(score_rate)
    unit_df  = float(_clamp(score_df, -3.0, 3.0))
    unit_score = (w_vel * unit_vel) + (w_pel * unit_bonus) + (w_df * unit_df)
    score_ritmo = float(_clamp(unit_score, -3.0, 3.0))

    # Confianza
    if not lpm_ok:
        conf = 0.0
        flags.append("RITMO_LPM_INVALID")
    else:
        if rate_zone in ("ROJA_PELIGROSA", "ROJA_EXTREMA"):
            conf = 85.0
        elif rate_zone == "AMARILLA_GRIS":
            conf = 90.0
        else:
            conf = 95.0

        if not df_ok:
            conf = min(conf, 60.0)
            flags.append("RITMO_DFHZ_MISSING_OR_INVALID")

        if lpm_ok and df_ok and (lpm_v > 170.0) and (df_v < 1.0):
            conf = min(conf, 70.0)
            flags.append("RITMO_INCONSISTENT_HIGH_LPM_LOW_DFHZ")

        # DF extremo baja confianza (marcar artefacto)
        if df_ok and df_v > 15.0:
            conf = min(conf, 55.0)

    conf = float(_clamp(conf, 0.0, 100.0))

    interp = (
        f"Ritmo+Velocímetro: zone={rate_zone}, "
        f"score_rate={score_rate}, score_df={score_df:.2f}, "
        f"ritmo_peligroso={ritmo_peligroso}, score_ritmo={score_ritmo:.2f}, conf={conf:.0f}%."
    )

    return {
        "lpm": lpm_v if lpm_ok else np.nan,
        "df_hz": df_v if df_ok else np.nan,

        # ✅ claves CRÍTICAS para el resto del cerebro
        "peaks_indices": list(peaks_indices or []),
        "rr_ms_valid": list(rr_ms_valid or []),

        # outputs
        "score_rate": int(score_rate),
        "rate_zone": rate_zone,
        "score_df_hz": float(score_df),
        "ritmo_peligroso": bool(ritmo_peligroso),
        "score_ritmo": float(score_ritmo),

        "weights": {"velocimetro": float(w_vel), "ritmo_peligroso": float(w_pel), "df_hz": float(w_df)},
        "unit_debug": {"unit_vel": float(unit_vel), "unit_bonus": float(unit_bonus), "unit_df": float(unit_df), "unit_score": float(unit_score)},
        "confidence": float(conf),
        "flags": flags,
        "clinical_interpretation": interp,
    }