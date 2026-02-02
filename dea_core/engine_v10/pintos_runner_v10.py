#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PINTOS RUNNER V10
=================
Orquestador que ejecuta la secuencia de bloques físicos V10.
Ubicación: dea_core/engine_v10/pintos_runner_v10.py

Importa los bloques desde: dea_core/engine_v10/blocks/
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional

import numpy as np
from scipy.signal import find_peaks


# ============================================================
# 1. IMPORTS (bloques)
# ============================================================
try:
    # Bloques Físicos (dentro de carpeta blocks/)
    from .blocks.bloque_caos_v10 import compute_caos_block_v10
    from .blocks.bloque_energia_v10 import bloque_energia_v10_1
    from .blocks.bloque_twave_discriminator_v10 import compute_twave_discriminator_v10
    from .blocks.bloque_axis_v10 import bloque_axis_v10
    from .blocks.bloque_qrs_witdh_v10 import bloque_qrs_width_v10  # Nota: mantengo tu typo 'witdh'
    from .blocks.bloque_morfologia_v10 import bloque_morfologia_from_blocks
    from .blocks.bloque_ritmo_velocimetro_v10 import bloque_ritmo_velocimetro_v10_2
    from .blocks.bloque_coherencia_organizacion_v10 import bloque_coherencia_organizacion_v10
    from .blocks.bloque_respiracion_v10 import bloque_respiracion_v10_1
    from .blocks.bloque_impedancia_v10 import bloque_impedancia_v10_1
   
   # 2) Import “opcional” SOLO para ruido
    try:
        from .blocks.bloque_ruido_v10 import bloque_ruido_v10_1
    except Exception:
        bloque_ruido_v10_1 = None


    # Motor Base (misma carpeta que runner)
    from .pintos_v10 import compute_metrics_v10

except ImportError as e:
    raise ImportError(
        "❌ Error importando bloques en pintos_runner_v10. "
        "Verifica que existan en 'dea_core/engine_v10/blocks/': "
        f"{e}"
    )


# ============================================================
# 2. HELPER: Detección de picos
# ============================================================
def _get_peaks_for_blocks(ecg: np.ndarray, fs: float) -> List[int]:
    """Detecta picos R básicos para alimentar a los bloques que lo requieren."""
    try:
        from scipy.signal import butter, filtfilt

        nyq = 0.5 * fs
        b, a = butter(2, [5.0 / nyq, 20.0 / nyq], btype="band")
        w_filt = filtfilt(b, a, ecg)
        w_abs = np.abs(w_filt)
        h = np.percentile(w_abs, 80) * 0.5
        dist = int(0.25 * fs)
        peaks, _ = find_peaks(w_abs, height=h, distance=dist)
        return peaks.astype(int).tolist()
    except Exception:
        return []


# ============================================================
# 3. RUNNER PRINCIPAL
# ============================================================
def run_all_blocks_v10(
    ecg_window: np.ndarray,
    fs: float,
    imp_window: Optional[np.ndarray] = None,
    fs_imp: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Ejecuta toda la cadena de bloques V10.
    Retorna un diccionario 'raw' listo para el bridge.

    Contrato mínimo (raw):
      - 'sqi' separado (bloque de calidad de señal)
      - 'ruido' separado (bloque ruido / baseline)
      - 'impedancia' no debe vetar si no hay canal de impedancia (ECG-only)
    """
    # 0) Preparación de señal
    w = np.asarray(ecg_window, dtype=float).ravel()

    # Sanitiza NaNs/Inf en la ventana de entrada (protege TODO el pipeline).
    had_nonfinite = (w.size > 0) and (not np.isfinite(w).all())
    if had_nonfinite:
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    # 1) Física Base (PintosV10 - "Los Ojos")
    base_metrics = compute_metrics_v10(w, fs)

    # Si la señal original contenía NaNs/Inf, marcamos la observación como inválida.
    if had_nonfinite:
        _sqi = base_metrics.get("sqi", {}) or {}
        if not isinstance(_sqi, dict):
            _sqi = {}
        _sqi = dict(_sqi)
        _sqi["is_valid"] = False
        _sqi["sqi"] = 0.0
        _sqi.setdefault("flags", [])
        _sqi["flags"] = list(_sqi.get("flags", [])) + ["INVALID_SIGNAL_NAN_INF"]
        base_metrics["sqi"] = _sqi

    # Extraemos valores clave
    sqi_block = base_metrics.get("sqi", {}) or {}
    sqi_val = float(sqi_block.get("sqi", 0.0) or 0.0)

    lpm_block = base_metrics.get("lpm", {}) or {}
    lpm_val = float(lpm_block.get("lpm", 0.0) or 0.0)
    rr_ms_valid = lpm_block.get("rr_ms_valid", []) or []

    df_block = base_metrics.get("df_hz", {}) or {}
    df_val = float(df_block.get("df_hz", 0.0) or 0.0)

    sampen_block = base_metrics.get("sampen", {}) or {}
    sampen_val = float(sampen_block.get("sampen", 0.0) or 0.0)

    peaks_indices = _get_peaks_for_blocks(w, fs)

    # --------------------------------------------------------
    # 2) EJECUCIÓN SECUENCIAL DE BLOQUES
    # --------------------------------------------------------

    # A) CAOS
    res_caos = compute_caos_block_v10(
        sampen=sampen_val,
        rr_ms_valid=rr_ms_valid,
    )
    score_caos = float(res_caos.get("score_caos", 0.0) or 0.0)
    instability = float(res_caos.get("instability", 0.0) or 0.0)

    # B) ENERGÍA
    res_energia = bloque_energia_v10_1(
        ecg_window=w,
        fs=fs,
        df_hz=df_val,
        sqi=sqi_val,
    )
    amp_ptp = float(res_energia.get("details", {}).get("amp", {}).get("amp_ptp_mv", 0.0) or 0.0)

    # C) T-WAVE
    res_twave = compute_twave_discriminator_v10(
        ecg_window=w,
        fs=fs,
        peaks_indices=peaks_indices,
    )

    # D) AXIS
    res_axis = bloque_axis_v10(
        ecg_window=w,
        fs=fs,
        qrs_peaks=np.array(peaks_indices),
        instability=instability,
        score_caos=score_caos,
    )

    # E) QRS WIDTH
    res_qrs = bloque_qrs_width_v10(
        ecg_window=w,
        fs=fs,
        lpm=lpm_val,
        instability=instability,
        score_caos=score_caos,
        amp_ptp_mv=amp_ptp,
    )

    # F) MORFOLOGÍA
    res_morfologia = bloque_morfologia_from_blocks(
        qrs_res=res_qrs,
        axis_res=res_axis,
        amp_res={"amp_ptp_mv": amp_ptp},
    )

    # G) RITMO
    res_ritmo = bloque_ritmo_velocimetro_v10_2(
        lpm=lpm_val,
        df_hz=df_val,
        peaks_indices=peaks_indices,
        rr_ms_valid=rr_ms_valid,
    )

    # H) ORGANIZACIÓN
    res_org = bloque_coherencia_organizacion_v10(
        ecg_window=w,
        fs=fs,
        peaks_indices=peaks_indices,
        twave_res=res_twave,
    )

    # I) RESPIRACIÓN & IMPEDANCIA
    if imp_window is not None and fs_imp is not None:
        # hay canal real
        res_impedancia = bloque_impedancia_v10_1(imp_window, fs_imp)
        resp_win_in = imp_window
        resp_fs_in = fs_imp
    else:
        # ECG-only: NO vetamos por ausencia de canal de impedancia
        res_impedancia = {
            "score_impedance": 0.0,
            "confidence": 0.0,
            "is_valid": True,     # clave: no bloquea
            "is_missing": True,   # explícito: falta canal
        }
        resp_win_in = None
        resp_fs_in = None

    res_respiracion = bloque_respiracion_v10_1(
        ecg_window=w,
        fs_ecg=fs,
        score_caos=score_caos,
        instability=instability,
        resp_window=resp_win_in,
        fs_resp=resp_fs_in,
    )

    # --------------------------------------------------------
    # 3) RUÍDO (separado de SQI)
    # --------------------------------------------------------
    # Regla del runner: JAMAS romper el pipeline por ausencia del bloque.
    # Si el bloque no existe o falla, devolvemos un "softfail" que NO debe vetar.
    res_ruido: Dict[str, Any] = {
        "val": 0.0,
        "score01": 0.0,
        "flags": ["NOISE_SOFTFAIL_DEFAULT"],
        "is_missing": True,
        "is_valid": True,
        "confidence": 0.0,
    }

    try:
        if bloque_ruido_v10_1 is not None:
            tmp = bloque_ruido_v10_1(ecg_window=np.asarray(ecg_window), fs=float(fs))
            if isinstance(tmp, dict) and tmp:
                res_ruido = tmp
            else:
                res_ruido = {
                    "val": 0.0,
                    "score01": 0.0,
                    "flags": ["NOISE_SOFTFAIL_BAD_RETURN"],
                    "is_missing": True,
                    "is_valid": True,
                    "confidence": 0.0,
                }
        # si es None: se queda res_ruido por defecto
    except Exception as e:
        res_ruido = {
            "val": 0.0,
            "score01": 0.0,
            "flags": [f"NOISE_SOFTFAIL:{type(e).__name__}"],
            "is_missing": True,
            "is_valid": True,
            "confidence": 0.0,
        }

    # --------------------------------------------------------
    # 4) EMPAQUETADO FINAL
    # --------------------------------------------------------
    results: Dict[str, Any] = {
        "caos": res_caos,
        "energia": res_energia,
        "twave": res_twave,
        "axis": res_axis,
        "qrs_width": res_qrs,
        "morfologia": res_morfologia,
        "ritmo": res_ritmo,
        "organizacion": res_org,
        "respiracion": res_respiracion,
        "impedancia": res_impedancia,

        # Separación correcta:
        "sqi": sqi_block,      # bloque SQI real
        "ruido": res_ruido,    # bloque ruido (softfail si no existe)

        "amplitud": {
            "amp_ptp_mv": amp_ptp,
            "confidence": float(res_energia.get("confidence", 0.0) or 0.0),
        },

        # Debug opcional: métricas base por si quieres auditar
        "_base_metrics": base_metrics,
    }

    return results


