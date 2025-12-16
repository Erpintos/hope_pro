#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# pintos_test/test_pintos_prueba_sinreglas_v10.py

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
from scipy import signal

# -----------------------------
# 1) RUTAS
# -----------------------------
PROJECT_ROOT = "/Volumes/Crucial_X9/Proyecto/hope_pro"
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "dea_core"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "dea_core/engine_v10"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "dea_core/engine_v10/blocks"))

# -----------------------------
# 2) IMPORTS BLOQUES
# -----------------------------
# Ruido
try:
    from dea_core.engine_v10.blocks.bloque_ruido_v10 import bloque_ruido_v10_1 as bloque_ruido_v10
except ImportError:
    from dea_core.engine_v10.blocks.bloque_ruido_v10 import bloque_ruido as bloque_ruido_v10

# Amplitud
try:
    from dea_core.engine_v10.blocks.bloque_amplitud_v10 import compute_amp_block_v10
except ImportError:
    from dea_core.engine_v10.blocks.bloque_amplitud_v10 import bloque_amplitud_v10 as compute_amp_block_v10

# Ritmo
try:
    from dea_core.engine_v10.blocks.bloque_ritmo_velocimetro_v10 import bloque_ritmo_velocimetro_v10_2 as bloque_ritmo_func
except ImportError:
    from dea_core.engine_v10.blocks.bloque_ritmo_velocimetro_v10 import bloque_ritmo_velocimetro as bloque_ritmo_func

# Energía
try:
    from dea_core.engine_v10.blocks.bloque_energia_v10_1 import bloque_energia_v10_1
except ImportError:
    from dea_core.engine_v10.blocks.bloque_energia_v10 import bloque_energia_v10_1

# Caos (ruta obligatoria)
from dea_core.engine_v10.blocks.bloque_caos_v10 import compute_caos_block_v10 as bloque_caos_v10

# QRS Width
from dea_core.engine_v10.blocks.bloque_qrs_witdh_v10 import bloque_qrs_width_v10, score_qrs_width_v10

# Axis (nombre real)
from dea_core.engine_v10.blocks.bloque_axis_v10 import bloque_axis_v10

# T-Wave
try:
    from dea_core.engine_v10.blocks.bloque_twave_discriminator_v10 import compute_twave_discriminator_v10_2 as compute_twave_discriminator_v10_1
except ImportError:
    from dea_core.engine_v10.blocks.bloque_twave_discriminator_v10 import compute_twave_discriminator_v10 as compute_twave_discriminator_v10_1

# Organización
from dea_core.engine_v10.blocks.bloque_coherencia_organizacion_v10 import bloque_organizacion_v10_1

# Morfología (firma: (qrs_res, axis_res, amp_res))
from dea_core.engine_v10.blocks.bloque_morfologia_v10 import bloque_morfologia_from_blocks as bloque_morfologia_v10_1

# Respiración
from dea_core.engine_v10.blocks.bloque_respiracion_v10 import bloque_respiracion_v10_1 as bloque_respiracion_v10

# Impedancia
from dea_core.engine_v10.blocks.bloque_impedancia_v10 import bloque_impedancia_v10_1 as bloque_impedancia_v10

# Brain (mock si no está)
try:
    from dea_core.engine_v10.brain_v10 import PintosBrainV10
except ImportError:
    class PintosBrainV10:
        def __init__(self, **kwargs): ...
        def reset(self): ...
        def infer_window(self, sig, fs): return {"p_ens": 0.0}

# -----------------------------
# 3) UTILS
# -----------------------------
def _nan(x: Any) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else float("nan")
    except Exception:
        return float("nan")

def _as_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else float(default)
    except Exception:
        return float(default)

def _conf_to_pct(conf: Any) -> Optional[float]:
    try:
        c = float(conf)
        if not np.isfinite(c):
            return None
        return 100.0 * c if c <= 1.0 else c
    except Exception:
        return None

# -----------------------------
# 4) DF REAL (Welch) - local, sin obsoleto
# -----------------------------
def _compute_df_hz_welch(ecg: np.ndarray, fs: float, band: Tuple[float, float] = (0.5, 12.0)) -> float:
    x = np.asarray(ecg, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < int(fs * 1.0):
        return float("nan")

    x = x - np.mean(x)
    nperseg = int(min(len(x), max(int(fs * 2.0), 256)))
    try:
        f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    except Exception:
        return float("nan")

    lo, hi = band
    m = (f >= lo) & (f <= hi)
    if not np.any(m):
        return float("nan")

    f_band = f[m]
    p_band = pxx[m]
    idx = int(np.argmax(p_band))
    return float(f_band[idx])

# ------------------------------------------------------------
# LPM / RR / DF (estable para bases)
# ------------------------------------------------------------
def _get_lpm_out_v10(ecg_250: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    LPM / RR / DF clínicamente estable
    - RR en ms reales
    - DF por Welch (banda FV 4–10 Hz)
    """

    ecg = np.asarray(ecg_250, dtype=np.float32)

    # 1) Detección básica de picos R
    peaks, _ = signal.find_peaks(
        ecg,
        distance=int(0.25 * fs),      # ≥ 240 lpm máximo
        prominence=np.std(ecg) * 0.5  # evita ruido
    )

    peaks = peaks.astype(int)
    n_peaks = len(peaks)

    # 2) LPM
    duration_sec = len(ecg) / fs
    lpm = (n_peaks / duration_sec) * 60.0 if duration_sec > 0 else 0.0

    # 3) RR válidos (ms)
    rr_ms_valid: List[float] = []
    if n_peaks >= 2:
        rr = np.diff(peaks) / fs * 1000.0  # ms
        rr_ms_valid = rr[np.isfinite(rr)].tolist()

    # 4) DF por Welch (FV band)
    df_hz = float("nan")
    try:
        f, pxx = signal.welch(
            ecg,
            fs=fs,
            nperseg=min(len(ecg), int(2 * fs)),
            scaling="density",
        )

        # Banda FV típica
        fv_band = (f >= 4.0) & (f <= 10.0)
        if np.any(fv_band):
            df_hz = float(f[fv_band][np.argmax(pxx[fv_band])])
    except Exception:
        pass

    return {
        "peaks_indices": peaks.tolist(),
        "lpm": float(lpm),
        "rr_ms_valid": rr_ms_valid,
        "df_hz": df_hz,
        "flags": [
            "LPM_FIND_PEAKS",
            "DF_WELCH_LOCAL",
        ],
    }

# -----------------------------
# 6) CORE NO RULES
# -----------------------------
@dataclass
class PintosCoreV10_NoRules:
    brain: PintosBrainV10
    fs_target: float = 250.0
    ia_threshold: Optional[float] = 0.50

    def reset(self):
        if hasattr(self.brain, "reset"):
            self.brain.reset()

    def step(
        self,
        ecg_segment: np.ndarray,
        fs_in: float,
        resp_segment: Optional[np.ndarray] = None,
        fs_resp: Optional[float] = None,
        imp_segment: Optional[np.ndarray] = None,
        fs_imp: Optional[float] = None,
        cpr_detected: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:

        # =====================================================
        # INIT placeholders (evita NameError siempre)
        # =====================================================
        res_noise  = {"error": "NOT_RUN", "score_noise": 0, "confidence": 0.0, "flags": ["NOISE_NOT_RUN"]}
        res_amp    = {"error": "NOT_RUN", "confidence": 0.0, "flags": ["AMP_NOT_RUN"]}
        res_ritmo  = {"error": "NOT_RUN", "score_ritmo": 0.0, "confidence": 0.0, "flags": ["RITMO_NOT_RUN"]}
        res_twave  = {"error": "NOT_RUN", "confidence": 0.0, "flags": ["TWAVE_NOT_RUN"]}

        res_qrsw   = {"error": "NOT_RUN", "score_qrs_width": 0, "confidence": 0.0, "flags": ["QRSW_NOT_RUN"]}
        res_axis   = {"error": "NOT_RUN", "score_axis": 0.0, "confidence": 0.0, "flags": ["AXIS_NOT_RUN"]}

        res_org    = {"error": "NOT_RUN", "organization_score": 0.0, "confidence": 0.0, "flags": ["ORG_NOT_RUN"]}
        res_caos   = {"error": "NOT_RUN", "score_caos": 0.0, "instability": 0.0, "confidence": 0.0, "flags": ["CAOS_NOT_RUN"]}
        res_energy = {"error": "NOT_RUN", "score_energy": 0.0, "confidence": 0.0, "flags": ["ENERGY_NOT_RUN"]}
        res_morph  = {"error": "NOT_RUN", "score_morphology": 0.0, "confidence": 0.0, "flags": ["MORPH_NOT_RUN"]}
        res_resp   = {"error": "NOT_RUN", "score_resp_rate": 0, "confidence": 0.0, "flags": ["RESP_NOT_RUN"]}
        res_imp    = {"status": "NO_IMP_DATA", "score_impedance": 0.0, "confidence": 0.0, "flags": ["IMP_NO_DATA"]}

        # =====================================================
        # 0) PREPRO
        # =====================================================
        sig = np.asarray(ecg_segment, dtype=np.float32).flatten()
        if sig.size < 10:
            return "UNKNOWN", {"error": "ECG_TOO_SHORT"}

        if float(fs_in) != float(self.fs_target):
            n_out = int(round(sig.size * (self.fs_target / float(fs_in))))
            try:
                sig_250 = signal.resample(sig, n_out).astype(np.float32)
            except Exception:
                sig_250 = sig
        else:
            sig_250 = sig

        # =====================================================
        # 0.5) IA (mock)
        # =====================================================
        brain_raw = self.brain.infer_window(sig_250, self.fs_target)
        p_ens = float(brain_raw.get("p_ens", 0.0))
        decision_ia = (
            "SHOCK"
            if (self.ia_threshold is not None and p_ens >= float(self.ia_threshold))
            else "NO_SHOCK"
        )

        # =====================================================
        # 1) RUIDO
        # =====================================================
        try:
            res_noise = bloque_ruido_v10(sig_250, fs=int(self.fs_target), sqi_struct=None)
        except Exception as e:
            res_noise = {"error": str(e), "score_noise": 0, "confidence": 0.0, "flags": ["NOISE_EXCEPTION"]}
        sqi01 = _as_float(res_noise.get("confidence", 0.0)) / 100.0

        # =====================================================
        # 2) AMPLITUD
        # =====================================================
        try:
            res_amp = compute_amp_block_v10(sig_250, fs=float(self.fs_target))
        except Exception as e:
            res_amp = {"error": str(e), "confidence": 0.0, "flags": ["AMP_EXCEPTION"]}
        amp_ptp = res_amp.get("amp_ptp_mv", res_amp.get("amp_ptp", np.nan))

        # =====================================================
        # 3) LPM / RR / DF (DF_WELCH_LOCAL)
        # =====================================================
        lpm_out = _get_lpm_out_v10(sig_250, fs=float(self.fs_target))

        peaks_indices = list(map(int, lpm_out.get("peaks_indices", [])))
        peaks_final = list(peaks_indices)  # SIEMPRE definido

        lpm_val = _nan(lpm_out.get("lpm"))
        df_hz_val = _nan(lpm_out.get("df_hz"))
        rr_valid = lpm_out.get("rr_ms_valid", [])
        rr_valid = list(map(float, rr_valid)) if rr_valid is not None else []

        print(f"DEBUG peaks/lpm/df: n_peaks={len(peaks_indices)} lpm={lpm_val:.1f} df_hz={df_hz_val:.2f}")

        # =====================================================
        # 4) RITMO
        # =====================================================
        try:
            res_ritmo = bloque_ritmo_func(lpm=lpm_val, df_hz=df_hz_val)
        except Exception as e:
            res_ritmo = {"error": str(e), "score_ritmo": 0.0, "confidence": 0.0, "flags": ["RITMO_EXCEPTION"]}

        if not isinstance(res_ritmo.get("flags"), list):
            res_ritmo["flags"] = []

        # =====================================================
        # 5) T-WAVE (actualiza peaks_final)
        # =====================================================
        try:
            res_twave = compute_twave_discriminator_v10_1(
                ecg_window=sig_250,
                fs=float(self.fs_target),
                peaks_indices=peaks_indices,
            )
        except Exception as e:
            res_twave = {"error": str(e), "confidence": 0.0, "flags": ["TWAVE_EXCEPTION"]}

        pf = res_twave.get("peaks_filtered", None)
        peaks_final = list(map(int, pf)) if pf is not None else list(peaks_indices)

        # =====================================================
        # 6) QRS WIDTH (una vez)
        # =====================================================
        try:
            res_qrsw = bloque_qrs_width_v10(
                ecg_window=sig_250,
                fs=int(self.fs_target),
                lpm=lpm_val if np.isfinite(lpm_val) else None,
                instability=None,
                score_caos=None,
                amp_ptp_mv=_nan(amp_ptp),
            )
            qrs_score, qrs_flags = score_qrs_width_v10(res_qrsw)
            res_qrsw["score_qrs_width"] = int(qrs_score)   # alias uniforme
            res_qrsw["score_flags"] = list(qrs_flags)

            qrs_ms = res_qrsw.get("qrs_width_ms", np.nan)
            print(f"DEBUG qrs_width: qrs_ms={_nan(qrs_ms):.1f} score={qrs_score} flags={qrs_flags}")
        except Exception as e:
            res_qrsw = {"error": str(e), "score_qrs_width": 0, "confidence": 0.0, "flags": ["QRSW_EXCEPTION"]}

        # ---- Contexto estructurado QRS -> Ritmo (SIN tocar score) ----
        try:
            res_ritmo["qrs_width_ms"] = float(res_qrsw.get("qrs_width_ms", np.nan))
            res_ritmo["qrs_class"] = res_qrsw.get("classification", None)
            res_ritmo["qrs_score_width"] = int(res_qrsw.get("score_width", res_qrsw.get("score_qrs_width", 0)))

            if "QRS_NARROW_VETO" in (res_qrsw.get("flags") or []):
                if "RITMO_CONTEXT_QRS_NARROW" not in res_ritmo["flags"]:
                    res_ritmo["flags"].append("RITMO_CONTEXT_QRS_NARROW")
        except Exception:
            pass

        # =====================================================
        # 7) AXIS
        # =====================================================
        try:
            res_axis = bloque_axis_v10(ecg_window=sig_250, fs=int(self.fs_target))
        except Exception as e:
            res_axis = {"error": str(e), "score_axis": 0.0, "confidence": 0.0, "flags": ["AXIS_EXCEPTION"]}

        # =====================================================
        # 8) ORGANIZACIÓN
        # =====================================================
        try:
            res_org = bloque_organizacion_v10_1(
                ecg_window=sig_250,
                fs=float(self.fs_target),
                peaks_indices=peaks_final,
                twave_res=res_twave,
            )
        except Exception as e:
            res_org = {"error": str(e), "organization_score": 0.0, "confidence": 0.0, "flags": ["ORG_EXCEPTION"]}

        # =====================================================
        # 9) CAOS
        # =====================================================
        try:
            res_caos = bloque_caos_v10(rr_ms_valid=rr_valid)
        except Exception as e:
            res_caos = {"error": str(e), "score_caos": 0.0, "instability": 0.0, "confidence": 0.0, "flags": ["CAOS_EXCEPTION"]}

        # ---- Contexto QRS -> Caos (SOLO flag; no tocar score) ----
        try:
            flags = res_caos.get("flags")
            if not isinstance(flags, list):
                flags = []
            if "QRS_NARROW_VETO" in (res_qrsw.get("flags") or []):
                if "CAOS_CONTEXT_QRS_NARROW" not in flags:
                    flags.append("CAOS_CONTEXT_QRS_NARROW")
            res_caos["flags"] = flags
        except Exception:
            pass

        # =====================================================
        # 10) ENERGÍA
        # =====================================================
        try:
            res_energy = bloque_energia_v10_1(
                ecg_window=sig_250,
                fs=float(self.fs_target),
                df_hz=df_hz_val,
                sqi=sqi01,
                amp_ptp=_nan(amp_ptp),
                cpr_detected=bool(cpr_detected),
            )
        except TypeError:
            try:
                res_energy = bloque_energia_v10_1(
                    ecg_window=sig_250,
                    fs=float(self.fs_target),
                    df_hz=df_hz_val,
                    sqi=sqi01,
                    cpr_detected=bool(cpr_detected),
                )
            except Exception as e:
                res_energy = {"error": str(e), "score_energy": 0.0, "confidence": 0.0, "flags": ["ENERGY_EXCEPTION"]}
        except Exception as e:
            res_energy = {"error": str(e), "score_energy": 0.0, "confidence": 0.0, "flags": ["ENERGY_EXCEPTION"]}

        # =====================================================
        # 11) MORFOLOGÍA
        # =====================================================
        try:
            res_morph = bloque_morfologia_v10_1(qrs_res=res_qrsw, axis_res=res_axis, amp_res=res_amp)
        except Exception as e:
            res_morph = {"error": str(e), "score_morphology": 0.0, "confidence": 0.0, "flags": ["MORPH_EXCEPTION"]}

        # =====================================================
        # 12) RESPIRACIÓN
        # =====================================================
        try:
            res_resp = bloque_respiracion_v10(
                ecg_window=sig_250,
                fs_ecg=int(self.fs_target),
                score_caos=_as_float(res_caos.get("score_caos", 0.0), 0.0),
                instability=res_caos.get("instability"),
                resp_window=resp_segment,
                fs_resp=int(fs_resp) if fs_resp is not None else None,
            )
        except Exception as e:
            res_resp = {"error": str(e), "score_resp_rate": 0, "confidence": 0.0, "flags": ["RESP_EXCEPTION"]}

        # =====================================================
        # 13) IMPEDANCIA
        # =====================================================
        if imp_segment is not None and len(imp_segment) > 0 and fs_imp is not None:
            try:
                res_imp = bloque_impedancia_v10(imp_segment, float(fs_imp))
            except Exception as e:
                res_imp = {"error": str(e), "score_impedance": 0.0, "confidence": 0.0, "flags": ["IMP_EXCEPTION"]}

        # =====================================================
        # RETURN
        # =====================================================
        return decision_ia, {
            "decision_ia": decision_ia,
            "blocks": {
                "ruido": res_noise,
                "amplitud": res_amp,
                "lpm_out": lpm_out,
                "ritmo": res_ritmo,
                "twave": res_twave,
                "qrs_width": res_qrsw,
                "axis": res_axis,
                "organizacion": res_org,
                "caos": res_caos,
                "energia": res_energy,
                "morfologia": res_morph,
                "respiracion": res_resp,
                "impedancia": res_imp,
            },
        }

# -----------------------------
# 7) REPORTE
# -----------------------------
ORDER = [
    "ruido", "amplitud", "lpm_out", "ritmo", "twave",
    "qrs_width", "axis",
    "organizacion", "caos", "energia", "morfologia",
    "respiracion", "impedancia",
]

SCORE_KEYS = {
    "ruido":        ["score_noise"],
    "amplitud":     ["score_amp", "score_amplitud", "amp_score", "amp_ptp_mv", "amp_ptp"],
    "ritmo":        ["score_ritmo"],
    "twave":        ["score_twave_veto", "score_twave"],
    "qrs_width":    ["score_qrs_width", "score_width"],
    "axis":         ["score_axis"],
    "organizacion": ["organization_score"],
    "caos":         ["score_caos"],
    "energia":      ["score_energy"],
    "morfologia":   ["score_morphology", "score_morfologia"],
    "respiracion":  ["score_resp_rate"],
    "impedancia":   ["score_impedance"],
}

def _pick_score(res: Dict[str, Any], keys: List[str]) -> Any:
    for k in keys:
        if k in res:
            return res.get(k)
    return None

def print_report(blocks: Dict[str, Any]) -> None:
    print("\n📦 BLOQUES (reporte completo):")
    for name in ORDER:
        res = blocks.get(name)

        if res is None:
            print(f" - {name:12s}: ❌ NO_EXISTE_EN_DBG")
            continue
        if not isinstance(res, dict) or len(res) == 0:
            print(f" - {name:12s}: ⚠️ VACIO/INVALIDO -> {res}")
            continue

        score = _pick_score(res, SCORE_KEYS.get(name, []))
        conf_raw = res.get("confidence", res.get("resp_confidence", res.get("energy_confidence", None)))
        conf_pct = _conf_to_pct(conf_raw)
        flags = res.get("flags", res.get("score_flags", []))
        err = res.get("error")

        line = f" - {name:12s}: score={score} conf={conf_pct if conf_pct is not None else conf_raw}"
        if err:
            line += f" ❗error={err}"
        if flags:
            line += f" flags={flags[:6]}" + ("..." if len(flags) > 6 else "")
        print(line)

# -----------------------------
# 8) MAIN
# -----------------------------
if __name__ == "__main__":
    print("🧪 Test rápido PintosCoreV10_NoRules")

    class MockBrain:
        def infer_window(self, x, fs): return {"p_ens": 0.0}
        def reset(self): pass

    core = PintosCoreV10_NoRules(brain=MockBrain(), fs_target=250.0)

    fs = 250
    duration_sec = 8
    samples = fs * duration_sec
    t = np.linspace(0, duration_sec, samples, endpoint=False)

    ecg_dummy = (0.05 * np.random.randn(samples)).astype(np.float32)
    peaks_true = np.arange(100, samples, int(0.4 * fs))  # ~150 LPM
    for p in peaks_true:
        if p + 10 < samples:
            ecg_dummy[p:p+10] += (1.5 * np.bartlett(10)).astype(np.float32)

    imp_dummy = (1.0 + 0.5 * np.sin(2 * np.pi * 0.5 * t) + 0.02 * np.random.randn(samples)).astype(np.float32)

    print("\n▶️ Ejecutando step...")
    decision, dbg = core.step(ecg_segment=ecg_dummy, fs_in=fs, imp_segment=imp_dummy, fs_imp=fs)

    print("\n--- RESULTADOS ---")
    print(f"Decision IA: {decision}")

    blocks = dbg.get("blocks", {})
    print_report(blocks)

    print("\n✅ Test completado.")