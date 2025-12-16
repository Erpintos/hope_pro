#!/usr/bin/env python3
# pintos_test/test_pintos_prueba_fullblocks_v10.py
# FULL BLOCKS: todos los bloques “salen a jugar” (diagnóstico + trazabilidad, sin rules)

from __future__ import annotations

import os
import sys
import inspect
import numpy as np
from scipy import signal
from dataclasses import dataclass
from typing import Tuple, Dict, Any, Optional, List

# -----------------------------
# 1) PATHS (ajusta si hace falta)
# -----------------------------
# Ajuste dinámico para encontrar la raíz del proyecto
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir) # sube un nivel desde pintos_test

if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Añadimos rutas de dea_core por si acaso no está instalado como paquete
sys.path.insert(0, os.path.join(project_root, "dea_core"))
sys.path.insert(0, os.path.join(project_root, "dea_core/engine_v10"))
sys.path.insert(0, os.path.join(project_root, "dea_core/engine_v10/blocks"))

# -----------------------------
# 2) IMPORTS BLOQUES (con fallbacks)
# -----------------------------
# Ruido
try:
    from dea_core.engine_v10.blocks.bloque_ruido_v10 import bloque_ruido_v10_1 as bloque_ruido_v10
except Exception:
    from dea_core.engine_v10.blocks.bloque_ruido_v10 import bloque_ruido as bloque_ruido_v10

# Amplitud
try:
    from dea_core.engine_v10.blocks.bloque_amplitud_v10 import compute_amp_block_v10
except Exception:
    from dea_core.engine_v10.blocks.bloque_amplitud_v10 import bloque_amplitud_v10 as compute_amp_block_v10

# Ritmo
try:
    from dea_core.engine_v10.blocks.bloque_ritmo_velocimetro_v10 import bloque_ritmo_velocimetro_v10_2 as bloque_ritmo_func
except Exception:
    from dea_core.engine_v10.blocks.bloque_ritmo_velocimetro_v10 import bloque_ritmo_velocimetro as bloque_ritmo_func

# Energía
try:
    from dea_core.engine_v10.blocks.bloque_energia_v10_1 import bloque_energia_v10_1
except Exception:
    from dea_core.engine_v10.blocks.bloque_energia_v10 import bloque_energia_v10_1

# Caos
from dea_core.engine_v10.blocks.bloque_caos_v10 import compute_caos_block_v10 as bloque_caos_v10

# QRS width
from dea_core.engine_v10.blocks.bloque_qrs_witdh_v10 import bloque_qrs_width_v10, score_qrs_width_v10

# T-wave
try:
    from dea_core.engine_v10.blocks.bloque_twave_discriminator_v10 import compute_twave_discriminator_v10_2 as compute_twave_discriminator_v10
except Exception:
    from dea_core.engine_v10.blocks.bloque_twave_discriminator_v10 import compute_twave_discriminator_v10 as compute_twave_discriminator_v10

# Organización
from dea_core.engine_v10.blocks.bloque_coherencia_organizacion_v10 import bloque_organizacion_v10_1

# Morfología
from dea_core.engine_v10.blocks.bloque_morfologia_v10 import bloque_morfologia_from_blocks as bloque_morfologia_v10

# Axis
from dea_core.engine_v10.blocks.bloque_axis_v10 import bloque_axis_v10

# Respiración
from dea_core.engine_v10.blocks.bloque_respiracion_v10 import bloque_respiracion_v10_1 as bloque_respiracion_v10

# Impedancia
from dea_core.engine_v10.blocks.bloque_impedancia_v10 import bloque_impedancia_v10_1 as bloque_impedancia_v10


# -----------------------------
# 3) UTILIDADES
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

def _ensure_list(x: Any) -> List[Any]:
    if isinstance(x, list):
        return x
    if x is None:
        return []
    return [x]

def _conf_to_pct(conf: Any) -> Optional[float]:
    """Normaliza confidence a % (acepta 0..1 o 0..100)."""
    if conf is None:
        return None
    try:
        c = float(conf)
        if not np.isfinite(c):
            return None
        return 100.0 * c if c <= 1.0 else c
    except Exception:
        return None

def _call_compat(func, **kwargs):
    """
    Llama a func con solo los kwargs que acepte su firma.
    Evita: unexpected keyword argument.
    """
    try:
        sig = inspect.signature(func)
        accepted = set(sig.parameters.keys())
        filtered = {k: v for k, v in kwargs.items() if k in accepted}
        return func(**filtered)
    except Exception:
        # si signature falla o algo raro, intenta directo
        return func(**kwargs)

def _welch_df_hz(ecg: np.ndarray, fs: float, band: Tuple[float, float] = (3.0, 12.0)) -> Tuple[float, Dict[str, Any]]:
    """
    DF_WELCH_LOCAL: frecuencia dominante en banda FV-like (default 3-12 Hz).
    """
    x = np.asarray(ecg, dtype=np.float32).flatten()
    x = x - np.mean(x)
    n = x.size
    if n < int(fs * 1.0):
        return float("nan"), {"is_valid": False, "flags": ["DF_TOO_SHORT"]}

    # --- CORRECCIÓN FINAL AQUÍ ---
    # Calculamos nperseg asegurándonos de que 'n' también está dentro de la función min()
    nperseg = int(min(max(256, 2 ** int(np.floor(np.log2(max(64, n // 2))))), 1024, n))
    
    f, pxx = signal.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant")

    lo, hi = float(band[0]), float(band[1])
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return float("nan"), {"is_valid": False, "flags": ["DF_BAND_EMPTY"]}

    f_band = f[mask]
    p_band = pxx[mask]
    idx = int(np.argmax(p_band))
    df = float(f_band[idx])
    return df, {"is_valid": True, "band_hz": [lo, hi], "nperseg": int(nperseg), "flags": ["DF_WELCH_LOCAL"]}

def _get_lpm_out_v10(ecg_250: np.ndarray, fs: float) -> Dict[str, Any]:
    """
    LPM + RR limpio + DF estable (DF_WELCH_LOCAL).
    Minimiza picos falsos: thresholds por robustez + distancia fisiológica.
    """
    x = np.asarray(ecg_250, dtype=np.float32).flatten()
    x = x - np.mean(x)

    # filtro suave para picos (sin cargarnos morfología)
    try:
        b, a = signal.butter(2, [5.0/(fs/2), 20.0/(fs/2)], btype="bandpass")
        xf = signal.filtfilt(b, a, x).astype(np.float32)
    except Exception:
        xf = x

    # umbral robusto por MAD
    med = np.median(xf)
    mad = np.median(np.abs(xf - med)) + 1e-9
    thr = float(med + 4.0 * mad)

    # distancia mínima: 250 ms -> max 240 lpm aprox
    min_dist = int(fs * 0.25)

    peaks, props = signal.find_peaks(xf, distance=min_dist, height=thr)
    peaks = peaks.astype(int)

    flags = ["LPM_FIND_PEAKS"]

    # RR ms (limpio, en lista float)
    rr_ms: List[float] = []
    if peaks.size > 1:
        rr = np.diff(peaks).astype(np.float32) / float(fs) * 1000.0
        rr_ms = [float(v) for v in rr if np.isfinite(v) and v > 150.0]  # >150ms (<=400 lpm)

    # LPM preferente por mediana RR (más estable que “contar picos”)
    lpm = float("nan")
    if len(rr_ms) >= 2:
        rr_med = float(np.median(rr_ms))
        if rr_med > 0:
            lpm = 60000.0 / rr_med
            flags.append("LPM_FROM_MEDIAN_RR")
    else:
        duration_min = (x.size / float(fs)) / 60.0
        lpm = (float(peaks.size) / duration_min) if duration_min > 0 else 0.0
        flags.append("LPM_FROM_COUNT")

    # DF (Welch local) en banda FV-like
    df_hz, df_dbg = _welch_df_hz(x, fs, band=(3.0, 12.0))
    flags += _ensure_list(df_dbg.get("flags"))

    return {
        "peaks_indices": peaks.tolist(),
        "lpm": float(lpm),
        "rr_ms_valid": rr_ms,
        "df_hz": float(df_hz) if np.isfinite(df_hz) else float("nan"),
        "df_dbg": df_dbg,
        "flags": flags,
    }

# -----------------------------
# 4) MOCK BRAIN
# -----------------------------
class MockBrainSilent:
    def reset(self): pass
    def infer_window(self, sig, fs): return {"p_ens": 0.0}

# -----------------------------
# 5) CORE (sin rules)
# -----------------------------
@dataclass
class PintosCoreV10_NoRules:
    brain: Any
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

        # placeholders (garantiza “todos salen a jugar” sin romper retorno)
        res_noise  = {"error": "NOT_RUN", "score_noise": 0, "confidence": 0.0, "flags": ["NOISE_NOT_RUN"]}
        res_amp    = {"error": "NOT_RUN", "confidence": 0.0, "flags": ["AMP_NOT_RUN"]}
        lpm_out    = {"error": "NOT_RUN", "lpm": np.nan, "df_hz": np.nan, "rr_ms_valid": [], "peaks_indices": [], "flags": ["LPM_NOT_RUN"]}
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

        # 0) PREPRO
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

        # 0.5) IA (mock)
        brain_raw = self.brain.infer_window(sig_250, self.fs_target)
        p_ens = float(brain_raw.get("p_ens", 0.0))
        decision_ia = "SHOCK" if (self.ia_threshold is not None and p_ens >= float(self.ia_threshold)) else "NO_SHOCK"

        # 1) RUIDO
        try:
            res_noise = bloque_ruido_v10(sig_250, fs=int(self.fs_target), sqi_struct=None)
        except Exception as e:
            res_noise = {"error": str(e), "score_noise": 0, "confidence": 0.0, "flags": ["NOISE_EXCEPTION"]}
        sqi01 = _as_float(res_noise.get("confidence", 0.0)) / 100.0

        # 2) AMPLITUD
        try:
            res_amp = compute_amp_block_v10(sig_250, fs=float(self.fs_target))
        except Exception as e:
            res_amp = {"error": str(e), "confidence": 0.0, "flags": ["AMP_EXCEPTION"]}
        amp_ptp = res_amp.get("amp_ptp_mv", res_amp.get("amp_ptp", np.nan))

        # 3) LPM / RR / DF
        lpm_out = _get_lpm_out_v10(sig_250, fs=float(self.fs_target))
        peaks_indices = list(map(int, lpm_out.get("peaks_indices", [])))
        peaks_final = list(peaks_indices)  # SIEMPRE definido

        lpm_val = _nan(lpm_out.get("lpm"))
        df_hz_val = _nan(lpm_out.get("df_hz"))
        rr_valid = _ensure_list(lpm_out.get("rr_ms_valid", []))
        rr_valid = [float(v) for v in rr_valid if v is not None and np.isfinite(float(v))]

        print(f"DEBUG peaks/lpm/df: n_peaks={len(peaks_indices)} lpm={lpm_val:.1f} df_hz={df_hz_val:.2f}")

        # 4) RITMO
        try:
            res_ritmo = bloque_ritmo_func(lpm=lpm_val, df_hz=df_hz_val)
        except Exception as e:
            res_ritmo = {"error": str(e), "score_ritmo": 0.0, "confidence": 0.0, "flags": ["RITMO_EXCEPTION"]}
        res_ritmo["flags"] = _ensure_list(res_ritmo.get("flags"))

        # 5) T-WAVE (actualiza peaks_final)
        try:
            res_twave = compute_twave_discriminator_v10(ecg_window=sig_250, fs=float(self.fs_target), peaks_indices=peaks_indices)
        except Exception as e:
            res_twave = {"error": str(e), "confidence": 0.0, "flags": ["TWAVE_EXCEPTION"]}
        res_twave["flags"] = _ensure_list(res_twave.get("flags"))

        pf = res_twave.get("peaks_filtered", None)
        peaks_final = list(map(int, pf)) if pf is not None else list(peaks_indices)

        # 6) QRS WIDTH (una vez)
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
            res_qrsw["score_qrs_width"] = int(qrs_score)
            res_qrsw["score_flags"] = list(qrs_flags)
            res_qrsw["flags"] = _ensure_list(res_qrsw.get("flags"))

            qrs_ms = res_qrsw.get("qrs_width_ms", np.nan)
            print(f"DEBUG qrs_width: qrs_ms={_nan(qrs_ms):.1f} score={qrs_score} flags={qrs_flags}")
        except Exception as e:
            res_qrsw = {"error": str(e), "score_qrs_width": 0, "confidence": 0.0, "flags": ["QRSW_EXCEPTION"]}

        # Contexto estructurado QRS -> Ritmo (SIN tocar score)
        try:
            res_ritmo["qrs_width_ms"] = float(res_qrsw.get("qrs_width_ms", np.nan))
            res_ritmo["qrs_class"] = res_qrsw.get("classification", None)
            res_ritmo["qrs_score_width"] = int(res_qrsw.get("score_width", res_qrsw.get("score_qrs_width", 0)))
            if "QRS_NARROW_VETO" in (res_qrsw.get("flags") or []):
                if "RITMO_CONTEXT_QRS_NARROW" not in res_ritmo["flags"]:
                    res_ritmo["flags"].append("RITMO_CONTEXT_QRS_NARROW")
        except Exception:
            pass

        # 7) AXIS (sin pasar peaks si no los acepta)
        try:
            res_axis = _call_compat(bloque_axis_v10, ecg_window=sig_250, fs=int(self.fs_target), peaks_indices=peaks_final)
        except Exception as e:
            res_axis = {"error": str(e), "score_axis": 0.0, "confidence": 0.0, "flags": ["AXIS_EXCEPTION"]}
        res_axis["flags"] = _ensure_list(res_axis.get("flags"))

        # 8) ORGANIZACIÓN
        try:
            res_org = bloque_organizacion_v10_1(ecg_window=sig_250, fs=float(self.fs_target), peaks_indices=peaks_final, twave_res=res_twave)
        except Exception as e:
            res_org = {"error": str(e), "organization_score": 0.0, "confidence": 0.0, "flags": ["ORG_EXCEPTION"]}
        res_org["flags"] = _ensure_list(res_org.get("flags"))

        # 9) CAOS (RR real)
        try:
            res_caos = bloque_caos_v10(rr_ms_valid=rr_valid)
        except Exception as e:
            res_caos = {"error": str(e), "score_caos": 0.0, "instability": 0.0, "confidence": 0.0, "flags": ["CAOS_EXCEPTION"]}

        # Contexto QRS -> Caos (SOLO flag)
        try:
            flags = _ensure_list(res_caos.get("flags"))
            if "QRS_NARROW_VETO" in (res_qrsw.get("flags") or []):
                if "CAOS_CONTEXT_QRS_NARROW" not in flags:
                    flags.append("CAOS_CONTEXT_QRS_NARROW")
            res_caos["flags"] = flags
        except Exception:
            pass

        # 10) ENERGÍA (compat: a veces no acepta amp_ptp)
        try:
            res_energy = _call_compat(
                bloque_energia_v10_1,
                ecg_window=sig_250,
                fs=float(self.fs_target),
                df_hz=df_hz_val,
                sqi=sqi01,
                amp_ptp=_nan(amp_ptp),
                cpr_detected=bool(cpr_detected),
            )
        except Exception as e:
            res_energy = {"error": str(e), "score_energy": 0.0, "confidence": 0.0, "flags": ["ENERGY_EXCEPTION"]}
        res_energy["flags"] = _ensure_list(res_energy.get("flags"))

        # 11) MORFOLOGÍA
        try:
            res_morph = bloque_morfologia_v10(qrs_res=res_qrsw, axis_res=res_axis, amp_res=res_amp)
        except Exception as e:
            res_morph = {"error": str(e), "score_morphology": 0.0, "confidence": 0.0, "flags": ["MORPH_EXCEPTION"]}
        res_morph["flags"] = _ensure_list(res_morph.get("flags"))

        # 12) RESPIRACIÓN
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
        res_resp["flags"] = _ensure_list(res_resp.get("flags"))

        # 13) IMPEDANCIA (compat: a veces firma es (imp_window, fs) o (imp_segment, fs))
        if imp_segment is not None and len(imp_segment) > 0 and fs_imp is not None:
            try:
                res_imp = _call_compat(bloque_impedancia_v10, imp_window=imp_segment, fs=float(fs_imp))
            except Exception:
                try:
                    res_imp = bloque_impedancia_v10(imp_segment, float(fs_imp))
                except Exception as e:
                    res_imp = {"error": str(e), "score_impedance": 0.0, "confidence": 0.0, "flags": ["IMP_EXCEPTION"]}
        res_imp["flags"] = _ensure_list(res_imp.get("flags"))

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
# 6) REPORT
# -----------------------------
ORDER = [
    "ruido",
    "amplitud",
    "lpm_out",
    "ritmo",
    "twave",
    "qrs_width",
    "axis",
    "organizacion",
    "caos",
    "energia",
    "morfologia",
    "respiracion",
    "impedancia",
]

SCORE_KEYS = {
    "ruido":        ["score_noise"],
    "amplitud":     ["score_amp", "score_amplitud", "amp_score"],
    "lpm_out":      ["score_lpm"],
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

def _pick_score(res: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for k in keys:
        if k in res:
            try:
                v = float(res.get(k))
                return v if np.isfinite(v) else None
            except Exception:
                return None
    return None

def print_full_report(decision: str, dbg: Dict[str, Any]) -> None:
    print("\n--- RESULTADOS ---")
    print("Decision IA:", dbg.get("decision_ia"))

    blocks = dbg.get("blocks", {})
    total = 0.0

    print("\n📦 BLOQUES (FULL):")
    for name in ORDER:
        res = blocks.get(name, None)
        if not isinstance(res, dict):
            print(f" - {name:12s}: ❌ NO_EXISTE/INVALID -> {type(res)}")
            continue

        score = _pick_score(res, SCORE_KEYS.get(name, []))
        conf_pct = _conf_to_pct(res.get("confidence", None))
        flags = res.get("flags", res.get("score_flags", []))
        flags = _ensure_list(flags)
        err = res.get("error", None)

        # suma/resta (diagnóstico)
        sign = "·"
        if score is not None:
            if score > 0: sign = "+"
            elif score < 0: sign = "-"
            total += float(score)

        line = f" - {name:12s}: {sign} score={score} conf={conf_pct}"
        if err:
            line += f" ❗error={err}"
        if flags:
            line += f" flags={flags[:8]}" + ("..." if len(flags) > 8 else "")
        print(line)

    print(f"\nΣ score (diagnóstico): {total:.3f}")
    print("\n✅ Test completado.")


# -----------------------------
# 7) MAIN
# -----------------------------
def _make_dummy_ecg(fs: int = 250, duration_sec: int = 8) -> np.ndarray:
    # señal “rápida” con picos tipo QRS para que todo tenga input
    n = fs * duration_sec
    t = np.linspace(0, duration_sec, n, endpoint=False)
    x = 0.05 * np.random.randn(n).astype(np.float32)
    peaks = np.arange(int(0.4 * fs), n, int(0.4 * fs))  # ~150 lpm
    for p in peaks:
        if p + 10 < n:
            x[p:p+10] += (1.5 * np.bartlett(10)).astype(np.float32)
    return x

def _make_dummy_imp(fs: int = 250, duration_sec: int = 8) -> np.ndarray:
    n = fs * duration_sec
    t = np.linspace(0, duration_sec, n, endpoint=False)
    return (1.0 + 0.5 * np.sin(2*np.pi*0.5*t) + 0.02*np.random.randn(n)).astype(np.float32)

if __name__ == "__main__":
    print("🧪 Test FULL BLOCKS PintosCoreV10_NoRules")

    brain = MockBrainSilent()
    core = PintosCoreV10_NoRules(brain=brain, fs_target=250.0, ia_threshold=0.50)

    fs = 250
    ecg = _make_dummy_ecg(fs=fs, duration_sec=8)
    imp = _make_dummy_imp(fs=fs, duration_sec=8)

    print("\n▶️ Ejecutando step...")
    decision, dbg = core.step(ecg_segment=ecg, fs_in=fs, imp_segment=imp, fs_imp=fs)
    print_full_report(decision, dbg)
