#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import sys
from typing import Any, Dict

import numpy as np

# ============================================================
# PATH
# ============================================================
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ============================================================
# IMPORT DEL BLOQUE REAL
# ============================================================
try:
    import dea_core.engine_v10.blocks.bloque_qrs_witdh_v10 as m
except Exception as e:
    print("❌ No pude importar el módulo del bloque (witdh).")
    print("   Error:", e)
    sys.exit(1)

print(f"USING BLOCK FILE: {getattr(m, '__file__', '<?>')}")

bloque_qrs_width_v10 = getattr(m, "bloque_qrs_width_v10", None)
if bloque_qrs_width_v10 is None:
    print("❌ El módulo no expone bloque_qrs_width_v10.")
    sys.exit(1)

_preprocess_ecg_for_qrs = (
    getattr(m, "_preprocess_ecg_for_qrs", None)
    or getattr(m, "_preprocess_hf", None)
)

if _preprocess_ecg_for_qrs is None:
    print("⚠️ ADVERTENCIA: No encuentro prepro HF expuesta. El test de 'lo que ve HF' fallará.")

# ============================================================
# GENERADOR
# ============================================================
def generate_wide_qrs_train(
    fs: float = 250.0,
    duration_sec: float = 4.0,
    hr_bpm: float = 90.0,
    qrs_ms: float = 160.0,
    amp_mv: float = 1.2,
    baseline_wander_hz: float = 0.25,
    noise_std: float = 0.02,
    texture_hz: float = 15.0,
    texture_gain: float = 0.30,
) -> np.ndarray:
    n = int(duration_sec * fs)
    t = np.arange(n) / fs

    x = (noise_std * np.random.randn(n) + 0.03 * np.sin(2 * np.pi * baseline_wander_hz * t)).astype(np.float32)

    rr = int(fs * 60.0 / hr_bpm)
    qrs_samples = max(10, int(fs * (qrs_ms / 1000.0)))

    sigma = qrs_samples / 4.0
    tp = np.arange(qrs_samples)
    center = (qrs_samples - 1) / 2.0
    base = np.exp(-0.5 * ((tp - center) / sigma) ** 2)

    tex = np.sin(2 * np.pi * texture_hz * (tp / fs))
    pulse = 0.7 * base + (texture_gain * base * tex)
    pulse = (pulse / (np.max(np.abs(pulse)) + 1e-9) * amp_mv).astype(np.float32)

    start = int(0.1 * fs)
    idx = start
    while idx + qrs_samples < n:
        x[idx : idx + qrs_samples] += pulse
        idx += rr

    return x

def _ptp(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0: return 0.0
    return float(np.max(x) - np.min(x))

# ============================================================
# RUNNER
# ============================================================
def run_case(hr_bpm: float, qrs_ms: float, fs: int = 250) -> None:
    sig = generate_wide_qrs_train(fs=float(fs), duration_sec=4.0, hr_bpm=hr_bpm, qrs_ms=qrs_ms)

    print("\n" + "=" * 72)
    print(f"--- DEBUG QRS WIDTH (TREN) | HR={hr_bpm:.0f} bpm | QRS_target={qrs_ms:.0f} ms ---")

    if _preprocess_ecg_for_qrs:
        try:
            w_hf = _preprocess_ecg_for_qrs(sig, int(fs))
            thr = 0.30 * float(np.max(np.abs(w_hf)) + 1e-9)
            apparent = float(np.sum(np.abs(w_hf) > thr) / fs * 1000.0)
            print(f"INFO PREPRO: PTP_raw={_ptp(sig):.2f}, PTP_hf={_ptp(w_hf):.2f}, Width_aparente_global={apparent:.1f}ms")
        except Exception as e:
            print("INFO PREPRO: (falló)", e)

    res: Dict[str, Any] = bloque_qrs_width_v10(
        ecg_window=sig,
        fs=fs,
        lpm=float(hr_bpm),
        instability=None,
        score_caos=None,
        amp_ptp_mv=_ptp(sig),
    )

    print("\n--- RESULTADO BLOQUE ---")
    print(f"Clasificación       : {res.get('classification')}")
    print(f"Confianza           : {res.get('confidence')}")
    print(f"Final QRS Width     : {res.get('qrs_width_ms')} ms")
    if "qrs_hf_width_ms" in res:
        print(f"  -> HF Width       : {res.get('qrs_hf_width_ms')} ms")
    if "qrs_clinical_width_ms" in res:
        print(f"  -> Clinical Width : {res.get('qrs_clinical_width_ms')} ms")

    print("\n--- DEBUG INTERNO ---")
    dbg_keys = [k for k in res.keys() if k.startswith("_debug")]
    if not dbg_keys:
        print("(No se encontraron claves _debug_*. Revisa que el bloque las esté devolviendo)")
    else:
        for k in sorted(dbg_keys):
            print(f"{k:25s} : {res.get(k)}")

    # Check físico real (independiente de half windows)
    if "_debug_rr_ms" in res and res.get("qrs_width_ms"):
        rr = float(res["_debug_rr_ms"])
        w = float(res["qrs_width_ms"])
        pct = 100.0 * w / rr if rr > 0 else 0.0
        print(f"\nCHECK FISICO: QRS={w:.1f} ms ocupa {pct:.1f}% del RR={rr:.1f} ms")

def main() -> None:
    run_case(hr_bpm=90.0, qrs_ms=160.0, fs=250)
    run_case(hr_bpm=210.0, qrs_ms=160.0, fs=250)

if __name__ == "__main__":
    main()
