#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST SINTÉTICO – BASELINE / DRIFT / WANDER – Pintos V10
Versión corregida: ECG sintético con QRS (no seno de 1 Hz).
"""

import numpy as np
from pintos_v10 import compute_baseline_context_v10


def print_case_header(title: str):
    print("-" * 80)
    print(f"Caso: {title}")
    print("-" * 80)


def print_result(res: dict, fs: float, ecg: np.ndarray):
    n_samples = ecg.size
    dur = n_samples / fs if fs > 0 else 0.0

    level = float(res.get("baseline_level_mv", 0.0))
    drift = float(res.get("baseline_drift_mv_s", 0.0))
    wander = float(res.get("baseline_wander_mv", 0.0))
    tag = str(res.get("baseline_tag", "unknown"))
    is_valid = bool(res.get("is_valid", False))
    flags = res.get("flags", [])

    print(f"n_samples          : {n_samples}")
    print(f"duración ventana(s): {dur:5.3f}")
    print(f"baseline_level_mv  : {level:+6.3f}")
    print(f"baseline_drift_mv_s: {drift:+6.4f}")
    print(f"baseline_wander_mv : {wander:6.4f}")
    print(f"baseline_tag       : {tag}")
    print(f"is_valid           : {is_valid}")
    print(f"flags              : {', '.join(flags) if flags else '-'}")
    print()


def synth_ecg_with_qrs(
    t: np.ndarray,
    fs: float,
    hr_bpm: float = 75.0,
    qrs_amp_mv: float = 1.0,
    qrs_width_s: float = 0.035,
    t_amp_mv: float = 0.25,
    t_delay_s: float = 0.22,
    t_width_s: float = 0.10,
    noise_std_mv: float = 0.01,
) -> np.ndarray:
    """
    ECG sintético simple:
      - QRS como picos gaussianos estrechos
      - Onda T como gaussiana ancha
      - Ruido blanco bajo
    """
    rr = 60.0 / max(hr_bpm, 1e-6)
    beat_times = np.arange(0.3, t[-1] + rr, rr)  # empieza en 0.3s

    ecg = np.zeros_like(t, dtype=np.float32)

    # QRS
    sigma_qrs = max(qrs_width_s, 1e-3) / 2.355  # FWHM -> sigma
    for bt in beat_times:
        ecg += qrs_amp_mv * np.exp(-0.5 * ((t - bt) / sigma_qrs) ** 2).astype(np.float32)

        # T wave
        sigma_t = max(t_width_s, 1e-3) / 2.355
        ecg += t_amp_mv * np.exp(-0.5 * ((t - (bt + t_delay_s)) / sigma_t) ** 2).astype(np.float32)

    # Ruido bajo
    if noise_std_mv > 0:
        ecg += (noise_std_mv * np.random.randn(t.size)).astype(np.float32)

    return ecg


def main():
    np.random.seed(0)  # reproducible
    fs = 250.0
    T = 4.0
    t = np.arange(0.0, T, 1.0 / fs)

    print()
    print("=" * 80)
    print("TEST SINTÉTICO – BASELINE / DRIFT / WANDER – Pintos V10")
    print("=" * 80)

    # ECG base (fijo) para todos los casos: QRS reales + ruido leve
    ecg_base = synth_ecg_with_qrs(
        t=t,
        fs=fs,
        hr_bpm=75.0,
        qrs_amp_mv=1.0,
        qrs_width_s=0.035,
        t_amp_mv=0.20,
        noise_std_mv=0.01,
    )

    # ----------------------------------------------------------------------
    # 1) ECG estable, baseline ≈ 0 mV
    # ----------------------------------------------------------------------
    print_case_header("1) ECG estable, baseline ~0 mV")
    ecg1 = ecg_base.copy()
    res1 = compute_baseline_context_v10(ecg1, fs)
    print_result(res1, fs, ecg1)

    # ----------------------------------------------------------------------
    # 2) ECG estable con offset de +0.3 mV
    # ----------------------------------------------------------------------
    print_case_header("2) ECG estable con offset +0.3 mV")
    ecg2 = ecg_base + 0.3
    res2 = compute_baseline_context_v10(ecg2, fs)
    print_result(res2, fs, ecg2)

    # ----------------------------------------------------------------------
    # 3) Drift lento ~0.1 mV/s (0 -> 0.4 mV en 4s)
    # ----------------------------------------------------------------------
    print_case_header("3) Drift lento (~0.1 mV/s)")
    baseline3 = 0.4 * (t / T)  # 0.1 mV/s
    ecg3 = ecg_base + baseline3.astype(np.float32)
    res3 = compute_baseline_context_v10(ecg3, fs)
    print_result(res3, fs, ecg3)

    # ----------------------------------------------------------------------
    # 4) Drift fuerte ~0.3 mV/s (0 -> 1.2 mV en 4s)
    # ----------------------------------------------------------------------
    print_case_header("4) Drift fuerte (~0.3 mV/s)")
    baseline4 = 1.2 * (t / T)  # 0.3 mV/s
    ecg4 = ecg_base + baseline4.astype(np.float32)
    res4 = compute_baseline_context_v10(ecg4, fs)
    print_result(res4, fs, ecg4)

    # ----------------------------------------------------------------------
    # 5) Baseline a saltos (jumpy): salto de +0.8 mV en t>=2s
    # ----------------------------------------------------------------------
    print_case_header("5) Baseline a saltos (jumpy / movimiento)")
    baseline5 = np.zeros_like(t, dtype=np.float32)
    baseline5[t >= 2.0] = 0.8
    ecg5 = ecg_base + baseline5
    res5 = compute_baseline_context_v10(ecg5, fs)
    print_result(res5, fs, ecg5)

    # ----------------------------------------------------------------------
    # 6) Baseline oscilatoria tipo RCP (~15 rpm = 0.25 Hz), amp 0.5 mV
    # ----------------------------------------------------------------------
    print_case_header("6) Baseline oscilatoria tipo RCP (~15 rpm)")
    baseline6 = 0.5 * np.sin(2 * np.pi * 0.25 * t)  # 0.25 Hz
    ecg6 = ecg_base + baseline6.astype(np.float32)
    res6 = compute_baseline_context_v10(ecg6, fs)
    print_result(res6, fs, ecg6)

    # ----------------------------------------------------------------------
    # 7) Señal casi plana (amplitud muy baja)
    # ----------------------------------------------------------------------
    print_case_header("7) Señal casi plana (muy baja amplitud)")
    ecg7 = (0.02 * np.random.randn(t.size)).astype(np.float32)
    res7 = compute_baseline_context_v10(ecg7, fs)
    print_result(res7, fs, ecg7)

    print("=" * 80)
    print("FIN – TEST SINTÉTICO BASELINE / DRIFT / WANDER – Pintos V10")
    print("=" * 80)
    print()


if __name__ == "__main__":
    main()