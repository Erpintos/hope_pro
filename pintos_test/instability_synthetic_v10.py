#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST SINTÉTICO – INSTABILITY (VAN) – Pintos V10
"""

import numpy as np
from pintos_v10 import compute_instability_van_v10

# ============================================================================
# CONFIG
# ============================================================================

FS = 250.0              # Hz
WINDOW_SEC = 8.0        # ventana total de 8 s
SEGMENT_SEC = 1.0       # segmentos de 1 s (como en la función VAN)


# ============================================================================
# HELPERS
# ============================================================================

def print_case(name: str, x: np.ndarray):
    r = compute_instability_van_v10(
        ecg_window=x,
        fs=FS,
        segment_duration_sec=SEGMENT_SEC,
    )

    print("-" * 80)
    print(f"Caso: {name}")
    print("-" * 80)
    print(f"n_samples            : {x.size}")
    print(f"duración ventana (s) : {x.size / FS:.3f}")
    print("")
    print(f"van_index            : {r['van_index']:.4f}")
    print(f"mean_seg_amp_mv      : {r['mean_segment_amp_mv']:.4f}")
    print(f"std_seg_amp_mv       : {r['std_segment_amp_mv']:.4f}")
    print(f"segment_count        : {r['segment_count']}")
    print(f"segment_duration_sec : {r['segment_duration_sec']:.2f}")
    print("")
    print(f"Es válida la ventana?: {r['is_valid']}")
    flags = r.get("flags", [])
    if flags:
        print("Flags                : " + ", ".join(flags))
    else:
        print("Flags                : -")
    print("")


# ============================================================================
# MAIN – CASOS SINTÉTICOS
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("TEST SINTÉTICO – INSTABILITY (VAN) – Pintos V10")
    print("=" * 80)

    n = int(FS * WINDOW_SEC)
    t = np.arange(n) / FS

    # ----------------------------------------------------------------------
    # 1) Señal plana (0 mV) → VAN debe ser 0, baja amplitud, no válida
    # ----------------------------------------------------------------------
    x1 = np.zeros_like(t)
    print_case("1) Señal plana (0 mV)", x1)

    # ----------------------------------------------------------------------
    # 2) ECG estable (~1 mV pp) → VAN baja, estable
    # ----------------------------------------------------------------------
    x2 = 0.5 * np.sin(2.0 * np.pi * 1.0 * t)   # 1 Hz, 1 mV pico-pico
    print_case("2) ECG estable (~1 mVpp)", x2)

    # ----------------------------------------------------------------------
    # 3) Cambio brusco de amplitud  (1 → 4 mV pp)
    #    Primera mitad baja, segunda mitad alta → VAN alto
    # ----------------------------------------------------------------------
    x3 = np.zeros_like(t)
    mid = n // 2
    x3[:mid] = 0.5 * np.sin(2.0 * np.pi * 1.0 * t[:mid])
    x3[mid:] = 2.0 * np.sin(2.0 * np.pi * 1.0 * t[mid:])
    print_case("3) Cambio brusco de amplitud (1→4 mVpp)", x3)

    # ----------------------------------------------------------------------
    # 4) Aumento gradual de amplitud
    #    Envolvente de 0.5 a 2.0 mV → VAN intermedio
    # ----------------------------------------------------------------------
    env = np.linspace(0.5, 2.0, n)
    x4 = env * np.sin(2.0 * np.pi * 1.0 * t)
    print_case("4) Aumento gradual de amplitud", x4)

    # ----------------------------------------------------------------------
    # 5) Ruido con varianza cambiante
    #    Primera mitad sigma baja, segunda mitad sigma alta → VAN alto
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(12345)
    x5 = rng.normal(0.0, 0.2, size=n)
    x5[4 * int(FS):] *= 3.0  # segunda mitad con 3x varianza
    print_case("5) Ruido con varianza cambiante", x5)

    print("=" * 80)
    print("FIN – TEST SINTÉTICO INSTABILITY (VAN)")
    print("=" * 80)