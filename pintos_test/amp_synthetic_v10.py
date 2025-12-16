#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TEST SINTÉTICO – AMPLITUD – Pintos V10

Comprueba compute_amp_block_v10 sobre señales controladas:
- Señal plana
- Ruido pequeño
- Señal tipo ECG baja amplitud
- Señal tipo ECG alta amplitud
- Señal con picos (artefactos)
"""

import numpy as np
from pintos_v10 import compute_amp_block_v10


# =============================================================================
# UTILIDAD PARA IMPRIMIR RESULTADOS
# =============================================================================

def print_amp_result(name: str, r: dict):
    print("\n" + "-" * 80)
    print(f"Caso: {name}")
    print("-" * 80)

    print(f"n_samples            : {r.get('n_samples')}")
    print(f"duración ventana (s) : {r.get('window_duration_sec'):.3f}")

    print("\nAmplitud (mV aprox):")
    print(f"  amp_ptp_mv   (P95-P5)  : {r.get('amp_ptp_mv'):.6f}")
    print(f"  amp_iqr_mv   (P75-P25) : {r.get('amp_iqr_mv'):.6f}")
    print(f"  amp_rms_mv            : {r.get('amp_rms_mv'):.6f}")
    print(f"  amp_median_mv         : {r.get('amp_median_mv'):.6f}")

    perc = r.get("percentiles_raw", {})
    print("\nPercentiles crudos (mV):")
    print(f"  P5   : {perc.get('P5', 0.0):.6f}")
    print(f"  P25  : {perc.get('P25', 0.0):.6f}")
    print(f"  P50  : {perc.get('P50', 0.0):.6f}")
    print(f"  P75  : {perc.get('P75', 0.0):.6f}")
    print(f"  P95  : {perc.get('P95', 0.0):.6f}")

    print(f"\nEs válida la ventana?   : {r.get('is_valid')}")
    flags = r.get("flags", [])
    if flags:
        print("Flags                  : " + ", ".join(flags))
    else:
        print("Flags                  : -")


# =============================================================================
# DEFINICIÓN DE CASOS SINTÉTICOS
# =============================================================================

def main():
    fs = 250.0        # Hz
    dur = 4.0         # segundos por ventana
    n = int(fs * dur)
    t = np.arange(n) / fs

    rng = np.random.default_rng(seed=27)

    # 1) Señal totalmente plana (casi 0 mV)
    sig_flat = np.zeros(n, dtype=float)

    # 2) Ruido blanco pequeño (±0.1 mV aprox)
    sig_noise_small = 0.1 * rng.normal(size=n)

    # 3) ECG "fisiológico" de baja amplitud (~1 mV pico a pico)
    #    seno de 1.2 Hz + ruido pequeño
    sig_ecg_low = 0.5 * np.sin(2.0 * np.pi * 1.2 * t) + 0.05 * rng.normal(size=n)

    # 4) ECG de alta amplitud (~2–3 mV pico a pico)
    sig_ecg_high = 1.5 * np.sin(2.0 * np.pi * 1.2 * t) + 0.15 * rng.normal(size=n)

    # 5) Señal con picos tipo artefacto (espigas)
    sig_spikes = 0.1 * rng.normal(size=n)
    # metemos algunos picos grandes
    spike_positions = [int(0.5 * fs), int(1.3 * fs), int(2.1 * fs), int(3.2 * fs)]
    for idx in spike_positions:
        if 0 <= idx < n:
            sig_spikes[idx] += 3.0  # +3 mV
            if idx + 1 < n:
                sig_spikes[idx + 1] -= 1.5  # pequeño rebote

    cases = [
        ("1) Señal plana (0 mV)", sig_flat),
        ("2) Ruido pequeño (±0.1 mV)", sig_noise_small),
        ("3) ECG bajo (~1 mV pp)", sig_ecg_low),
        ("4) ECG alto (~3 mV pp)", sig_ecg_high),
        ("5) Artefactos con picos", sig_spikes),
    ]

    print("\n" + "=" * 80)
    print("TEST SINTÉTICO – AMPLITUD – Pintos V10")
    print("=" * 80)

    for name, sig in cases:
        r = compute_amp_block_v10(sig, fs=fs)
        print_amp_result(name, r)

    print("\n" + "=" * 80)
    print("FIN – TEST SINTÉTICO AMPLITUD")
    print("=" * 80)


if __name__ == "__main__":
    main()