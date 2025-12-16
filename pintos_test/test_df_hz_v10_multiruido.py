#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
from pintos_v10 import compute_df_hz_v10

# ==========================================================
# CONFIGURACIÓN GENERAL
# ==========================================================

fs = 360.0
win_sec = 4.0
n_samples = int(fs * win_sec)

frequencies = [1.0, 2.0, 3.0, 4.0, 5.0]   # Hz
noise_levels = [0.01, 0.05, 0.10, 0.20]  # amplitud relativa
n_reps = 8                                # repeticiones por condición

output_rows = []

# ==========================================================
# GENERADORES DE RUIDO
# ==========================================================

def gen_clean_tone(f):
    t = np.arange(n_samples) / fs
    return np.sin(2*np.pi*f*t)

def add_white_noise(sig, level):
    return sig + level * np.random.randn(len(sig))

def add_emg_noise(sig, level):
    # ruido tipo EMG (mezcla de 20–50 Hz)
    t = np.arange(n_samples) / fs
    emg = (
        0.5*np.sin(2*np.pi*25*t) +
        0.5*np.sin(2*np.pi*40*t) +
        np.random.randn(len(sig))*0.3
    )
    emg = emg / np.max(np.abs(emg))  # normalizado
    return sig + level * emg

def add_baseline_wander(sig, level):
    # baseline tipo 0.3 Hz
    t = np.arange(n_samples) / fs
    baseline = np.sin(2*np.pi*0.3*t)
    return sig + level * baseline

def add_impulsive_noise(sig, level):
    noisy = sig.copy()
    n_spikes = int(level * 10) + 1
    positions = np.random.choice(len(sig), n_spikes)
    for p in positions:
        noisy[p] += (np.random.randn() * 3)
    return noisy

# ==========================================================
# TEST MULTIRRUIDO COMPLETO
# ==========================================================

def run_df_multinoise_test():

    print("==========================================================")
    print(" TEST DF_HZ v10 – MULTI-RUIDO (TONOS SINTÉTICOS)")
    print("==========================================================")
    print(f"fs = {fs} Hz | ventana = {win_sec}s | muestras = {n_samples}")
    print("Generando CSV...")

    for f in frequencies:
        for noise in noise_levels:
            for rep in range(n_reps):

                clean = gen_clean_tone(f)

                # === APLICAR TODOS LOS RUIDOS ===
                sig_white = add_white_noise(clean, noise)
                sig_emg = add_emg_noise(clean, noise)
                sig_bw = add_baseline_wander(clean, noise)
                sig_imp = add_impulsive_noise(clean, noise)

                signals = {
                    "clean": clean,
                    "white": sig_white,
                    "emg": sig_emg,
                    "baseline": sig_bw,
                    "impulsive": sig_imp
                }

                # === MEDIR DF_HZ EN CADA SEÑAL ===
                for noise_type, s in signals.items():

                    res = compute_df_hz_v10(s, fs)

                    output_rows.append({
                        "freq_target_hz": f,
                        "noise_level": noise,
                        "noise_type": noise_type,
                        "df_hz": res["df_hz"],
                        "df_confidence": res["df_confidence"],
                        "df_rel_power": res["df_rel_power"],
                        "spectral_flatness": res["spectral_flatness"],
                        "peak_width_hz": res["peak_width_hz"],
                        "is_valid_df": res["is_valid_df"],
                        "flags": "|".join(res["flags"]) if res["flags"] else "-",
                    })

    df = pd.DataFrame(output_rows)
    out_name = "df_multinoise_test_v10.csv"
    df.to_csv(out_name, index=False)

    print(f"CSV guardado como {out_name}")
    print("Test completado.")


if __name__ == "__main__":
    run_df_multinoise_test()