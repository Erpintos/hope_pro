#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
TEST PINTOS V10 – EPISODIOS REALES
SQI_v10 + LPM_v10 sobre ventanas deslizantes

Este script está pensado para:
- Asegurar que el recorrido por las ventanas está bien hecho.
- Controlar explícitamente qué SQI se pasa a compute_lpm_v10 y con qué escala.
- Facilitar la alineación con etiquetas (se imprime t_ini y t_centro).
"""

import os
import numpy as np
import wfdb

from pintos_v10 import compute_sqi_v10, compute_lpm_v10


# ----------------------------------------------------------------------
# CONFIGURACIÓN
# ----------------------------------------------------------------------

# Directorio de la base MITDB
DB_DIR_MITDB = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet/mitdb"

# Derivación a usar (0 = primera columna de la señal)
LEAD = 0

# Tamaño de ventana y paso (en segundos)
WIN_SEC = 4.0    # ventana de 4 s
STEP_SEC = 4.0   # paso de 4 s (no solapado). Cambia a <4.0 si quieres solape.

# Cómo usar el SQI dentro de LPM
USE_SQI_FOR_LPM = True          # si False, LPM se llama con sqi=None
SQI_SOURCE = "total"            # "total" | "struct" | "none"
SQI_SCALE = 1.0                 # si dentro del LPM esperas SQI 0–100, pon 100.0

# Ventanas específicas donde quieres ver debug completo de los diccionarios
# (en segundos, tiempo de inicio de la ventana)
DEBUG_WINDOWS_T_INI = [0.0]     # puedes añadir más: [0.0, 8.0, 12.0, ...]

# Lista de episodios a testear
EPISODES = [
    ("MITDB", DB_DIR_MITDB, "100"),
    ("MITDB", DB_DIR_MITDB, "105"),
    ("MITDB", DB_DIR_MITDB, "108"),
]


# ----------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------

def _iter_windows(signal, fs, win_sec=4.0, step_sec=4.0):
    """
    Generador de ventanas [t_ini_s, ventana]
    Recorre desde t=0 hasta el último instante donde entra una ventana completa.
    """
    n = len(signal)
    win_n = int(win_sec * fs)
    step_n = int(step_sec * fs)
    if win_n <= 0 or step_n <= 0:
        return
    for t0 in range(0, n - win_n + 1, step_n):
        t_ini_s = t0 / float(fs)
        w = signal[t0:t0 + win_n]
        yield t_ini_s, w


def _fmt_bool(b):
    return "True" if bool(b) else "False"


def _safe_get(d, k, default=0.0):
    return d.get(k, default)


def _fmt_flags(flags):
    if not flags:
        return "-"
    if isinstance(flags, (list, tuple)):
        return ",".join(str(f) for f in flags)
    return str(flags)


def _should_debug_window(t_ini_s, debug_list):
    return any(abs(t_ini_s - t_dbg) < 1e-6 for t_dbg in debug_list)


# ----------------------------------------------------------------------
# TEST PRINCIPAL
# ----------------------------------------------------------------------

def run_test_real_v10():
    print("=" * 80)
    print("TEST PINTOS V10 – EPISODIOS REALES (SQI_v10 + LPM_v10)")
    print("=" * 80)
    print("Ventana: %.1f s, paso: %.1f s" % (WIN_SEC, STEP_SEC))
    print("USE_SQI_FOR_LPM = %s, SQI_SOURCE = '%s', SQI_SCALE = %.1f"
          % (USE_SQI_FOR_LPM, SQI_SOURCE, SQI_SCALE))
    print()

    for db_name, db_dir, record in EPISODES:
        rec_path = os.path.join(db_dir, record)

        print("\n" + "=" * 80)
        print(f"EPISODIO: {db_name} {record}")
        print(f"  db_dir='{db_dir}', record='{record}', lead={LEAD}")
        print("=" * 80)

        # Cargar señal
        sig, fields = wfdb.rdsamp(rec_path)
        fs = float(fields["fs"])
        ecg = sig[:, LEAD]
        n_samples = ecg.shape[0]
        dur_sec = n_samples / fs

        print(f"  fs = {fs:.1f} Hz, muestras = {n_samples}, duración ≈ {dur_sec:.1f} s\n")

        # Cabecera tabla
        print("  Ventanas analizadas:")
        print("  " + "-" * 144)
        print(
            "  t_ini_s | t_ctr_s | SQI_struct | SQI_total | NoiseIdx | Cat  | DF_hz | glob_valid"
            " ||  LPM  | LPM_RR | LPM_ACF | LPM_HILB | n_beats | rr_cv | conf_LPM | LPM_valid | flags"
        )
        print("  " + "-" * 144)

        # Recorrer ventanas
        for t_ini_s, w in _iter_windows(ecg, fs, WIN_SEC, STEP_SEC):

            t_ctr_s = t_ini_s + WIN_SEC / 2.0  # tiempo central de la ventana

            # --- SQI ---
            sqi_res = compute_sqi_v10(w, fs)

            sqi_struct = float(_safe_get(sqi_res, "sqi_struct", 0.0))
            sqi_total = float(_safe_get(sqi_res, "sqi_total", 0.0))
            noise_idx = float(_safe_get(sqi_res, "noise_index", 0.0))
            cat = str(sqi_res.get("category", "NA"))
            df_hz = float(_safe_get(sqi_res, "dominant_freq_hz", 0.0))
            glob_valid = bool(sqi_res.get("globally_valid", False))

            # Decidir qué SQI le pasamos al LPM
            if not USE_SQI_FOR_LPM or SQI_SOURCE == "none":
                sqi_for_lpm = None
            elif SQI_SOURCE == "struct":
                sqi_for_lpm = sqi_struct * SQI_SCALE
            else:  # "total" u otra cosa por defecto
                sqi_for_lpm = sqi_total * SQI_SCALE

            # --- LPM ---
            lpm_res = compute_lpm_v10(w, fs, sqi=sqi_for_lpm)

            lpm = float(_safe_get(lpm_res, "lpm", 0.0))
            lpm_rr = float(_safe_get(lpm_res, "lpm_rr", 0.0))
            lpm_acf = float(_safe_get(lpm_res, "lpm_acf", 0.0))
            lpm_hilb = float(_safe_get(lpm_res, "lpm_hilbert", 0.0))
            n_beats = int(lpm_res.get("n_beats", 0))
            rr_cv = float(_safe_get(lpm_res, "rr_cv", 0.0))
            conf_lpm = float(_safe_get(lpm_res, "confidence", 0.0))
            lpm_valid = bool(lpm_res.get("is_valid", False))
            flags = _fmt_flags(lpm_res.get("flags", []))

            # Línea de log
            print(
                f"{t_ini_s:8.1f} |"
                f" {t_ctr_s:8.1f} |"
                f"     {sqi_struct:6.3f} |"
                f"    {sqi_total:6.3f} |"
                f"   {noise_idx:6.3f} |"
                f"{cat:5s} |"
                f"{df_hz:6.2f} |"
                f"    {_fmt_bool(glob_valid):>5s} ||"
                f" {lpm:6.1f} |"
                f" {lpm_rr:6.1f} |"
                f"  {lpm_acf:6.1f} |"
                f"   {lpm_hilb:6.1f} |"
                f"   {n_beats:3d} |"
                f" {rr_cv:5.1f} |"
                f"    {conf_lpm:5.2f} |"
                f"  {_fmt_bool(lpm_valid):>8s} |"
                f" {flags}"
            )

            # Debug opcional de algunas ventanas
            if _should_debug_window(t_ini_s, DEBUG_WINDOWS_T_INI):
                print("    [DEBUG] sqi_res =", sqi_res)
                print("    [DEBUG] lpm_res =", lpm_res)
                print()

        print()  # línea en blanco entre episodios


if __name__ == "__main__":
    run_test_real_v10()