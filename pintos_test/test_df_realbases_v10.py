#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import wfdb
import numpy as np
from pintos_v10 import compute_df_hz_v10

# =========================
# CONFIGURACIÓN
# =========================

DB_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet/mitdb"
RECORDS = ["100", "105", "108"]   # puedes añadir más
LEAD = 0
WIN_SEC = 4.0
STEP_SEC = 4.0
MAX_SECONDS = 500    # duración máxima usada por registro


# =========================
# HELPERS
# =========================

def iter_windows(signal, fs):
    win_n = int(WIN_SEC * fs)
    step_n = int(STEP_SEC * fs)
    max_n = min(len(signal), int(MAX_SECONDS * fs))

    for t0 in range(0, max_n - win_n + 1, step_n):
        t_ini = t0 / fs
        yield t_ini, signal[t0:t0 + win_n]


# =========================
# TEST PRINCIPAL: DF_HZ SOLO
# =========================

def build_df_test():

    print("=" * 80)
    print("TEST PINTOS V10 – DF_HZ SOLO (BASES REALES)")
    print("=" * 80)

    for rec in RECORDS:

        print(f"\nProcesando record {rec}...")

        record_path = os.path.join(DB_DIR, rec)
        signals, info = wfdb.rdsamp(record_path)

        fs = float(info["fs"])
        ecg = signals[:, LEAD]

        print(f"fs = {fs} Hz | muestras = {len(ecg)} | usando {MAX_SECONDS}s\n")

        print("t_ini | df_hz | conf | rel_pow | flat | width | valid | flags")
        print("-" * 110)

        for t_ini, w in iter_windows(ecg, fs):

            df = compute_df_hz_v10(w, fs)

            print(
                f"{t_ini:6.1f} | "
                f"{df['df_hz']:6.2f} | "
                f"{df['df_confidence']:5.2f} | "
                f"{df['df_rel_power']:7.2f} | "
                f"{df['spectral_flatness']:5.3f} | "
                f"{df['peak_width_hz']:5.2f} | "
                f"{str(df['is_valid_df']):>5s} | "
                f"{','.join(df['flags']) if df['flags'] else '-'}"
            )


if __name__ == "__main__":
    build_df_test()