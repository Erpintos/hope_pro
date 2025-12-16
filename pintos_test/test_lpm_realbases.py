#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import wfdb
import numpy as np
from pintos_v10 import compute_lpm_v10, smooth_lpm_temporal

# =========================
# CONFIGURACIÓN
# =========================

DB_DIR = "/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet/mitdb"
RECORDS = ["203", "205", "207", "208",]
LEAD = 0
WIN_SEC = 4.0
STEP_SEC = 4.0
MAX_SECONDS = 500    # solo 500 s por registro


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
# TEST PRINCIPAL SOLO LPM
# =========================

def build_lpm_test():

    print("=" * 80)
    print("TEST PINTOS V10 – LPM SOLO (BASES REALES)")
    print("=" * 80)

    for rec in RECORDS:

        print(f"\nProcesando record {rec}...")

        record_path = os.path.join(DB_DIR, rec)
        signals, info = wfdb.rdsamp(record_path)

        fs = float(info["fs"])
        ecg = signals[:, LEAD]

        print(f"fs = {fs} Hz | muestras = {len(ecg)} | usando {MAX_SECONDS}s")

        # Acumuladores para suavizado
        t_list = []
        lpm_raw_list = []
        conf_list = []
        full_results = []

        for t_ini, w in iter_windows(ecg, fs):
            res = compute_lpm_v10(w, fs)

            t_list.append(t_ini)
            lpm_raw_list.append(res["lpm"])
            conf_list.append(res["confidence"])
            full_results.append(res)

        # =========================
        # SUAVIZADO TEMPORAL
        # =========================
        lpm_smooth = smooth_lpm_temporal(
            lpm_raw_list,
            conf_list,
            min_conf=0.7,
            alpha=0.3
        )

        # =========================
        # IMPRESIÓN FINAL
        # =========================

        print("t_ini | LPM_RAW | LPM_SMO | LPM_RR | LPM_ACF | LPM_HILB | n_beats | rr_cv | conf | valid | flags")
        print("-" * 120)

        for t_ini, lpm_sm, res in zip(t_list, lpm_smooth, full_results):

            print(
                f"{t_ini:6.1f} | "
                f"{res['lpm']:7.1f} | "
                f"{lpm_sm:7.1f} | "
                f"{res['lpm_rr']:7.1f} | "
                f"{res['lpm_acf']:8.1f} | "
                f"{res['lpm_hilbert']:9.1f} | "
                f"{res['n_beats']:7d} | "
                f"{res['rr_cv']:5.1f} | "
                f"{res['confidence']:5.2f} | "
                f"{str(res['is_valid']):>5s} | "
                f"{','.join(res['flags']) if res['flags'] else '-'}"
            )


if __name__ == "__main__":
    build_lpm_test()