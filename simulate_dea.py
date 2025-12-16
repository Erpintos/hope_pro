#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import numpy as np
import joblib
import wfdb

from dea_core.engine_v5 import PintosDEAEngineV5, EngineV5Config


def load_ecg_record(base_path: str):
    """
    Carga un registro WFDB tipo:
      base_path.dat / base_path.hea

    Ejemplos válidos:
      --ecg /ruta/nsrdb/16265
      --ecg /ruta/fantasia/f1o01

    Devuelve:
      ecg : np.ndarray (primera derivación, float)
      fs  : float      (frecuencia de muestreo)
    """
    rec = wfdb.rdrecord(base_path)
    sig = rec.p_signal[:, 0]   # primera derivación
    fs = float(rec.fs)
    return sig.astype(float), fs


def main():
    parser = argparse.ArgumentParser(
        description="Simulación PINTOS DEA Engine V5 sobre registro WFDB (NSRDB / Fantasia / etc.)"
    )
    parser.add_argument(
        "--ecg",
        required=True,
        help="Ruta base del registro WFDB (sin extensión), ej: /ruta/nsrdb/16265",
    )
    parser.add_argument(
        "--shock_model",
        required=True,
        help="Ruta al modelo SHOCK V5 (.joblib)",
    )
    parser.add_argument(
        "--win_sec",
        type=float,
        default=2.0,
        help="Duración de la ventana (por defecto 2.0 s)",
    )
    parser.add_argument(
        "--step_sec",
        type=float,
        default=0.5,
        help="Paso entre ventanas (por defecto 0.5 s)",
    )

    args = parser.parse_args()

    # 1) Cargar ECG (NSRDB / Fantasia / QTDB / etc.)
    ecg, fs = load_ecg_record(args.ecg)
    print(f"📥 ECG cargado desde '{args.ecg}'  (N={len(ecg)}, fs={fs:.1f} Hz)")

    # 2) Cargar modelo SHOCK V5
    clf = joblib.load(args.shock_model)
    print(f"🧠 Modelo SHOCK V5 cargado: {args.shock_model}")

    # 3) Configuración Engine V5
    cfg = EngineV5Config(
        fs_ecg=fs,
        win_sec=args.win_sec,
        step_sec=args.step_sec,
    )
    engine = PintosDEAEngineV5(clf, config=cfg)

    win_samples = int(args.win_sec * fs)
    step_samples = int(args.step_sec * fs)

    t = 0.0
    idx = 0

    print("\n=== SIMULACIÓN PINTOS DEA ENGINE V5 ===\n")
    print("t (s)   dec            fsm           p      ratio   debt    cpr")
    print("-----------------------------------------------------------------")

    # 4) Recorrido ventana a ventana
    while idx + win_samples <= len(ecg):
        segment = ecg[idx : idx + win_samples]

        # No pasamos impedancia → cpr=0
        state = engine.update(
            ecg_segment=segment,
            imp_segment=None,
            dt=args.step_sec,
        )

        # Lectura robusta de valores
        p = float(state.get("p_shock", state.get("p", np.nan)))
        debt = float(state.get("debt_avg", state.get("debt", 0.0)))
        ratio = float(state.get("shock_ratio", 0.0))
        dec = str(state.get("decision", ""))
        fsm = str(state.get("fsm_state", state.get("state", "")))
        cpr_active = 1 if state.get("cpr_active", False) else 0

        print(
            f"t={t:6.2f}s  dec={dec:12}  fsm={fsm:12}  "
            f"p={p:5.3f}  ratio={ratio:5.3f}  debt={debt:5.3f}  cpr={cpr_active}"
        )

        t += args.step_sec
        idx += step_samples


if __name__ == "__main__":
    main()