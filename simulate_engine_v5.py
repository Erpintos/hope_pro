#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
Simulador del Pintos DEA Engine V5 (con Weighted Voting + Protocolo AED).

Ejemplo de uso:

  python simulate_engine_v5.py \
      --db vfdb \
      --record 420 \
      --db_path vfdb \
      --model train/models/pintos_shock_v5_multibase.joblib \
      --win_sec 4.0 \
      --step_sec 0.5 \
      --out logs/vfdb_420.log
"""

import os
import sys
import argparse

import numpy as np
import wfdb
from joblib import load

from dea_core.engine_v5 import PintosDEAEngineV5
from dea_core.aed_protocol_manager import AEDProtocolManager, AEDConfig


# -----------------------------
# Utilidades
# -----------------------------
def load_ecg_record(db_path: str, record: str):
    """
    Carga un registro WFDB y devuelve:
      - señal 1D (primer canal)
      - frecuencia de muestreo fs
      - número de muestras N
    """
    rec_path = os.path.join(db_path, record)
    record_obj = wfdb.rdrecord(rec_path)
    fs = float(record_obj.fs)
    sig = record_obj.p_signal[:, 0].astype(np.float32)
    return sig, fs, len(sig)


def build_windows(signal: np.ndarray, fs: float, win_sec: float, step_sec: float):
    """
    Genera ventanas deslizantes sobre la señal:
      yield (t_centro_segundos, ventana_1D)
    """
    win_samples = int(round(win_sec * fs))
    step_samples = int(round(step_sec * fs))

    N = len(signal)
    start = 0
    while start + win_samples <= N:
        end = start + win_samples
        window = signal[start:end]
        # tiempo en segundos del centro de la ventana
        center_sample = start + win_samples / 2.0
        t_sec = center_sample / fs
        yield t_sec, window
        start += step_samples


def load_shock_model(model_path: str):
    """Carga el modelo de shock (RandomForest/CNN/lo que tengas entrenado)."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encuentra el modelo: {model_path}")
    return load(model_path)


# ⚠️ AQUÍ IRÁ TU EXTRACTOR REAL CUANDO LO TENGAS LISTO
# from train.features_shock_v5 import build_features_from_window

def extract_features_from_window(window: np.ndarray) -> np.ndarray:
    """
    EXTRACTOR PROVISIONAL de 6 features.
    Sustituir por el extractor real (mismas 6 features del entrenamiento).
    """
    x = window.astype(float)

    f1 = np.mean(x)
    f2 = np.std(x)
    f3 = np.max(x) - np.min(x)
    f4 = np.sum(np.abs(np.diff(x)))
    f5 = np.percentile(x, 90)
    f6 = np.percentile(x, 10)

    return np.array([f1, f2, f3, f4, f5, f6], dtype=float)


def predict_p_for_window(model, window: np.ndarray) -> float:
    """
    Transforma la ventana de señal en el vector de features
    esperado por el RandomForest (n_features = 6) y devuelve p.
    """
    # Cuando tengas el extractor real:
    # features = build_features_from_window(window)  # shape (6,)
    features = extract_features_from_window(window)

    X = features.reshape(1, -1)  # (1, 6)
    p = float(model.predict_proba(X)[0, 1])
    return p


def simulate_record(
    db: str,
    record: str,
    db_path: str | None,
    model_path: str,
    win_sec: float,
    step_sec: float,
    out_path: str | None = None,
):
    """
    Corre la simulación Engine V5 sobre un registro
    y escribe el log (stdout o fichero).
    """
    # 1) db_path por defecto = nombre de la base
    if db_path is None:
        db_path = db

    if not os.path.isdir(db_path):
        raise FileNotFoundError(f"No existe db_path: {db_path}")

    # 2) Cargar ECG
    signal, fs, N = load_ecg_record(db_path, record)

    # 3) Cargar modelo de shock
    model = load_shock_model(model_path)

    # 4) Instanciar Engine V5 (weighted + ventana deslizante) y el Jefe AED
    engine = PintosDEAEngineV5()
    aed_cfg = AEDConfig(cpr_time_sec=120, auto_reconfirm=False)
    manager = AEDProtocolManager(engine, config=aed_cfg)

    # 5) Preparar salida (stdout o fichero)
    if out_path is None:
        out_f = sys.stdout
        close_out = False
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out_f = open(out_path, "w", encoding="utf-8")
        close_out = True

    def write(line: str = ""):
        out_f.write(line + "\n")

    # 6) Cabecera
    write(f"------ {db.upper()} {record} ------")
    write(f"📥 ECG cargado desde '{db}/{record}'  (N={N}, fs={fs:.1f} Hz)")
    write(f"🧠 Modelo SHOCK V5 cargado: {model_path}")
    write("")
    write("=== SIMULACIÓN PINTOS DEA ENGINE V5 + AED PROTOCOL ===")
    write("")
    write(
        "t (s)   dec            fsm_engine   aed_state    "
        "p      ratio   debt    cpr"
    )
    write("--------------------------------------------------------------------------")

    # 7) Loop ventana a ventana
    for t_sec, window in build_windows(signal, fs, win_sec, step_sec):
        # 7.1) Probabilidad del modelo de shock
        p = predict_p_for_window(model, window)

        # 7.2) El Jefe decide qué hacer con esa ventana
        audio_msg = manager.process_window(t_sec, p_shock=p, impedancia=0.0)

        # 7.3) Último resultado del engine (puede ser None al principio)
        eng_out = manager.last_engine_result or {
            "t": t_sec,
            "dec": "NO_SHOCK",
            "fsm": "MONITORING",
            "p": p,
            "ratio": 0.0,
            "debt": 0.0,
            "cpr": 0,
        }

        # 7.4) Escribir línea de log
        write(
            "t={:6.2f}s  dec={:<13s}fsm={:<11s}  aed={:<10s}  "
            "p={:0.3f}  ratio={:0.3f}  debt={:0.3f}  cpr={:d}  # {}".format(
                eng_out["t"],
                eng_out["dec"],
                eng_out["fsm"],
                manager.state,
                eng_out["p"],
                eng_out["ratio"],
                eng_out["debt"],
                eng_out["cpr"],
                audio_msg,
            )
        )

    if close_out:
        out_f.close()


# -----------------------------
# CLI
# -----------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Simulación del Pintos DEA Engine V5 sobre un registro."
    )

    parser.add_argument(
        "--db",
        required=True,
        help="Nombre de la base (p.ej. mitbih, vfdb, nsrdb, edb...)",
    )
    parser.add_argument(
        "--record",
        required=True,
        help="ID del registro (p.ej. 106, 420, 425, 200...).",
    )
    parser.add_argument(
        "--db_path",
        default=None,
        help="Carpeta donde está la base. Por defecto usa ./<db>",
    )
    parser.add_argument(
        "--model",
        dest="model_path",
        default="train/models/pintos_shock_v5_multibase.joblib",
        help="Ruta al modelo de shock V5.",
    )
    parser.add_argument(
        "--win_sec",
        type=float,
        default=4.0,
        help="Duración de la ventana en segundos (por defecto 4.0).",
    )
    parser.add_argument(
        "--step_sec",
        type=float,
        default=0.5,
        help="Paso entre ventanas en segundos (por defecto 0.5).",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        default=None,
        help="Ruta del log de salida. Si no se da, se imprime por stdout.",
    )

    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    simulate_record(
        db=args.db,
        record=args.record,
        db_path=args.db_path,
        model_path=args.model_path,
        win_sec=args.win_sec,
        step_sec=args.step_sec,
        out_path=args.out_path,
    )


if __name__ == "__main__":
    main()