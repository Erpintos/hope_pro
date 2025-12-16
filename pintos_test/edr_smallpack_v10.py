#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
EDR / RPM – SMALLPACK V10
Evalúa compute_edr_v10 sobre el smallpack de mitdb:
100, 105, 108, 207, 209, 213, 231, 232
"""

import os
from typing import Tuple, List, Dict, Any

import numpy as np
import wfdb

from pintos_v10 import compute_edr_v10


# -----------------------------------------------------------------------------
# CONFIGURACIÓN
# -----------------------------------------------------------------------------

MITDB_CANDIDATE_DIRS = [
    # ruta típica en tu proyecto
    os.path.join("..", "data", "physionet", "mitdb"),
    # alternativas por si cambias estructura
    "mitdb",
    os.path.join("..", "mitdb"),
    os.path.join("..", "..", "data", "physionet", "mitdb"),
]

SMALLPACK_RECORDS = [
    ("100", "NSR limpio / baseline"),
    ("105", "NSR + ruido"),
    ("108", "Ritmo rápido complicado"),
    ("207", "Arritmia ventricular"),
    ("209", "Arritmia supraventricular"),
    ("213", "Mixto / irregular"),
    ("231", "Ritmo raro 1"),
    ("232", "Ritmo raro 2"),
]

# Ventana y rejilla de tiempos (igual filosofía que otros smallpack)
WINDOW_SEC = 40.0       # longitud de ventana para EDR
STEP_SEC = 2.0          # salto entre centros
START_TIME_SEC = 4.0    # primer centro
MAX_TIME_SEC = 500.0    # recorte superior (para tener ~249 puntos)


# -----------------------------------------------------------------------------
# UTILIDADES
# -----------------------------------------------------------------------------

def find_mitdb_base_dir() -> str:
    """Devuelve el primer directorio de MITDB que exista."""
    for d in MITDB_CANDIDATE_DIRS:
        hea_path = os.path.join(d, "100.hea")
        if os.path.exists(hea_path):
            return d
    raise FileNotFoundError(
        f"No se encontró mitdb en ninguna de estas rutas: {MITDB_CANDIDATE_DIRS}"
    )


def load_mitdb_signal(rec_name: str) -> Tuple[np.ndarray, float]:
    """
    Carga un registro de MITDB (canal 0) y devuelve (ecg_mV, fs).
    """
    base_dir = find_mitdb_base_dir()
    rec_path = os.path.join(base_dir, rec_name)

    rec = wfdb.rdrecord(rec_path)
    fs = float(rec.fs)

    # canal 0
    sig = rec.p_signal[:, 0].astype(np.float32)

    return sig, fs


def extract_window_centered(
    signal: np.ndarray,
    fs: float,
    center_time: float,
    window_sec: float,
) -> np.ndarray:
    """
    Extrae una ventana centrada en center_time, recortando en bordes si es necesario.
    """
    n = signal.size
    if n == 0:
        return np.array([], dtype=np.float32)

    duration = n / fs
    half = window_sec / 2.0

    start_time = max(0.0, center_time - half)
    end_time = min(duration, center_time + half)

    start_idx = int(round(start_time * fs))
    end_idx = int(round(end_time * fs))

    start_idx = max(0, min(start_idx, n))
    end_idx = max(start_idx, min(end_idx, n))

    return signal[start_idx:end_idx]


def print_header():
    print("\n" + "=" * 80)
    print("EDR / RPM – SMALLPACK V10")
    print("=" * 80 + "\n")


def print_record_header(rec_name: str, desc: str):
    print("-" * 80)
    print(f"Procesando mitdb {rec_name} – {desc}")
    print("-" * 80 + "\n")


def summarize_edr_results(
    rec_name: str,
    desc: str,
    centers: np.ndarray,
    results: List[Dict[str, Any]],
):
    # Arrays
    rpm = np.array([r["rpm"] for r in results], dtype=float)
    conf = np.array([r["edr_confidence"] for r in results], dtype=float)
    valid = np.array([bool(r["is_valid"]) for r in results], dtype=bool)
    n_beats = np.array([r["n_beats_used"] for r in results], dtype=int)

    total_points = centers.size
    valid_points = int(valid.sum())
    valid_pct = 100.0 * valid_points / max(1, total_points)

    print("=" * 80)
    print(f"STATS EDR / RPM – mitdb {rec_name} – {desc}")
    print("=" * 80)
    print(f"Puntos de tiempo totales : {total_points}")
    print(f"Puntos válidos           : {valid_points} ({valid_pct:.1f}%)\n")

    if valid_points == 0:
        print("No hay puntos válidos de EDR/RPM en este registro.\n")
        return

    rpm_valid = rpm[valid]
    conf_valid = conf[valid]

    # Estadísticas RPM
    print("RPM (solo puntos válidos):")
    print(f"  min - max  : {rpm_valid.min():4.1f} – {rpm_valid.max():4.1f}")
    print(f"  media      : {rpm_valid.mean():4.1f}")
    print(f"  mediana    : {np.median(rpm_valid):4.1f}")
    p5, p95 = np.percentile(rpm_valid, [5, 95])
    print(f"  p05 - p95  : {p5:4.1f} – {p95:4.1f}\n")

    # Estadísticas confidence
    print("EDR confidence (solo puntos válidos):")
    print(f"  min - max  : {conf_valid.min():.3f} – {conf_valid.max():.3f}")
    print(f"  media      : {conf_valid.mean():.3f}")
    print(f"  mediana    : {np.median(conf_valid):.3f}")
    c5, c95 = np.percentile(conf_valid, [5, 95])
    print(f"  p05 - p95  : {c5:.3f} – {c95:.3f}\n")

    # Distribución por rangos de RPM
    bins_rpm = [0.0, 6.0, 10.0, 20.0, 30.0, 45.0, 100.0]
    labels_rpm = [
        "<6 rpm",
        "6–10 rpm",
        "10–20 rpm",
        "20–30 rpm",
        "30–45 rpm",
        ">45 rpm",
    ]
    print("Distribución RPM (puntos válidos):")
    for i in range(len(bins_rpm) - 1):
        mask = (rpm_valid >= bins_rpm[i]) & (rpm_valid < bins_rpm[i + 1])
        count = int(mask.sum())
        print(f"  {labels_rpm[i]:9s}: {count:4d}")
    print()

    # Distribución por rangos de confianza
    bins_conf = [0.0, 0.3, 0.6, 0.8, 1.0 + 1e-6]
    labels_conf = [
        "0.0–0.3",
        "0.3–0.6",
        "0.6–0.8",
        "0.8–1.0",
    ]
    print("Distribución EDR confidence (puntos válidos):")
    for i in range(len(bins_conf) - 1):
        mask = (conf_valid >= bins_conf[i]) & (conf_valid < bins_conf[i + 1])
        count = int(mask.sum())
        print(f"  {labels_conf[i]:8s}: {count:4d}")
    print()

    # Flags más frecuentes
    # Flatten de flags
    all_flags: List[str] = []
    for r in results:
        fl = r.get("flags", [])
        if fl:
            all_flags.extend(fl)

    if all_flags:
        unique, counts = np.unique(np.array(all_flags, dtype=object), return_counts=True)
        pairs = sorted(zip(unique, counts), key=lambda x: x[1], reverse=True)

        print("Flags más frecuentes:")
        for flag, cnt in pairs[:10]:
            print(f"  {flag:25s}: {cnt:4d}")
        print()

    # Muestra de primeras 20 ventanas
    print("Muestra de puntos (primeros 20):")
    print("  t(s)  | rpm   | conf   | n_beats | valid | flags")
    print("  " + "-" * 59)
    for i in range(min(20, total_points)):
        r = results[i]
        t = centers[i]
        rpm_i = r["rpm"]
        conf_i = r["edr_confidence"]
        nb = r["n_beats_used"]
        v = r["is_valid"]
        fl = r.get("flags", [])
        fl_str = ",".join(fl) if fl else "-"
        print(f"{t:6.1f} | {rpm_i:5.1f} | {conf_i:6.3f} | {nb:7d} | {str(v):5s} | {fl_str}")
    print()


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    print_header()

    for rec_name, desc in SMALLPACK_RECORDS:
        print_record_header(rec_name, desc)

        try:
            ecg, fs = load_mitdb_signal(rec_name)
        except Exception as e:
            print(f"ERROR cargando mitdb {rec_name}: {e}\n")
            continue

        n_samples = ecg.size
        if n_samples == 0:
            print(f"Registro {rec_name} vacío.\n")
            continue

        duration = n_samples / fs

        # Rejilla de centros (igual filosofía que el resto de smallpacks)
        t_end = min(duration - 1.0, MAX_TIME_SEC)
        if t_end <= START_TIME_SEC:
            print(f"Duración insuficiente para {rec_name} (duration={duration:.1f}s)\n")
            continue

        centers = np.arange(START_TIME_SEC, t_end + 1e-6, STEP_SEC, dtype=float)

        results: List[Dict[str, Any]] = []

        for t_c in centers:
            window = extract_window_centered(ecg, fs, t_c, WINDOW_SEC)
            res = compute_edr_v10(window, fs)
            # añadimos por si está bien verlo luego
            res["t_center_sec"] = float(t_c)
            res["n_samples_window"] = int(window.size)
            results.append(res)

        summarize_edr_results(rec_name, desc, centers, results)

    print("=" * 80)
    print("FIN – EDR / RPM – SMALLPACK V10")
    print("=" * 80)


if __name__ == "__main__":
    main()