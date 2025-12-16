import os
import numpy as np
import pandas as pd
import wfdb

# Detectores PRO (los 7 jugadores)
from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)

BASE_DIR = "incartdb"
CSV_PATH = "pintos_incartdb_from_7pro.csv"

# Ventana para considerar que un candidato coincide con un latido real (en segundos)
MATCH_WINDOW_SEC = 0.08  # ±80 ms


def list_incart_records():
    """Lista los IDs de los registros en incartdb/ deducidos de los .dat."""
    if not os.path.isdir(BASE_DIR):
        raise FileNotFoundError(
            f"No existe la carpeta {BASE_DIR}. ¿Has descargado bien INCART?"
        )

    files = [f for f in os.listdir(BASE_DIR) if f.endswith(".dat")]
    records = sorted(set(os.path.splitext(f)[0] for f in files))
    return records


def load_incart_record(rec_name):
    """Carga un registro de INCART: señal (lead 0), fs y latidos verdaderos."""
    rec_path = os.path.join(BASE_DIR, rec_name)

    record = wfdb.rdrecord(rec_path)
    ann = wfdb.rdann(rec_path, "atr")

    fs = float(record.fs)
    # Usamos la derivación 0 (puedes cambiar a otro índice si quieres)
    signal = record.p_signal[:, 0].astype(float)
    beats_true = ann.sample.astype(int)

    return signal, fs, beats_true


def run_detectors(signal, fs):
    """Ejecuta los 7 detectores PRO y devuelve un dict nombre -> array de picos."""
    dets = {}
    dets["neurokit"] = np.asarray(
        detect_r_peaks_neurokit_pro(signal, fs), dtype=int
    )
    dets["hamilton"] = np.asarray(
        detect_r_peaks_hamilton_pro(signal, fs), dtype=int
    )
    dets["pantompkins"] = np.asarray(
        detect_r_peaks_pantompkins_pro(signal, fs), dtype=int
    )
    dets["christov"] = np.asarray(
        detect_r_peaks_christov_pro(signal, fs), dtype=int
    )
    dets["elgendi"] = np.asarray(
        detect_r_peaks_elgendi_pro(signal, fs), dtype=int
    )
    dets["engzee"] = np.asarray(
        detect_r_peaks_engzee_pro(signal, fs), dtype=int
    )
    dets["gqrs"] = np.asarray(
        detect_r_peaks_gqrs_pro(signal, fs), dtype=int
    )

    return dets


def build_candidates_and_features(rec_name, signal, fs, beats_true, dets):
    """Fusiona candidatos de los 7 detectores y genera features + label."""
    rows = []

    arrays = [v for v in dets.values() if v.size > 0]
    if len(arrays) == 0:
        return rows

    all_candidates = np.unique(np.concatenate(arrays))
    all_candidates = all_candidates.astype(int)

    match_window = int(MATCH_WINDOW_SEC * fs)

    beats_true = np.asarray(beats_true, dtype=int)

    for idx in all_candidates:
        row = {
            "record": rec_name,
            "sample": int(idx),
            "fs": fs,
        }

        # Distancias a cada detector + flag de acierto exacto
        for name, peaks in dets.items():
            peaks = np.asarray(peaks, dtype=int)
            if peaks.size == 0:
                dist = 9999
            else:
                dist = int(np.min(np.abs(peaks - idx)))
            row[f"dist_{name}"] = dist
            row[f"hit_{name}"] = 1 if dist == 0 else 0

        # Etiqueta: 1 si hay un latido verdadero cerca, 0 si no
        if beats_true.size == 0:
            label = 0
        else:
            dist_true = int(np.min(np.abs(beats_true - idx)))
            label = 1 if dist_true <= match_window else 0

        row["label"] = label
        rows.append(row)

    return rows


def build_dataset_incart():
    records = list_incart_records()
    print("=== Construyendo dataset Pintos desde 7 PRO en INCARTDB ===")
    print(f"Registros encontrados: {len(records)}")

    all_rows = []

    for rec_name in records:
        print(f"\n>>> Procesando INCART {rec_name} ...")

        try:
            signal, fs, beats_true = load_incart_record(rec_name)
        except Exception as e:
            print(f"  ⚠️ No se pudo cargar {rec_name}: {e}")
            continue

        try:
            dets = run_detectors(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Error ejecutando detectores en {rec_name}: {e}")
            continue

        rows = build_candidates_and_features(rec_name, signal, fs, beats_true, dets)
        print(f"  → candidatos generados: {len(rows)}")

        all_rows.extend(rows)

    if not all_rows:
        print("⚠️ No se generaron filas. Revisa INCARTDB y los detectores PRO.")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"\n✅ Dataset guardado en {CSV_PATH} con {len(df)} filas.")


if __name__ == "__main__":
    build_dataset_incart()