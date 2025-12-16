import os
import numpy as np
import pandas as pd
import wfdb

from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)

# Carpeta donde está la European ST-T Database
EDB_DIR = "edb"
CSV_PATH = "pintos_edb_from_7pro.csv"

# Símbolos considerados como "latido de verdad"
BEAT_SYMBOLS = ["N", "L", "R", "V", "A", "a", "S", "F", "/", "Q"]

# Tolerancia para considerar que un candidato coincide con un latido (en segundos)
TOL_SEC = 0.10  # 100 ms

# --------------------------------------------------------
# 1) Cargar un registro de la European ST-T Database (EDB)
# --------------------------------------------------------
def load_edb_record(rec_id: str):
    """
    Carga un registro EDB desde ./edb y devuelve:
      - signal (np.ndarray, 1D)
      - fs (int): frecuencia de muestreo
      - r_ref (np.ndarray): posiciones R anotadas (índices de muestra)
    """
    base = os.path.join("edb", rec_id)

    # EDB suele estar a 250 Hz, multiderivación. Nos quedamos con el canal 0.
    record = wfdb.rdrecord(base)
    fs = int(record.fs)

    # Señal: primer canal
    sig = record.p_signal[:, 0].astype(float)

    # Anotaciones: en EDB el anotador típico es "atr" o "sts". Probamos "atr" primero.
    ann = None
    for annotator in ["atr", "sts", "st"]:
        try:
            ann = wfdb.rdann(base, annotator)
            break
        except Exception:
            continue

    if ann is None:
        raise RuntimeError(f"No se encontraron anotaciones válidas para {rec_id} (probado: atr, sts, st)")

    # Nos quedamos con todos los símbolos que sean latidos (tipo 'N', 'V', etc.).
    # Para no complicar, cogemos TODOS los índices de anotación como "R verdaderos".
    r_ref = ann.sample.astype(int)

    return sig, fs, r_ref

def load_edb_records_list():
    """
    Lee el fichero edb/RECORDS y devuelve la lista de ids de registro (e0103, e0104, ...).
    """
    records_file = os.path.join(EDB_DIR, "RECORDS")
    if not os.path.exists(records_file):
        raise FileNotFoundError(f"No se encuentra {records_file}. ¿Está bien descargada la EDB?")

    with open(records_file, "r") as f:
        records = [line.strip() for line in f if line.strip()]
    return records


def load_edb_records_list():
    """
    Intenta leer edb/RECORDS.
    Si no existe, deduce los ids de registro a partir de los .dat/.hea de la carpeta edb/.
    """
    records_file = os.path.join(EDB_DIR, "RECORDS")

    if os.path.exists(records_file):
        with open(records_file, "r") as f:
            records = [line.strip() for line in f if line.strip()]
        if records:
            print(f"📄 Usando lista de registros desde {records_file}")
            return records

    # Fallback: deducir de los archivos presentes
    print(f"⚠️ No se encontró {records_file}. Deduciendo registros desde el contenido de {EDB_DIR} ...")

    if not os.path.isdir(EDB_DIR):
        raise FileNotFoundError(f"No existe la carpeta {EDB_DIR}. ¿Se descargó la EDB en otro sitio?")

    prefixes = set()
    for fname in os.listdir(EDB_DIR):
        if fname.startswith("."):
            continue
        base, ext = os.path.splitext(fname)
        if ext.lower() in [".dat", ".hea", ".atr"]:
            prefixes.add(base)

    records = sorted(prefixes)
    if not records:
        raise FileNotFoundError(
            f"No se han podido deducir registros en {EDB_DIR}. "
            f"Revisa que la base EDB esté correctamente descargada."
        )

    print(f"✅ Registros deducidos: {len(records)}")
    return records

def build_candidates_from_detectors(beats_true, detections_dict, fs):
    """
    Construye candidatos a partir de la unión de todos los picos detectados
    por los 7 PRO, y etiqueta cada candidato como TP/FP en función de los
    latidos verdaderos (beats_true).
    """
    tol_samples = int(TOL_SEC * fs)

    # Unión de todos los picos
    all_peaks = []
    for arr in detections_dict.values():
        if arr is not None and len(arr) > 0:
            all_peaks.append(np.asarray(arr, dtype=int))

    if not all_peaks:
        return []

    all_peaks = np.unique(np.concatenate(all_peaks))

    rows = []

    for c in all_peaks:
        if beats_true.size > 0:
            dist_true = np.min(np.abs(beats_true - c))
        else:
            dist_true = 10**9

        label = 1 if dist_true <= tol_samples else 0

        # Para cada detector: ¿hay pico cerca de este candidato?
        feats = {}
        votes = 0
        for name, arr in detections_dict.items():
            arr = np.asarray(arr, dtype=int)
            if arr.size == 0:
                hit = 0
            else:
                # ¿Algún pico de este detector a tol_samples de c?
                hit = int(np.any(np.abs(arr - c) <= tol_samples))
            feats[f"has_{name}"] = hit
            votes += hit

        row = {
            "sample": int(c),
            "label": int(label),
            "votes": int(votes),
            "dist_to_true": float(dist_true),
        }
        row.update(feats)
        rows.append(row)

    return rows


def build_dataset_edb():
    records = load_edb_records_list()
    all_rows = []

    print("=== Construyendo dataset Pintos desde 7 PRO en EDB ===")
    print(f"Registros encontrados: {len(records)}")

    for rec_id in records:
        print(f"\n>>> Procesando EDB {rec_id} ...")

        try:
            signal, fs, beats_true = load_edb_record(rec_id)
        except Exception as e:
            print(f"  ⚠️ No se pudo cargar {rec_id}: {e}")
            continue

        # Detectores PRO
        try:
            r_neuro = detect_r_peaks_neurokit_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Neurokit PRO falló en {rec_id}: {e}")
            r_neuro = np.array([], dtype=int)

        try:
            r_hamilton = detect_r_peaks_hamilton_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Hamilton PRO falló en {rec_id}: {e}")
            r_hamilton = np.array([], dtype=int)

        try:
            r_pantom = detect_r_peaks_pantompkins_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ PanTompkins PRO falló en {rec_id}: {e}")
            r_pantom = np.array([], dtype=int)

        try:
            r_chris = detect_r_peaks_christov_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Christov PRO falló en {rec_id}: {e}")
            r_chris = np.array([], dtype=int)

        try:
            r_elg = detect_r_peaks_elgendi_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Elgendi PRO falló en {rec_id}: {e}")
            r_elg = np.array([], dtype=int)

        try:
            r_engz = detect_r_peaks_engzee_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ Engzee PRO falló en {rec_id}: {e}")
            r_engz = np.array([], dtype=int)

        try:
            r_gqrs = detect_r_peaks_gqrs_pro(signal, fs)
        except Exception as e:
            print(f"  ⚠️ GQRS PRO falló en {rec_id}: {e}")
            r_gqrs = np.array([], dtype=int)

        detections = {
            "neurokit": r_neuro,
            "hamilton": r_hamilton,
            "pantompkins": r_pantom,
            "christov": r_chris,
            "elgendi": r_elg,
            "engzee": r_engz,
            "gqrs": r_gqrs,
        }

        rows = build_candidates_from_detectors(beats_true, detections, fs)
        for row in rows:
            row["record"] = rec_id

        print(f"  → candidatos generados: {len(rows)}")
        all_rows.extend(rows)

    if not all_rows:
        print("⚠️ No se generaron filas. Revisa que la EDB y los detectores funcionen.")
        return

    df = pd.DataFrame(all_rows)

    # Orden de columnas
    cols = [
        "record",
        "sample",
        "label",
        "votes",
        "dist_to_true",
        "has_neurokit",
        "has_hamilton",
        "has_pantompkins",
        "has_christov",
        "has_elgendi",
        "has_engzee",
        "has_gqrs",
    ]
    df = df[cols]

    df.to_csv(CSV_PATH, index=False)
    print(f"\n✅ Dataset guardado en {CSV_PATH}")
    print(f"   Total filas: {len(df)}")


if __name__ == "__main__":
    build_dataset_edb()