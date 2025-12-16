import numpy as np
import pandas as pd
import wfdb
from pathlib import Path

from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro
)

ROOT = Path(__file__).resolve().parent

# ⚠️ AJUSTA AQUÍ SI TU CARPETA SE LLAMA DISTINTO
# Ejemplos posibles: ROOT / "mitdb", ROOT / "mitbih", etc.
MITBIH_PATH = ROOT / "mitbih"

OUTPUT_CSV = ROOT / "pintos_mitbih_from_7pro.csv"


def load_mitbih_record(rec_id):
    base = MITBIH_PATH / rec_id
    record = wfdb.rdrecord(str(base))
    ann = wfdb.rdann(str(base), "atr")

    signal = record.p_signal[:, 0]
    fs = record.fs
    true = ann.sample

    return signal, fs, true


def run_7pro(signal, fs):
    return {
        "neurokit": detect_r_peaks_neurokit_pro(signal, fs),
        "hamilton": detect_r_peaks_hamilton_pro(signal, fs),
        "pantom": detect_r_peaks_pantompkins_pro(signal, fs),
        "christov": detect_r_peaks_christov_pro(signal, fs),
        "elgendi": detect_r_peaks_elgendi_pro(signal, fs),
        "engzee": detect_r_peaks_engzee_pro(signal, fs),
        "gqrs": detect_r_peaks_gqrs_pro(signal, fs)
    }


def build_dataset_mitbih():
    print("=== Construyendo dataset PINTOS desde 7 PRO en MITBIH ===")

    if not MITBIH_PATH.exists():
        print(f"❌ ERROR: carpeta MITBIH no encontrada en: {MITBIH_PATH}")
        print("   Ajusta MITBIH_PATH en el script al nombre correcto de tu carpeta.")
        return

    records = sorted([
        f.name.replace(".dat", "")
        for f in MITBIH_PATH.iterdir()
        if f.name.endswith(".dat")
    ])

    print(f"Registros encontrados: {len(records)}")

    rows = []

    for rec in records:
        print(f"\n>>> Procesando MITBIH {rec} ...")

        try:
            signal, fs, true_beats = load_mitbih_record(rec)
        except Exception as e:
            print("  ⚠️ Error cargando:", e)
            continue

        detectors = run_7pro(signal, fs)
        all_candidates = sorted(set(np.concatenate(list(detectors.values()))))

        print(f"  → candidatos generados: {len(all_candidates)}")

        for idx in all_candidates:
            row = {
                "db": "MITBIH",
                "record": rec,
                "idx": idx,
                "y": 1 if idx in true_beats else 0
            }
            for k, v in detectors.items():
                row[k] = 1 if idx in v else 0

            rows.append(row)

    if not rows:
        print("⚠️ No se generaron filas. Revisa anotaciones y detectores.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Dataset guardado en {OUTPUT_CSV}")
    print(f"Total filas: {len(df)}")


if __name__ == "__main__":
    build_dataset_mitbih()