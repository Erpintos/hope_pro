import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from ecgdetectors import Detectors

ROOT = Path(__file__).resolve().parent
MITBIH_PATH = ROOT / "mitbih"
NSRDB_PATH = ROOT / "nsrdb"


def get_db_path(db_name: str) -> Path:
    db_name = db_name.upper()
    if db_name == "MITBIH":
        return MITBIH_PATH
    if db_name == "NSRDB":
        return NSRDB_PATH
    raise ValueError(f"DB desconocida: {db_name}. Usa MITBIH o NSRDB.")


def compute_wqrs_peaks(db_path: Path, rec_id: str) -> np.ndarray:
    base = db_path / str(rec_id)
    record = wfdb.rdrecord(str(base))
    signal = record.p_signal[:, 0]
    fs = record.fs

    detectors = Detectors(fs)
    peaks = detectors.wqrs_detector(signal)
    return np.array(peaks, dtype=int)

def main():
    parser = argparse.ArgumentParser(
        description="Añade columna WQRS (py-ecg-detectors) a un CSV de PINTOS."
    )
    parser.add_argument("--csv", type=str, required=True,
                        help="Ruta al CSV (p.ej. pintos_mitbih_from_7pro.csv)")
    parser.add_argument("--db", type=str, required=True,
                        help="Nombre de la base: MITBIH o NSRDB")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    db_path = get_db_path(args.db)

    print(f"📂 Cargando CSV desde {csv_path} ...")
    df = pd.read_csv(csv_path)

    if "record" not in df.columns or "idx" not in df.columns:
        raise RuntimeError("El CSV debe tener columnas 'record' e 'idx'.")

    # Inicializamos columna WQRS a 0
    df["wqrs"] = 0

    records = sorted(df["record"].unique())
    print(f"Registros encontrados: {len(records)}")

    for rec in records:
        print(f"➡️ Procesando registro {rec} ...")
        peaks = compute_wqrs_peaks(db_path, rec)

        mask = (df["record"] == rec)
        idxs = df.loc[mask, "idx"].values

        df.loc[mask, "wqrs"] = np.isin(idxs, peaks).astype(int)
        print(f"   → picos WQRS: {len(peaks)}, candidatos en CSV: {mask.sum()}")

    out_path = csv_path.with_name(csv_path.stem + "_with_wqrs.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✅ CSV con WQRS guardado en {out_path}")


if __name__ == "__main__":
    main()