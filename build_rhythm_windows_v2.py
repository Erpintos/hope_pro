#!/usr/bin/env python3
"""
build_rhythm_windows_v2.py

Construye un CSV global con ventanas y features de RITMO
a partir de los shock_windows_*.csv y las señales WFDB.

Salida: shock_windows_rhythm_v2.csv
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid
from scipy.stats import entropy

ROOT = Path(__file__).resolve().parent
OUT_CSV = ROOT / "shock_windows_rhythm_v2.csv"


# -------------------------------------------------------------------
# Config de bases: dónde está el CSV de ventanas y las señales WFDB
# -------------------------------------------------------------------
DB_CONFIG = [
    # Bases clásicas internas al proyecto
    {
        "name": "MITBIH",
        "csv": ROOT / "shock_windows_mitbih.csv",
        "base": ROOT / "mitbih",
    },
    {
        "name": "VFDB",
        "csv": ROOT / "shock_windows_vfdb.csv",
        "base": ROOT / "vfdb",
    },
    {
        "name": "CUDB",
        "csv": ROOT / "shock_windows_cudb.csv",
        "base": ROOT / "cudb",
    },
    {
        "name": "FANTASIA",
        "csv": ROOT / "shock_windows_fantasia.csv",
        "base": ROOT / "fantasia",
    },
    {
        "name": "NSRDB",
        "csv": ROOT / "shock_windows_nsrdb.csv",
        "base": ROOT / "nsrdb",
    },
    {
        "name": "INCART",
        "csv": ROOT / "shock_windows_incart.csv",
        "base": ROOT / "incart",
    },
    {
        "name": "EDB",
        "csv": ROOT / "shock_windows_edb.csv",
        "base": ROOT / "edb",
    },
    # Bases externas PhysioNet (rutas absolutas que ya usaste en validate)
    {
        "name": "LTAFDB",
        "csv": ROOT / "shock_windows_ltafdb.csv",
        "base": Path(
            "/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/ltafdb/1.0.0"
        ),
    },
    {
        "name": "SDDB",
        "csv": ROOT / "shock_windows_sddb.csv",
        "base": Path(
            "/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/sddb/1.0.0"
        ),
    },
    # Si en el futuro generas más:
    {
        "name": "AFDB",
        "csv": ROOT / "shock_windows_afdb.csv",
        "base": Path(
            "/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/afdb/1.0.0"
        ),
    },
    {
        "name": "PTBDB",
        "csv": ROOT / "shock_windows_ptbdb.csv",
        "base": Path(
            "/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/ptbdb/1.0.0"
        ),
    },
    {
        "name": "PTBXL",
        "csv": ROOT / "shock_windows_ptbxl.csv",
        "base": Path(
            "/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/ptb-xl/1.0.0"
        ),
    },
]


# -------------------------------------------------------------------
# Funciones de features de ritmo
# -------------------------------------------------------------------
def _safe_norm(sig: np.ndarray) -> np.ndarray:
    sig = np.asarray(sig, dtype=float)
    if sig.size == 0:
        return sig
    m = np.max(np.abs(sig))
    if m == 0 or not np.isfinite(m):
        return sig
    return sig / m


def compute_rhythm_features(segment: np.ndarray, fs: float) -> dict:
    """
    Features centrados en RITMO / MORFOLOGÍA:
      - energy
      - line_length
      - zero_cross_rate
      - acf_peak (pico max de autocorrelación normalizada, excluyendo lag 0)
      - spectral_entropy (entropía del espectro 1-30 Hz)
    """
    seg = np.asarray(segment, dtype=float)
    n = seg.size
    if n == 0:
        return {
            "rh_energy": np.nan,
            "rh_line_length": np.nan,
            "rh_zcr": np.nan,
            "rh_acf_peak": np.nan,
            "rh_spec_entropy": np.nan,
        }

    # Normalización local
    seg = _safe_norm(seg)

    # Energía media
    rh_energy = float(np.mean(seg**2))

    # Longitud de línea
    rh_line_length = float(np.sum(np.abs(np.diff(seg))) / max(n - 1, 1))

    # Zero-crossing rate
    signs = np.sign(seg)
    signs[signs == 0] = 1
    zc = np.sum(signs[1:] * signs[:-1] < 0)
    rh_zcr = float(zc) / max(n - 1, 1)

    # Autocorrelación (núcleo central)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        acf = np.correlate(seg, seg, mode="full")
    acf = acf[acf.size // 2 :]  # desde lag 0 en adelante
    if acf[0] != 0:
        acf = acf / acf[0]
    if acf.size > 1:
        rh_acf_peak = float(np.max(acf[1:]))
    else:
        rh_acf_peak = 0.0

    # Espectro 1-30 Hz + entropía
    f, Pxx = welch(seg, fs=fs, nperseg=min(1024, n))
    msk = (f >= 1.0) & (f <= 30.0)
    if not np.any(msk):
        rh_spec_entropy = np.nan
    else:
        ps = Pxx[msk].astype(float) + 1e-12
        ps = ps / np.sum(ps)
        rh_spec_entropy = float(entropy(ps, base=2))

    return {
        "rh_energy": rh_energy,
        "rh_line_length": rh_line_length,
        "rh_zcr": rh_zcr,
        "rh_acf_peak": rh_acf_peak,
        "rh_spec_entropy": rh_spec_entropy,
    }


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    print("📂 Construyendo shock_windows_rhythm_v2.csv a partir de todas las bases...\n")

    all_rows = []

    for cfg in DB_CONFIG:
        db_name = cfg["name"]
        csv_path: Path = cfg["csv"]
        base_path: Path = cfg["base"]

        print(f"📁 DB: {db_name}")
        print(f"   CSV ventanas: {csv_path}")
        print(f"   Ruta señales: {base_path}")

        if not csv_path.exists():
            print("   ⚠️ CSV no encontrado, se ignora.\n")
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"   ❌ Error leyendo {csv_path.name}: {e}\n")
            continue

        # Necesitamos estas columnas mínimas
        needed = {"record", "start_sec", "end_sec", "shock"}
        if not needed.issubset(df.columns):
            print(f"   ❌ Faltan columnas en {csv_path.name}, se ignora.\n")
            continue

        # Agrupar por registro
        by_record = df.groupby("record")
        for rec_name, group in by_record:
            # 🔥 ARREGLO CRÍTICO: convertir siempre a string
            rec_name = str(rec_name)

            rec_path = base_path / rec_name
            try:
                record = wfdb.rdrecord(str(rec_path))
            except Exception as e:
                print(f"   ❌ Error leyendo WFDB {rec_name} en {db_name}: {e}")
                continue

            # Usamos canal 0 por defecto
            try:
                sig = record.p_signal[:, 0].astype(float)
            except Exception:
                sig = record.d_signal[:, 0].astype(float)

            fs = float(record.fs)

            # Recorremos ventanas de este registro
            for row in group.itertuples(index=False):
                start_sec = float(getattr(row, "start_sec"))
                end_sec = float(getattr(row, "end_sec"))
                shock = int(getattr(row, "shock"))

                start_idx = int(round(start_sec * fs))
                end_idx = int(round(end_sec * fs))

                if start_idx < 0 or end_idx <= start_idx or end_idx > len(sig):
                    continue

                segment = sig[start_idx:end_idx]
                feats = compute_rhythm_features(segment, fs)

                out_row = {
                    "db": db_name,
                    "record": rec_name,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "shock": shock,
                }
                out_row.update(feats)
                all_rows.append(out_row)

        print(f"   ✅ Procesado {db_name}, filas acumuladas: {len(all_rows)}\n")

    if not all_rows:
        print("❌ No se ha acumulado ninguna ventana válida.")
        sys.exit(1)

    out_df = pd.DataFrame(all_rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"✅ CSV global de ritmo guardado en: {OUT_CSV}")
    print(f"   Filas totales: {len(out_df)}")


if __name__ == "__main__":
    main()