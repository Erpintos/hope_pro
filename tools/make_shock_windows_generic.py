#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid


# =====================================================
# 1. MISMAS FEATURES QUE PINTOS-SHOCK (6 columnas)
# =====================================================
def extract_shock_features(sig: np.ndarray, fs: float):
    """
    Features para PINTOS-SHOCK, coherentes con tu pipeline actual:

    [duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio]
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # AGC local: normalizar amplitud
    m = np.max(np.abs(sig)) if N > 0 else 0.0
    if m != 0.0 and np.isfinite(m):
        sig = sig / m

    duration_sec = float(N / fs) if fs > 0 else 0.0
    energy = float(np.mean(sig ** 2)) if N > 0 else 0.0

    # PSD de Welch
    if N < 4:
        # Señal ridícula, devolvemos todo a cero
        return [
            duration_sec,
            energy,
            0.0, 0.0, 0.0, 0.0,
        ]

    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

    def band_pow(bmin: float, bmax: float) -> float:
        msk = (f >= bmin) & (f <= bmax)
        if not np.any(msk):
            return 0.0
        return float(trapezoid(Pxx[msk], f[msk]))

    # Total útil y bandas coherentes con el entrenamiento
    total_pow = band_pow(1.0, 30.0)
    vf_band = band_pow(3.0, 9.0)
    vt_band = band_pow(2.0, 4.0)
    low_band = band_pow(1.0, 3.0)
    hf_band = band_pow(10.0, 20.0)

    denom = total_pow + 1e-9

    vf_ratio = vf_band / denom
    vt_ratio = vt_band / denom
    low_ratio = low_band / denom
    hf_ratio = hf_band / denom

    return [
        duration_sec,
        energy,
        vf_ratio,
        vt_ratio,
        low_ratio,
        hf_ratio,
    ]


# =====================================================
# 2. GENERADOR GENÉRICO POR BASE
# =====================================================
def make_windows_for_db(db_name: str, db_path: Path,
                        win_sec: float = 8.0,
                        step_sec: float = 2.0):
    """
    Recorre todos los .dat de una base WFDB y genera ventanas NO_SHOCK (shock=0).
    """
    db_upper = db_name.upper()
    print(f"📂 Base: {db_upper}")
    print(f"📁 Ruta: {db_path}")

    if not db_path.exists():
        print(f"❌ La ruta no existe: {db_path}")
        return None

    dat_files = sorted(p for p in db_path.glob("*.dat"))
    if not dat_files:
        print("⚠️ No se han encontrado ficheros .dat en esta carpeta.")
        return None

    rows = []
    total_win = 0

    for dat_file in dat_files:
        rec_id = dat_file.stem
        rec_path = db_path / rec_id

        try:
            record = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print(f"❌ Error leyendo {db_upper}/{rec_id}: {e}")
            continue

        if not hasattr(record, "p_signal") or record.p_signal is None:
            print(f"⚠️ {db_upper}/{rec_id}: sin p_signal, se salta.")
            continue

        sig = record.p_signal[:, 0]  # canal 0
        fs = float(getattr(record, "fs", 0.0))
        if fs <= 0:
            print(f"⚠️ {db_upper}/{rec_id}: fs inválida ({fs}), se salta.")
            continue

        N = len(sig)
        win_samp = int(win_sec * fs)
        step_samp = int(step_sec * fs)

        if win_samp <= 0 or step_samp <= 0 or N < win_samp:
            print(f"⚠️ {db_upper}/{rec_id}: señal demasiado corta, se salta.")
            continue

        print(f"   → {db_upper}/{rec_id}: N={N} muestras, fs={fs} Hz")

        start = 0
        local_win = 0

        while start + win_samp <= N:
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_shock_features(segment, fs)

            start_sec = start / fs
            end_sec = end / fs

            rows.append({
                "db": db_upper,
                "record": rec_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": feats[0],
                "energy": feats[1],
                "vf_ratio": feats[2],
                "vt_ratio": feats[3],
                "low_ratio": feats[4],
                "hf_ratio": feats[5],
                "shock": 0,   # CLASE NO_SHOCK
            })

            local_win += 1
            total_win += 1
            start += step_samp

        print(f"      Ventanas generadas: {local_win}")

    if not rows:
        print("⚠️ No se generaron ventanas para esta base.")
        return None

    df = pd.DataFrame(rows)
    print(f"\n✅ {db_upper}: {len(df)} ventanas NO_SHOCK generadas.")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=str,
        required=True,
        help="Nombre corto de la base: afdb, ltafdb, ptbdb, ptbxl, sddb",
    )
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Ruta a la carpeta donde están los .dat de esa base",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=".",
        help="Carpeta donde guardar shock_windows_<db>.csv",
    )
    args = parser.parse_args()

    db_name = args.db.lower()
    db_path = Path(args.db_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = make_windows_for_db(db_name, db_path)
    if df is None:
        print("❌ No hay datos para guardar, saliendo.")
        return

    out_file = out_dir / f"shock_windows_{db_name}.csv"
    df.to_csv(out_file, index=False)
    print(f"\n💾 CSV guardado en: {out_file}")


if __name__ == "__main__":
    main()