# tools/build_windows_new_dbs.py

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid


# ====== FEATURES: MISMA DEFINICIÓN QUE EN EL ENGINE / SIMULATE ======
def extract_shock_features(sig: np.ndarray, fs: float):
    """
    Devuelve lista:
    [duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio]
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # AGC local
    m = np.max(np.abs(sig))
    if m != 0 and np.isfinite(m):
        sig = sig / m

    duration_sec = float(N / fs)
    energy = float(np.mean(sig ** 2))

    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))

    def band_pow(bmin, bmax):
        msk = (f >= bmin) & (f <= bmax)
        if not np.any(msk):
            return 0.0
        return float(trapezoid(Pxx[msk], f[msk]))

    total_pow = band_pow(1.0, 30.0)
    vf_band = band_pow(3.0, 9.0)
    vt_band = band_pow(2.0, 4.0)
    low_band = band_pow(1.0, 3.0)
    hf_band = band_pow(10.0, 20.0)

    denom = total_pow + 1e-9

    return [
        duration_sec,
        energy,
        vf_band / denom,
        vt_band / denom,
        low_band / denom,
        hf_band / denom,
    ]


def build_windows_for_db(db_root: Path,
                         db_name: str,
                         label: int,
                         win_sec: float = 8.0,
                         step_sec: float = 4.0):
    """
    Recorre TODOS los .dat de la base (recursivo),
    saca ventanas deslizantes y devuelve un DataFrame con features.
    """
    rows = []
    db_root = db_root.resolve()

    print(f"\n📂 Procesando base: {db_name}")
    print(f"📁 Carpeta: {db_root}")

    dat_files = sorted(db_root.rglob("*.dat"))
    if not dat_files:
        print(f"⚠️ No se han encontrado .dat en {db_root}")
        return pd.DataFrame()

    print(f"→ Registros encontrados: {len(dat_files)} (.dat)")

    for dat_path in dat_files:
        rec_stem = dat_path.with_suffix("")  # quitamos .dat
        rec_name = rec_stem.relative_to(db_root).as_posix()

        try:
            record = wfdb.rdrecord(str(rec_stem))
        except Exception as e:
            print(f"   ❌ Error leyendo {rec_name}: {e}")
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)

        win_samp = int(win_sec * fs)
        step_samp = int(step_sec * fs)

        start = 0
        local_count = 0

        while start + win_samp <= len(sig):
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_shock_features(segment, fs)

            rows.append({
                "db": db_name,
                "record": rec_name,
                "start_sec": start / fs,
                "end_sec": end / fs,
                "duration_sec": win_sec,
                "energy": feats[1],
                "vf_ratio": feats[2],
                "vt_ratio": feats[3],
                "low_ratio": feats[4],
                "hf_ratio": feats[5],
                "shock": int(label),
            })

            start += step_samp
            local_count += 1

        print(f"   ✔ {rec_name}: {local_count} ventanas")

    df = pd.DataFrame(rows)
    print(f"✅ Total ventanas {db_name}: {len(df)}")

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bases_root",
        type=str,
        required=True,
        help="Ruta a la carpeta donde están afdb, ltafdb, ptbdb, sddb, etc."
    )
    args = parser.parse_args()

    bases_root = Path(args.bases_root).resolve()

    # Mapa de bases -> (subcarpeta, etiqueta shock)
    # Nota: por ahora:
    #   - sddb  → lo tratamos como SHOCK (1)
    #   - afdb, ltafdb, ptbdb → NO_SHOCK (0)
    config = [
        ("afdb",   0),
        ("ltafdb", 0),
        ("ptbdb",  0),
        ("sddb",   1),
    ]

    all_dfs = []

    for subdir, label in config:
        db_path = bases_root / subdir
        if not db_path.exists():
            print(f"⚠️ Base {subdir} no encontrada en {bases_root}, se ignora.")
            continue

        df_db = build_windows_for_db(
            db_root=db_path,
            db_name=subdir.upper(),
            label=label,
            win_sec=8.0,
            step_sec=4.0,
        )
        if not df_db.empty:
            all_dfs.append(df_db)

    if not all_dfs:
        print("❌ No se han generado ventanas de ninguna base.")
        return

    full_df = pd.concat(all_dfs, ignore_index=True)
    out_path = Path("shock_windows_new_global.csv")
    full_df.to_csv(out_path, index=False)
    print(f"\n💾 CSV global guardado en: {out_path}")
    print(full_df["shock"].value_counts())


if __name__ == "__main__":
    main()