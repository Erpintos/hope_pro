# build_shock_windows_mitbih_hard.py
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid


def extract_shock_features(sig, fs: float):
    """
    MISMAS FEATURES QUE EL RF:
    [duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio]
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # AGC local (igual que en simulate_dea)
    m = np.max(np.abs(sig))
    if m != 0 and not np.isnan(m):
        sig = sig / m

    duration_sec = float(N / fs)
    energy = float(np.mean(sig ** 2))

    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))

    def band_pow(bmin: float, bmax: float) -> float:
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

    vf_ratio = vf_band / denom
    vt_ratio = vt_band / denom
    low_ratio = low_band / denom
    hf_ratio = hf_band / denom

    return {
        "duration_sec": duration_sec,
        "energy": energy,
        "vf_ratio": vf_ratio,
        "vt_ratio": vt_ratio,
        "low_ratio": low_ratio,
        "hf_ratio": hf_ratio,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Carpeta MITBIH (por ej. 'mitbih')"
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)

    # Nuestros negativos duros
    target_records = ["200", "207"]

    rows = []
    print("🚨 Extrayendo HARD NEGATIVES de MITBIH (200, 207) como shock=0")

    for rec_name in target_records:
        rec_path = db_path / rec_name
        print(f"➡️ Registro {rec_name} ...")
        try:
            rec = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print(f"   ❌ Error cargando {rec_name}: {e}")
            continue

        sig = rec.p_signal[:, 0]
        fs = float(rec.fs)

        WIN_SEC = 8.0
        STEP_SEC = 2.0  # overlap fuerte para tener muchos ejemplos

        win_samp = int(WIN_SEC * fs)
        step_samp = int(STEP_SEC * fs)

        start = 0
        n = 0
        while start + win_samp <= len(sig):
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_shock_features(segment, fs)

            row = {
                "db": "MITBIH",
                "record": rec_name,
                "start_sec": start / fs,
                "end_sec": end / fs,
                **feats,
                "shock": 0,  # CLAVE: NEGATIVO DURO
            }
            rows.append(row)

            n += 1
            start += step_samp

        print(f"   → {n} ventanas extraídas de {rec_name}")

    if not rows:
        print("❌ No se generaron ventanas.")
        return

    df = pd.DataFrame(rows)
    out_path = Path("shock_windows_mitbih_hard.csv")
    df.to_csv(out_path, index=False)
    print(f"\n✅ CSV de hard negatives guardado en: {out_path}")
    print(f"   Nº total de ventanas: {len(df)}")


if __name__ == "__main__":
    main()