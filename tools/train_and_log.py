# tools/make_hard_negatives_200_207.py

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch
from scipy.integrate import trapezoid


def extract_shock_features(sig, fs: float):
    """
    Mismas 6 features que usa simulate_dea y los builders:
    [duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio]
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # AGC local (coherente con simulate_dea)
    m = np.max(np.abs(sig))
    if m != 0 and not np.isnan(m):
        sig = sig / m

    duration_sec = float(N / fs)
    energy = float(np.mean(sig ** 2))

    # PSD Welch
    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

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

    return [
        duration_sec,
        energy,
        vf_band / denom,
        vt_band / denom,
        low_band / denom,
        hf_band / denom,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Carpeta donde están los registros MIT-BIH (ej: mitbih)",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)

    # Nuestros negativos duros
    target_records = ["200", "207"]

    rows = []

    print(f"🚨 Extrayendo HARD NEGATIVES (shock=0) de: {target_records}")

    for rec_name in target_records:
        rec_path = db_path / rec_name
        try:
            print(f"→ Leyendo registro {rec_path} ...")
            record = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print(f"❌ Error leyendo {rec_path}: {e}")
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)

        # Misma ventana que el DEA (8 s). Step más agresivo para generar muchos ejemplos.
        WIN_SEC = 8.0
        STEP_SEC = 2.0
        win_samp = int(WIN_SEC * fs)
        step_samp = int(STEP_SEC * fs)

        start = 0
        n_win = 0

        while start + win_samp <= len(sig):
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_shock_features(segment, fs)
            duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio = feats

            rows.append(
                {
                    "db": "MITBIH",
                    "record": rec_name,
                    "start_sec": start / fs,
                    "end_sec": end / fs,
                    "duration_sec": duration_sec,
                    "energy": energy,
                    "vf_ratio": vf_ratio,
                    "vt_ratio": vt_ratio,
                    "low_ratio": low_ratio,
                    "hf_ratio": hf_ratio,
                    "shock": 0,  # etiqueta NO_SHOCK
                }
            )

            n_win += 1
            start += step_samp

        print(f"   {rec_name}: {n_win} ventanas generadas.")

    if not rows:
        print("❌ No se generó ninguna ventana. Revisa la ruta de MITBIH.")
        return

    df = pd.DataFrame(rows)
    out_path = Path("shock_windows_hard_200_207.csv")
    df.to_csv(out_path, index=False)

    print(f"\n✅ HARD NEGATIVES guardados en: {out_path}")
    print(f"   Total ventanas: {len(df)}")


if __name__ == "__main__":
    main()