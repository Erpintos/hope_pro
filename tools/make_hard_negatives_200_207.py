# tools/make_hard_negatives_200_207.py

import argparse
from pathlib import Path

import numpy as np
import wfdb
import pandas as pd
from scipy.signal import welch
from scipy.integrate import trapezoid


def extract_shock_features(sig, fs: float):
    """
    Mismas features que usamos en simulate_dea:
    [duration_sec, energy, vf_ratio, vt_ratio, low_ratio, hf_ratio]
    """
    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # AGC local
    m = np.max(np.abs(sig))
    if m != 0 and not np.isnan(m):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Carpeta de la base MITBIH (ej: mitbih)",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)

    # Detectamos raíz del proyecto (donde están shock_windows_*.csv)
    here = Path(__file__).resolve().parent
    root = here.parent  # asumimos que tools/ cuelga de la raíz

    target_records = ["200", "207"]

    rows = []

    print(f"🚨 Extrayendo HARD NEGATIVES de {target_records} (shock=0)")

    for rec_name in target_records:
        rec_path = db_path / rec_name
        try:
            record = wfdb.rdrecord(str(rec_path))
            sig = record.p_signal[:, 0]
            fs = float(record.fs)

            WIN_SEC = 8.0
            STEP_SEC = 2.0
            win_samp = int(WIN_SEC * fs)
            step_samp = int(STEP_SEC * fs)

            start = 0
            count = 0

            while start + win_samp <= len(sig):
                segment = sig[start:start + win_samp]
                feats = extract_shock_features(segment, fs)

                rows.append({
                    "db": "MITBIH",
                    "record": rec_name,
                    "start_sec": start / fs,
                    "end_sec": (start + win_samp) / fs,
                    "duration_sec": feats[0],
                    "energy": feats[1],
                    "vf_ratio": feats[2],
                    "vt_ratio": feats[3],
                    "low_ratio": feats[4],
                    "hf_ratio": feats[5],
                    "shock": 0,
                    "source": "HARD_NEG_200_207",
                })

                start += step_samp
                count += 1

            print(f"   → {rec_name}: {count} ventanas")

        except Exception as e:
            print(f"❌ Error en {rec_name}: {e}")

    df = pd.DataFrame(rows)

    out_path = root / "shock_windows_hard_200_207.csv"
    df.to_csv(out_path, index=False)

    print(f"\n✅ Guardado {out_path} con {len(df)} ventanas.")


if __name__ == "__main__":
    main()