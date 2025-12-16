import numpy as np
import pandas as pd
from pathlib import Path
import wfdb
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent
DB_NAME = "VFDB"
DB_PATH = ROOT / "vfdb"
OUT_CSV = ROOT / "shock_windows_vfdb.csv"

WIN_SEC = 8.0
STEP_SEC = 4.0


def extract_features(segment: np.ndarray, fs: float) -> dict:
    """Features espectrales + energía, con AGC implícito (normalización)."""
    sig = np.asarray(segment, dtype=float)

    # AGC simple: normalizar por máximo
    max_abs = np.max(np.abs(sig)) if len(sig) > 0 else 0.0
    if max_abs > 0:
        sig = sig / max_abs

    N = len(sig)
    duration_sec = float(N / fs) if fs > 0 else 0.0
    energy = float(np.mean(sig ** 2)) if N > 0 else 0.0

    if N < 16 or fs <= 0:
        return {
            "duration_sec": duration_sec,
            "energy": energy,
            "vf_ratio": 0.0,
            "vt_ratio": 0.0,
            "low_ratio": 0.0,
            "hf_ratio": 0.0,
            "spectral_ratio": 0.0,
        }

    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

    def band(b):
        m = (f >= b[0]) & (f <= b[1])
        if not np.any(m):
            return 0.0
        return float(np.trapz(Pxx[m], f[m]))

    total = band((1.0, 30.0))
    vf = band((3.0, 9.0))
    vt = band((2.0, 4.0))
    low = band((1.0, 3.0))
    high = band((10.0, 20.0))

    if total < 1e-9:
        vf_ratio = vt_ratio = low_ratio = hf_ratio = spec_ratio = 0.0
    else:
        vf_ratio = vf / total
        vt_ratio = vt / total
        low_ratio = low / total
        hf_ratio = high / total
        spec_ratio = (vf + vt) / total

    return {
        "duration_sec": duration_sec,
        "energy": energy,
        "vf_ratio": vf_ratio,
        "vt_ratio": vt_ratio,
        "low_ratio": low_ratio,
        "hf_ratio": hf_ratio,
        "spectral_ratio": spec_ratio,
    }


def main():
    if not DB_PATH.exists():
        print(f"❌ No se encuentra el directorio {DB_PATH}")
        return

    print(f"📂 Generando ventanas shock para {DB_NAME} en {DB_PATH} ...")

    rows = []

    dat_files = sorted(DB_PATH.glob("*.dat"))
    if not dat_files:
        print("❌ No se encontraron ficheros .dat en VFDB")
        return

    for dat in dat_files:
        rec = dat.stem
        rec_path = DB_PATH / rec
        print(f"➡️ Registro VFDB {rec} ...")

        try:
            record = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print(f"   ⚠️ Error leyendo {rec_path}: {e}")
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)
        N = len(sig)

        win_samp = int(WIN_SEC * fs)
        step_samp = int(STEP_SEC * fs)

        start = 0
        while start + win_samp <= N:
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_features(segment, fs)

            rows.append({
                "db": DB_NAME,
                "record": rec,
                "start_sec": start / fs,
                "end_sec": end / fs,
                "shock": 1,  # en VFDB asumimos ritmo shockable
                **feats,
            })

            start += step_samp

    if not rows:
        print("❌ No se generaron ventanas.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(f"\n✅ Ventanas VFDB guardadas en: {OUT_CSV}")
    print(f"   Filas totales: {len(df)}")


if __name__ == "__main__":
    main()