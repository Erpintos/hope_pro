import pandas as pd
import numpy as np
from pathlib import Path
import wfdb
from scipy.signal import welch

ROOT = Path(__file__).resolve().parent
MITDB = ROOT / "mitbih"
OUT_CSV = ROOT / "shock_windows_mitbih.csv"


def extract_features(sig, fs):
    import numpy as np
    from scipy.signal import welch

    sig = np.asarray(sig, dtype=float)
    N = len(sig)

    # Duración
    duration_sec = float(N / fs)
    energy = float(np.mean(sig ** 2))

    # Welch PSD
    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))

    # Helper
    def band_power(band):
        lo, hi = band
        idx = (f >= lo) & (f <= hi)
        if not np.any(idx):
            return 0.0
        return float(np.trapz(Pxx[idx], f[idx]))

    # -----------------------------
    #    BANDAS ALINEADAS
    # -----------------------------
    total_pow = band_power((1.0, 30.0))
    vf_band   = band_power((3.0, 9.0))
    vt_band   = band_power((2.0, 4.0))
    low_band  = band_power((1.0, 3.0))
    hf_band   = band_power((10.0, 20.0))

    # -----------------------------
    #    RATIOS CORRECTAMENTE DEFINIDOS
    # -----------------------------
    vf_ratio  = vf_band  / (total_pow + 1e-9)
    vt_ratio  = vt_band  / (total_pow + 1e-9)
    low_ratio = low_band / (total_pow + 1e-9)
    hf_ratio  = hf_band  / (total_pow + 1e-9)

    # -----------------------------
    #   DEVOLVER FEATURE VECTOR
    # -----------------------------
    return {
        "duration": duration_sec,
        "energy": energy,
        "vf_ratio": vf_ratio,
        "vt_ratio": vt_ratio,
        "low_ratio": low_ratio,
        "hf_ratio": hf_ratio,
    }
    
def main():
    print("📂 Generando ventanas shock/no-shock automáticas en MITBIH (AGC+features)...")
    print(f"Base: {MITDB}")

    # Ajusta listas si quieres, pero estos te sirven:
    shock_records = ["207", "208"]
    noshock_records = ["200", "201", "202", "203", "209", "210", "214", "219", "221"]

    rows = []

    for rec in shock_records + noshock_records:
        rec_path = MITDB / rec
        print(f"\n➡️ Registro {rec} ...")

        try:
            record = wfdb.rdrecord(str(rec_path))
        except Exception as e:
            print("  ⚠️ Error leyendo WFDB:", e)
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)

        WIN_SEC = 8.0
        STEP_SEC = 4.0
        win_samp = int(WIN_SEC * fs)
        step_samp = int(STEP_SEC * fs)

        start = 0
        label = 1 if rec in shock_records else 0

        while start + win_samp <= len(sig):
            end = start + win_samp
            segment = sig[start:end]

            feats = extract_features(segment, fs)

            row = {
                "db": "MITBIH",
                "record": rec,
                "start_idx": start,
                "end_idx": end,
                "shock": label,
            }
            row.update(feats)
            rows.append(row)

            start += step_samp

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ shock_windows guardado en {OUT_CSV}")
    print("Filas totales:", len(df))
    print("Shock=1:", int((df['shock'] == 1).sum()),
          "Shock=0:", int((df['shock'] == 0).sum()))


if __name__ == "__main__":
    main()