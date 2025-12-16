import pandas as pd
import numpy as np
from pathlib import Path
import wfdb
from scipy.signal import welch

CATALOG_CSV = "shock_catalog.csv"
OUTPUT_CSV = "shock_windows.csv"

ROOT = Path(__file__).resolve().parent

DB_PATHS = {
    "MITBIH": ROOT / "mitbih",
}


def get_r_peaks_from_ann(db_name: str, rec_id: str | int):
    """
    Usa las anotaciones 'atr' como ground truth de picos (no PINTOS).
    Para entrenamiento de shock/no-shock nos vale picos verdaderos.
    """
    base = DB_PATHS[db_name] / str(rec_id)
    ann = wfdb.rdann(str(base), "atr")
    return np.asarray(ann.sample, dtype=int)


def compute_basic_features(signal: np.ndarray, fs: float, r_peaks: np.ndarray):
    """
    Features sencillos pero potentes para clasificación shock/no-shock.
    Se pueden ampliar luego.
    """
    sig = np.asarray(signal, dtype=float)
    N = len(sig)
    duration_sec = N / fs

    # Energía global
    energy = float(np.mean(sig**2))

    # HR y RR
    # Filtramos R-peaks dentro del segmento
    if len(r_peaks) >= 2:
        rr = np.diff(r_peaks)
        rr_sec = rr / fs
        hr = float(60.0 / np.mean(rr_sec)) if np.mean(rr_sec) > 1e-6 else 0.0
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
    else:
        hr = 0.0
        rr_mean = 0.0
        rr_std = 0.0

    # Espectro de potencia (Welch)
    f, Pxx = welch(sig, fs=fs, nperseg=min(1024, N))
    f = np.asarray(f)
    Pxx = np.asarray(Pxx)

    def band_power(band):
        mask = (f >= band[0]) & (f <= band[1])
        if not np.any(mask):
            return 0.0
        return float(np.trapz(Pxx[mask], f[mask]))

    total_pow = band_power((0.5, fs / 2.0))
    vf_band = band_power((4.0, 10.0))      # banda típica de VF gruesa
    vt_band = band_power((2.0, 4.0))       # taquicardia ventricular
    low_band = band_power((0.5, 2.0))      # actividad más lenta

    vf_ratio = vf_band / (total_pow + 1e-9)
    vt_ratio = vt_band / (total_pow + 1e-9)
    low_ratio = low_band / (total_pow + 1e-9)

    # Caos simple: relación entre energía alta frecuencia y baja
    hf_band = band_power((10.0, 20.0))
    hf_ratio = hf_band / (total_pow + 1e-9)

    features = {
        "duration_sec": duration_sec,
        "energy": energy,
        "hr": hr,
        "rr_mean": rr_mean,
        "rr_std": rr_std,
        "vf_ratio": vf_ratio,
        "vt_ratio": vt_ratio,
        "low_ratio": low_ratio,
        "hf_ratio": hf_ratio,
    }

    return features


def main():
    catalog = pd.read_csv(CATALOG_CSV)
    rows = []

    print(f"📂 Cargando catálogo de ventanas shock desde {CATALOG_CSV} ...")
    print("Filas:", len(catalog))

    for i, row in catalog.iterrows():
        db = str(row["db"])
        rec = str(row["record"])
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])
        shock = int(row["shock"])

        if db not in DB_PATHS:
            print(f"  ⚠️ DB {db} no definida en DB_PATHS, saltando fila {i}")
            continue

        base = DB_PATHS[db] / rec
        print(f"\n➡️ Procesando {db} / {rec} [{start_sec}-{end_sec}]s shock={shock}")

        try:
            record = wfdb.rdrecord(str(base))
        except Exception as e:
            print("  ⚠️ Error leyendo registro:", e)
            continue

        sig = record.p_signal[:, 0]
        fs = float(record.fs)

        start_idx = int(start_sec * fs)
        end_idx = int(end_sec * fs)

        if start_idx < 0:
            start_idx = 0
        if end_idx > len(sig):
            end_idx = len(sig)

        if end_idx - start_idx < int(2 * fs):
            print("  ⚠️ Ventana demasiado corta, saltando.")
            continue

        segment = sig[start_idx:end_idx]
        r_peaks_all = get_r_peaks_from_ann(db, rec)
        # Filtrar picos dentro del segmento
        mask = (r_peaks_all >= start_idx) & (r_peaks_all < end_idx)
        r_peaks_seg = r_peaks_all[mask] - start_idx

        feats = compute_basic_features(segment, fs, r_peaks_seg)

        out_row = {
            "db": db,
            "record": rec,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "shock": shock,
        }
        out_row.update(feats)
        rows.append(out_row)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ shock_windows guardado en {OUTPUT_CSV}")
    print("Filas totales:", len(df_out))


if __name__ == "__main__":
    main()
