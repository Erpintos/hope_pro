#!/usr/bin/env python3
import csv
import numpy as np

# ⬇️ AJUSTA ESTO SEGÚN TU PROYECTO
# from pintos_engine.df_hz_v10 import compute_df_hz_v10
from pintos_v10 import compute_df_hz_v10  # <-- cámbialo por el import real


def generate_sine_window(freq_hz: float, fs: float, duration_s: float) -> np.ndarray:
    """
    Genera una ventana con un seno puro de frecuencia freq_hz.
    Sin ruido, amplitud 1.0.
    """
    n_samples = int(duration_s * fs)
    t = np.arange(n_samples) / fs
    signal = np.sin(2.0 * np.pi * freq_hz * t)
    return signal.astype(np.float32)


def run_test_df_synthetic_clean(
    fs: float = 360.0,
    window_s: float = 4.0,
    test_freqs=None,
    n_reps: int = 10,
    out_csv: str = "df_synthetic_clean_v10.csv",
) -> None:
    """
    Test interno de df_hz con tonos limpios sintéticos.
    - Solo usa compute_df_hz_v10 (sin LPM, sin SQI, nada más).
    - Guarda resultados detallados en un CSV.
    - Imprime un pequeño resumen por frecuencia.
    """
    if test_freqs is None:
        test_freqs = [1.0, 2.0, 3.0, 4.0, 5.0]

    rows = []

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "label",
            "true_df_hz",
            "df_hz",
            "error_abs",
            "error_rel",
            "df_confidence",
            "df_rel_power",
            "spectral_flatness",
            "peak_width_hz",
            "band_power_total",
            "band_power_peak",
            "is_valid_df",
            "flags",
        ])

        for freq in test_freqs:
            for rep in range(n_reps):
                label = f"clean_{freq:.2f}Hz_rep{rep:02d}"

                # 1) Generar seno puro
                ecg_window = generate_sine_window(freq_hz=freq, fs=fs, duration_s=window_s)

                # 2) Calcular df_hz
                result = compute_df_hz_v10(ecg_window, fs)

                df_hz = result.get("df_hz", 0.0)
                df_conf = result.get("df_confidence", 0.0)
                df_rel_power = result.get("df_rel_power", 0.0)
                band_power_total = result.get("band_power_total", 0.0)
                band_power_peak = result.get("band_power_peak", 0.0)
                peak_width_hz = result.get("peak_width_hz", 0.0)
                spectral_flatness = result.get("spectral_flatness", 1.0)
                is_valid_df = result.get("is_valid_df", False)
                flags = result.get("flags", [])

                error_abs = abs(df_hz - freq)
                error_rel = (error_abs / freq) if freq > 0 else 0.0

                writer.writerow([
                    label,
                    f"{freq:.6f}",
                    f"{df_hz:.6f}",
                    f"{error_abs:.6f}",
                    f"{error_rel:.6f}",
                    f"{df_conf:.6f}",
                    f"{df_rel_power:.6f}",
                    f"{spectral_flatness:.6f}",
                    f"{peak_width_hz:.6f}",
                    f"{band_power_total:.6e}",
                    f"{band_power_peak:.6e}",
                    int(bool(is_valid_df)),
                    ";".join(flags),
                ])

                rows.append({
                    "true_freq": freq,
                    "df_hz": df_hz,
                    "error_abs": error_abs,
                    "df_conf": df_conf,
                    "is_valid_df": bool(is_valid_df),
                })

    # Pequeño resumen por frecuencia en consola
    print("============================================================")
    print("RESUMEN TEST DF_HZ – TONOS LIMPIOS SINTÉTICOS")
    print(f"fs = {fs} Hz | ventana = {window_s} s | n_reps = {n_reps}")
    print(f"CSV guardado en: {out_csv}")
    print("------------------------------------------------------------")

    test_freqs_sorted = sorted(set([r["true_freq"] for r in rows]))
    for freq in test_freqs_sorted:
        freq_rows = [r for r in rows if r["true_freq"] == freq]
        if not freq_rows:
            continue

        errors = np.array([r["error_abs"] for r in freq_rows])
        confs = np.array([r["df_conf"] for r in freq_rows])
        valids = np.array([1.0 if r["is_valid_df"] else 0.0 for r in freq_rows])

        mean_err = float(errors.mean())
        max_err = float(errors.max())
        mean_conf = float(confs.mean())
        valid_pct = float(100.0 * valids.mean())

        print(f"f = {freq:5.2f} Hz | "
              f"mean_err = {mean_err:6.3f} Hz | "
              f"max_err = {max_err:6.3f} Hz | "
              f"mean_conf = {mean_conf:5.3f} | "
              f"valid = {valid_pct:5.1f}%")

    print("============================================================")
    print("Test sintético de df_hz completado.")


if __name__ == "__main__":
    run_test_df_synthetic_clean()