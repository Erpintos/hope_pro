# dea_core/v8_features.py
# ----------------------------------------------
# FEATURES ESPECIALES PINTOS V8 (REGLAS CLÍNICAS)
# ----------------------------------------------

from __future__ import annotations
import numpy as np
import scipy.signal as ss

FS_V8 = 250.0


def _welch_psd(sig: np.ndarray, fs: float = FS_V8):
    sig = np.asarray(sig, dtype=np.float32).flatten()
    if sig.size < 128:
        raise ValueError("Señal demasiado corta para Welch.")
    f, pxx = ss.welch(sig, fs=fs, nperseg=min(1024, sig.size))
    pxx = np.maximum(pxx, 1e-15)
    return f, pxx


def compute_v8_rule_features(sig_250: np.ndarray, fs: float = FS_V8) -> dict:
    """
    Calcula las métricas clínicas clave para las reglas V8 sobre UNA ventana:

      - amp_pp              : amplitud pico-pico (mismas unidades que el ECG)
      - df_hz               : frecuencia dominante global (0.5–20 Hz)
      - rel_pow_4_10        : potencia relativa banda VF (4–10 Hz)
      - spec_entropy_bits   : entropía espectral en bits

    Entrada:
      sig_250: ventana ya re-muestreada a 250 Hz, filtrada y normalizada
               (idealmente salida de preproc_pipeline_v8, pero sirve con
                cualquier señal razonablemente limpia).
    """
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    if sig.size < int(4 * fs):
        # para estas reglas asumimos ~8 s, pero mínimo 4 s
        raise ValueError("compute_v8_rule_features requiere al menos 4 s de señal.")

    # --- 1) Amplitud pico-pico (últimos 4 s) ---
    n_last = int(4.0 * fs)
    tail = sig[-n_last:]
    amp_pp = float(np.ptp(tail))  # ~mV si la señal viene en mV

    # --- 2) PSD via Welch ---
    f, pxx = _welch_psd(sig, fs=fs)
    power_total = float(np.sum(pxx))

    # --- 3) Frecuencia dominante 0.5–20 Hz ---
    mask_df = (f >= 0.5) & (f <= 20.0)
    if np.any(mask_df):
        idx = np.argmax(pxx[mask_df])
        df_hz = float(f[mask_df][idx])
    else:
        df_hz = 0.0

    # --- 4) Potencia relativa banda 4–10 Hz ---
    mask_band = (f >= 4.0) & (f <= 10.0)
    band_power = float(np.sum(pxx[mask_band]))
    rel_pow_4_10 = float(band_power / (power_total + 1e-12))

    # --- 5) Entropía espectral (Shannon, bits) ---
    p_norm = pxx / (power_total + 1e-12)
    spec_entropy_bits = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)))

    return {
        "amp_pp": amp_pp,
        "df_hz": df_hz,
        "rel_pow_4_10": rel_pow_4_10,
        "spec_entropy_bits": spec_entropy_bits,
    }


def features_dict_to_vector(feat_dict: dict, order: list[str] | None = None):
    """
    Convierte el dict de features V8 a vector numpy, con un orden definido.
    Por defecto usa un orden estándar.
    """
    if order is None:
        order = ["amp_pp", "df_hz", "rel_pow_4_10", "spec_entropy_bits"]
    vec = np.array([float(feat_dict.get(k, 0.0)) for k in order], dtype=np.float32)
    return vec, order