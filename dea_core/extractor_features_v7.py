#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extractor_features_v7.py
------------------------
Extractor V7: features consolidadas (morfología + dinámica).

• Reutiliza V6 para las 18 features base.
• Añade:
    - morph_stability  (autocorrelación / repetitividad)
    - Hjorth Activity / Mobility / Complexity
    - TKEO Mean / Max
    - Katz Fractal Dimension
    - rr_mean, rr_std, rr_pattern_score  (dinámica RR sencilla)

Devuelve:
    feats: np.ndarray (len(FEATURE_NAMES_V7),)
    debug: dict con métricas auxiliares
"""

from __future__ import annotations
import numpy as np
import scipy.signal
import numpy as np
from scipy.signal import welch

# ---------------------------------------------------------
# 1) LISTA CANÓNICA DE FEATURES V7
#    (18 base V6 + 1 morph + 6 nuevas + 3 RR = 28)
# ---------------------------------------------------------

FEATURE_NAMES_V7 = [
    # --- BASE V6 (18) ---
    "acf_max",          # 0
    "acf_decay",        # 1
    "sdnn",             # 2
    "rmssd",            # 3
    "sampen",           # 4
    "lzc",              # 5
    "spec_energy_fv",   # 6
    "spec_bw",          # 7
    "amsa",             # 8
    "spec_ent",         # 9
    "org_idx",          #10
    "slope_mean",       #11
    "amp_std",          #12
    "acc_rms",          #13
    "phase_area",       #14
    "flow_proxy",       #15
    "energy",           #16
    "zcr",              #17

    # --- MORFOLOGÍA EXTRA ---
    "morph_stability",  #18

    # --- V7 NUEVAS (6) ---
    "hjorth_activity",  #19
    "hjorth_mobility",  #20
    "hjorth_complexity",#21
    "tkeo_mean",        #22
    "tkeo_max",         #23
    "katz_fd",          #24

    # --- RITMO (RR) ---
    "rr_mean",          #25
    "rr_std",           #26
    "rr_pattern_score", #27
]

# ---------------------------------------------------------
# 2) IMPORTAR FEATURES V6 (18 BASE) - SOLUCIÓN PARA CARGA DINÁMICA
# ---------------------------------------------------------

import importlib.util
from pathlib import Path

try:
    # 1. Intento de importación relativa normal (si es importado como paquete)
    from .extractor_features_v6 import compute_features_v6
except (ImportError, ModuleNotFoundError):
    # 2. Si falla (p.ej., cargado dinámicamente con importlib.util), cargamos v6.py
    #    usando la ruta de este archivo (v7.py)
    try:
        # __file__ contiene la ruta al archivo actual (v7.py)
        current_dir = Path(__file__).resolve().parent
        EXTRACTOR_V6_PATH = current_dir / "extractor_features_v6.py"

        # Carga directa del extractor V6
        spec_v6 = importlib.util.spec_from_file_location("extractor_features_v6", EXTRACTOR_V6_PATH)
        extractor_v6 = importlib.util.module_from_spec(spec_v6)
        spec_v6.loader.exec_module(extractor_v6)

        # Asignar la función
        compute_features_v6 = extractor_v6.compute_features_v6

    except Exception as e:
        print(f"ERROR: No se pudo cargar extractor_features_v6.py. Detalle: {e}")
        # Si la carga dinámica falla, levantamos la excepción para detener el proceso.
        raise RuntimeError("No se pudo resolver la dependencia de extractor_features_v6.")

# ---------------------------------------------------------
# 3) FUNCIONES AUXILIARES V7
# ---------------------------------------------------------

def _compute_morph_stability(sig_250: np.ndarray, n_segments: int = 8) -> float:
    """
    Estima la estabilidad morfológica de la ventana.
    0  → muy caótica / poco repetitiva
    1  → muy repetitiva y estable

    Estrategia:
      - normalizar la señal
      - dividir en n_segments trozos iguales
      - correlación coseno entre trozos consecutivos
      - media de las correlaciones reescalada a [0,1]
    """
    sig = np.asarray(sig_250, dtype=np.float32).flatten()
    L = sig.shape[0]
    if L < n_segments * 10:
        # ventana demasiado corta → valor neutro
        return 0.5

    # normalizar
    m = float(np.mean(sig))
    s = float(np.std(sig) + 1e-9)
    sig = (sig - m) / s

    seg_len = L // n_segments
    sig = sig[: seg_len * n_segments]
    segments = sig.reshape(n_segments, seg_len)

    corrs = []
    for i in range(n_segments - 1):
        a = segments[i]
        b = segments[i + 1]

        a = a - np.mean(a)
        b = b - np.mean(b)

        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-6 or nb < 1e-6:
            continue

        c = float(np.dot(a, b) / (na * nb))  # coseno ∈ [-1, 1]
        if np.isfinite(c):
            corrs.append(c)

    if not corrs:
        return 0.5

    mean_corr = float(np.mean(corrs))      # [-1, 1]
    morph_stab = 0.5 * (mean_corr + 1.0)  # → [0, 1]
    morph_stab = float(np.clip(morph_stab, 0.0, 1.0))
    return morph_stab


def hjorth_params(x: np.ndarray):
    """Hjorth Activity, Mobility, Complexity."""
    x = np.asarray(x, dtype=np.float32).flatten()
    if x.size < 5:
        return 0.0, 0.0, 0.0

    dx = np.diff(x)
    ddx = np.diff(dx)

    var0 = float(np.var(x))
    var1 = float(np.var(dx))
    var2 = float(np.var(ddx))

    if var0 < 1e-12:
        return 0.0, 0.0, 0.0

    activity = var0
    mobility = np.sqrt(var1 / var0) if var0 > 0 else 0.0
    complexity = np.sqrt(var2 / var1) if var1 > 1e-12 else 0.0

    return activity, mobility, complexity


def tkeo(x: np.ndarray):
    """Teager-Kaiser Energy Operator: devuelve (mean, max)."""
    x = np.asarray(x, dtype=np.float32).flatten()
    if x.size < 3:
        return 0.0, 0.0
    tk = x[1:-1] ** 2 - x[:-2] * x[2:]
    return float(np.mean(tk)), float(np.max(tk))


def katz_fd(x: np.ndarray):
    """Katz fractal dimension."""
    x = np.asarray(x, dtype=np.float32).flatten()
    n = x.size
    if n < 3:
        return 0.0

    L = float(np.sum(np.abs(np.diff(x))))
    d = float(np.max(np.abs(x - x[0])))

    if d == 0.0 or L == 0.0:
        return 0.0

    return float(np.log10(n) / (np.log10(d) + np.log10(L / n)))


def _compute_rr_features(x: np.ndarray, fs: float):
    """
    RR simple a partir de picos:

    - rr_mean: media de intervalos RR (s)
    - rr_std : desviación estándar (s)
    - rr_pattern_score: CV reescalado a [0,1] (0=metrónomo, 1=muy irregular)
    """
    x = np.asarray(x, dtype=np.float32).flatten()
    fs = float(fs)

    if x.size < fs * 1.5:  # menos de ~1.5 s → poco fiable
        return 0.0, 0.0, 0.0

    # filtrado muy suave para estabilizar picos (opcional pero ayuda)
    try:
        b, a = scipy.signal.butter(2, [0.5/(fs/2), 40.0/(fs/2)], btype="band")
        xf = scipy.signal.filtfilt(b, a, x)
    except Exception:
        xf = x

    # buscar picos R aproximados
    # distancia mínima 200 ms → evitar dobles detecciones
    min_dist = int(0.2 * fs)
    peaks, _ = scipy.signal.find_peaks(xf, distance=min_dist)

    if peaks.size < 3:
        return 0.0, 0.0, 0.0

    rr = np.diff(peaks) / fs  # en segundos
    rr = rr[np.isfinite(rr)]
    if rr.size < 2:
        return 0.0, 0.0, 0.0

    rr_mean = float(np.mean(rr))
    rr_std = float(np.std(rr))

    # patrón: CV recortado y reescalado a [0,1]
    cv = rr_std / (rr_mean + 1e-6)
    cv = float(np.clip(cv, 0.0, 1.5))
    rr_pattern = cv / 1.5  # 0 = muy regular, 1 = muy irregular

    return rr_mean, rr_std, rr_pattern


# ---------------------------------------------------------
# 4) EXTRACTOR PRINCIPAL V7
# ---------------------------------------------------------

def compute_features_v7(x, fs: float):
    """
    Devuelve:
        feats: np.ndarray de shape (len(FEATURE_NAMES_V7),)
        debug: dict con métricas auxiliares

    Si hay error o la ventana es demasiado corta → (None, {}).
    """
    x = np.asarray(x, dtype=np.float32).flatten()
    if x.size < 100:
        return None, {}

    # -------------------------
    # A) BASE V6 (18 features)
    # -------------------------
    try:
        feats_v6, debug_v6 = compute_features_v6(x, fs)
    except Exception:
        return None, {}

    if feats_v6 is None or len(feats_v6) != 18:
        return None, {}

    debug = {}
    if isinstance(debug_v6, dict):
        debug.update(debug_v6)

    # -------------------------
    # B) FEATURES V7 EXTRA
    # -------------------------

    # 1) Morph stability
    morph_stab = _compute_morph_stability(x)

    # 2) Hjorth
    hj_act, hj_mob, hj_com = hjorth_params(x)

    # 3) TKEO
    tkeo_m, tkeo_M = tkeo(x)

    # 4) Katz FD
    kfd = katz_fd(x)

    # 5) RR features
    rr_mean, rr_std, rr_pattern = _compute_rr_features(x, fs)

    extra_feats = np.array([
        morph_stab,
        hj_act, hj_mob, hj_com,
        tkeo_m, tkeo_M,
        kfd,
        rr_mean, rr_std, rr_pattern
    ], dtype=np.float32)

    # -------------------------
    # C) CONCAT V6 + V7
    # -------------------------
    feats = np.concatenate([np.asarray(feats_v6, dtype=np.float32), extra_feats], axis=0)

    if feats.shape[0] != len(FEATURE_NAMES_V7):
        # algo descuadrado en versiones → mejor fallar duro
        return None, {}

    # debug extra
    debug.update({
        "morph_stability": morph_stab,
        "hjorth_activity": hj_act,
        "hjorth_mobility": hj_mob,
        "hjorth_complexity": hj_com,
        "tkeo_mean": tkeo_m,
        "tkeo_max": tkeo_M,
        "katz_fd": kfd,
        "rr_mean": rr_mean,
        "rr_std": rr_std,
        "rr_pattern_score": rr_pattern,
    })

    return feats.astype(np.float32), debug

# --- FUNCIÓN DESACTIVADA (STAND-BY / FUERA DE JUEGO) ---
if False:
    def compute_df_hz_robusto(ecg_window, fs):
        """
        Devuelve:
          - df_hz  : frecuencia dominante (Hz) robusta
          - df_conf: confianza [0.0–1.0] en esa df_hz
        """
        import numpy as np
        from scipy.signal import welch

        ecg = np.asarray(ecg_window, dtype=float)

        if ecg.size < int(0.5 * fs):
            return np.nan, 0.0

        f, Pxx = welch(
            ecg,
            fs=fs,
            window="hann",
            nperseg=min(len(ecg), int(2 * fs)),
            noverlap=int(0.5 * fs),
            detrend="constant",
            scaling="density",
        )

        mask_band = (f >= 0.5) & (f <= 20.0)
        if not np.any(mask_band) or np.all(Pxx[mask_band] <= 0):
            return np.nan, 0.0

        f_band = f[mask_band]
        P_band = Pxx[mask_band]

        f_welch = float(f_band[np.argmax(P_band)])

        sig = ecg - np.mean(ecg)
        acf = np.correlate(sig, sig, mode="full")
        acf = acf[len(acf)//2:]
        lags = np.arange(acf.size) / fs

        lag_mask = (lags >= 0.05) & (lags <= 2.0)
        if np.any(lag_mask):
            idx_max = np.argmax(acf[lag_mask])
            tau = float(lags[lag_mask][idx_max])
            f_acf = 1.0 / tau if tau > 0 else np.nan
        else:
            f_acf = np.nan

        if np.isfinite(f_acf) and abs(f_welch - f_acf) < 2.0:
            df_hz = 0.5 * (f_welch + f_acf)
            df_conf = 0.9
        elif np.isfinite(f_acf):
            df_hz = f_welch
            df_conf = 0.6
        else:
            df_hz = f_welch
            df_conf = 0.7

        return float(df_hz), float(df_conf)
# --- FIN FUNCIÓN DESACTIVADA ---