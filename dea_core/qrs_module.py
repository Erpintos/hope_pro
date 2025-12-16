import numpy as np
import pandas as pd

from player_7pro import (
    detect_r_peaks_neurokit_pro,
    detect_r_peaks_hamilton_pro,
    detect_r_peaks_pantompkins_pro,
    detect_r_peaks_christov_pro,
    detect_r_peaks_elgendi_pro,
    detect_r_peaks_engzee_pro,
    detect_r_peaks_gqrs_pro,
)


def _run_7pro(signal: np.ndarray, fs: float) -> dict:
    """
    Corre tus 7 detectores PRO y devuelve dict {nombre: array_de_picos}.
    """
    return {
        "neurokit": detect_r_peaks_neurokit_pro(signal, fs),
        "hamilton": detect_r_peaks_hamilton_pro(signal, fs),
        "pantom": detect_r_peaks_pantompkins_pro(signal, fs),
        "christov": detect_r_peaks_christov_pro(signal, fs),
        "elgendi": detect_r_peaks_elgendi_pro(signal, fs),
        "engzee": detect_r_peaks_engzee_pro(signal, fs),
        "gqrs": detect_r_peaks_gqrs_pro(signal, fs),
    }


def detect_qrs_pintos(signal: np.ndarray, fs: float, model, thr: float = 0.5564) -> np.ndarray:
    """
    QRS PINTOS en tiempo real:
    - Usa 7 PRO para generar candidatos.
    - Usa EXACTAMENTE las mismas 8 features que en training:
        idx + 7 detectores binarios.
    """
    signal = np.asarray(signal, dtype=float)
    detectors = _run_7pro(signal, fs)

    # Unión de todos los candidatos
    all_candidates = sorted(set(np.concatenate(list(detectors.values()))))
    if len(all_candidates) == 0:
        return np.array([], dtype=int)

    rows = []
    for idx in all_candidates:
        row = {"idx": idx}     # 👈 esta columna también era feature en training
        for name, peaks in detectors.items():
            row[name] = 1 if idx in peaks else 0
        rows.append(row)

    df = pd.DataFrame(rows)

    # Orden explícito de columnas de features (8):
    feature_cols = [
        "idx",
        "neurokit",
        "hamilton",
        "pantom",
        "christov",
        "elgendi",
        "engzee",
        "gqrs",
    ]

    X = df[feature_cols]
    proba = model.predict_proba(X)[:, 1]

    mask = proba >= thr
    r_peaks = df.loc[mask, "idx"].to_numpy(dtype=int)

    return r_peaks