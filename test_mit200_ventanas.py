#!/usr/bin/env python3
"""
test_mit200_ventanas.py

Genera un CSV con todas las ventanas del registro MIT-BIH 200,
para inspeccionar p_rf, p_cnn, p_rf_corr, p_cnn_corr, p_ens, ratio, deuda, decision.

Pasos a adaptar:
- Rellenar predict_rf_window(...)
- Rellenar predict_cnn_window(...)
- Adaptar la llamada a engine.update(...) a tu interfaz real.
"""

import wfdb
import numpy as np
import pandas as pd
from pathlib import Path


# ==========================
# CONFIGURACIÓN BÁSICA
# ==========================

DB_NAME = "mitdb"          # Base de datos en PhysioNet
RECORD_NAME = "200"        # Solo vamos a probar este
LEAD_INDEX = 0             # Canal a usar (Lead II típico)
WIN_SEC = 2.0              # Duración ventana en segundos
STEP_SEC = 2.0             # Paso entre ventanas (2s = sin solape)
OUTPUT_CSV = f"mitdb_{RECORD_NAME}_ventanas.csv"


# ==========================
# PLACEHOLDERS / TO-DO
# ==========================

class DummyEngine:
    """
    EJEMPLO de engine con interfaz recomendada.

    Sustituye esto por tu engine real:
    from tu_modulo import HopeEngine
    engine = HopeEngine(...)
    """

    def __init__(self):
        # Ejemplo de estados internos
        self.ratio = 0.0
        self.debt = 0.0

        # Para logging de frenada
        self.p_rf_corr = None
        self.p_cnn_corr = None
        self.p_ens = None

    def update(self, p_rf: float, p_cnn: float):
        """
        Ejemplo mínimo con frenada γ = 0.5.
        Sustituye por tu lógica real (ratio, deuda, umbrales).

        Debe devolver (p_ens, ratio, deuda, decision)
        y dejar p_rf_corr / p_cnn_corr en self.* para log.
        """

        # ----- FRENADA ÚNICA -----
        p_hi = max(p_rf, p_cnn)
        p_lo = min(p_rf, p_cnn)
        gap = p_hi - p_lo

        gamma_freno = 0.5

        # Condición de discrepancia fuerte
        if (gap >= 0.50) and (p_hi >= 0.80) and (p_lo <= 0.40):
            p_hi_corr = p_lo + gamma_freno * (p_hi - p_lo)
        else:
            p_hi_corr = p_hi  # sin frenada

        # Asignar correlaciones a RF / CNN
        if p_rf >= p_cnn:
            p_rf_corr = p_hi_corr
            p_cnn_corr = p_lo
        else:
            p_cnn_corr = p_hi_corr
            p_rf_corr = p_lo

        # Mezcla 70/30
        p_ens = 0.7 * p_rf_corr + 0.3 * p_cnn_corr

        # Ejemplo tonto de ratio/deuda/decision (SUSTITUYE por tu motor real)
        alpha = 0.9
        self.ratio = alpha * self.ratio + (1 - alpha) * p_ens
        self.debt = max(0.0, self.debt + (p_ens - 0.35))

        decision = int(self.ratio >= 0.35 and self.debt >= 0.0)

        # Guardar para logging
        self.p_rf_corr = p_rf_corr
        self.p_cnn_corr = p_cnn_corr
        self.p_ens = p_ens

        return p_ens, self.ratio, self.debt, decision


# 👉 AQUÍ sustituye DummyEngine() por tu engine real
engine = DummyEngine()


def predict_rf_window(window: np.ndarray, fs: float) -> float:
    """
    TODO: sustituye esto por la llamada real a tu RF.

    - `window`: señal cruda de la ventana (numpy 1D)
    - `fs`: frecuencia de muestreo

    Debe devolver una probabilidad en [0,1].
    """
    # EJEMPLO: valor fijo solo para que el script corra.
    # Sustituye por:
    #   features = extraer_features(window, fs)
    #   p = rf_model.predict_proba(features.reshape(1,-1))[0,1]
    return 0.5


def predict_cnn_window(window: np.ndarray, fs: float) -> float:
    """
    TODO: sustituye esto por la llamada real a tu CNN.

    Debe devolver una probabilidad en [0,1].
    """
    # EJEMPLO: valor fijo solo para que el script corra.
    # Sustituye por:
    #   x = preparar_input_cnn(window, fs)  # reshape (1, canales, muestras) o similar
    #   p = cnn_model.predict(x)[0,0]
    return 0.5


# ==========================
# LÓGICA PRINCIPAL
# ==========================

def load_mitdb_record(record_name: str, db_name: str = DB_NAME, lead_index: int = LEAD_INDEX):
    """
    Carga un registro MITDB desde PhysioNet (o disco si ya está).
    """
    rec = wfdb.rdrecord(record_name, pn_dir=db_name)
    fs = rec.fs
    signal = rec.p_signal[:, lead_index]
    return signal, fs


def generate_windows(signal: np.ndarray, fs: float, win_sec: float, step_sec: float):
    """
    Genera ventanas [start, end) de longitud win_sec, separadas step_sec.
    Devuelve tuplas (idx_ventana, window, start_sample, end_sample).
    """
    win = int(fs * win_sec)
    step = int(fs * step_sec)
    n = len(signal)

    idx = 0
    for start in range(0, n - win + 1, step):
        end = start + win
        window = signal[start:end]
        yield idx, window, start, end
        idx += 1


def main():
    print(f"Cargando registro {RECORD_NAME} de {DB_NAME}...")
    signal, fs = load_mitdb_record(RECORD_NAME)

    print(f"Señal cargada: {len(signal)} muestras, fs = {fs} Hz")
    print(f"Ventana: {WIN_SEC}s, paso: {STEP_SEC}s")

    rows = []

    for idx, window, start, end in generate_windows(signal, fs, WIN_SEC, STEP_SEC):
        # 1) Prob RF y CNN
        p_rf = predict_rf_window(window, fs)
        p_cnn = predict_cnn_window(window, fs)

        # 2) Pasar por el engine (con frenada dentro del update)
        p_ens, ratio, debt, decision = engine.update(p_rf, p_cnn)

        # 3) Recuperar p_rf_corr / p_cnn_corr / p_ens desde el engine
        p_rf_corr = engine.p_rf_corr
        p_cnn_corr = engine.p_cnn_corr
        p_ens_corr = engine.p_ens

        rows.append({
            "ventana": idx,
            "start_sample": start,
            "end_sample": end,
            "p_rf": p_rf,
            "p_cnn": p_cnn,
            "p_rf_corr": p_rf_corr,
            "p_cnn_corr": p_cnn_corr,
            "p_ens": p_ens_corr,
            "ratio": ratio,
            "deuda": debt,
            "decision": decision,
        })

    df = pd.DataFrame(rows)
    out_path = Path(OUTPUT_CSV)
    df.to_csv(out_path, index=False)
    print(f"\nGuardado CSV con {len(df)} ventanas en: {out_path.resolve()}")


if __name__ == "__main__":
    main()