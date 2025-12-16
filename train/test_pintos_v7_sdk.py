#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Smoke test Pintos_V7 SDK sobre MITBIH/200.

Objetivo:
- Comprobar que el SDK carga bien RF + CNN.
- Pasar UNA ventana de 8 s y ver la decisión.
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import wfdb

# --- Ajustar ROOT para que encuentre dea_core ---
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dea_core.engine_v7 import PintosSDK  # <-- SDK oficial


def load_window_mitdb_200(fs_target: float = 250.0, win_sec: float = 8.0):
    """Carga MITDB/200, canal 0, devuelve una ventana de win_sec resampleada a fs_target."""
    rec_path = ROOT / "data" / "physionet" / "mitdb" / "200"
    sig, meta = wfdb.rdsamp(str(rec_path), channels=[0])
    fs_orig = float(meta["fs"])
    sig = sig[:, 0].astype(np.float32)

    # Resample si hace falta
    if abs(fs_orig - fs_target) > 1.0:
        import scipy.signal
        new_len = int(len(sig) * fs_target / fs_orig)
        sig = scipy.signal.resample(sig, new_len)

    win_samples = int(win_sec * fs_target)
    if len(sig) < win_samples:
        raise ValueError("La señal es más corta que la ventana pedida.")

    # Usamos los primeros 8 s solo para smoke test
    return sig[:win_samples]


def main():
    print("🚀 Smoke test Pintos_V7 SDK (MITBIH/200, 8 s)")

    # 1) Instanciar SDK (usa rutas por defecto: train/models)
    sdk = PintosSDK(debug=False)

    # 2) Cargar ventana de prueba
    fs = 250.0
    win = load_window_mitdb_200(fs_target=fs, win_sec=8.0)

    # 3) Analizar (suponemos que esta ventana termina en t=8.0 s)
    out = sdk.analyze(win, t_now=8.0)

    # 4) Salida compacta (sin paja)
    print("\n📊 Resultado V7 (MITBIH/200, primera ventana 8 s):")
    print(f"  decision : {out.get('decision')}")
    print(f"  ratio    : {out.get('ratio'):.3f}")
    print(f"  debt     : {out.get('debt'):.3f}")
    print(f"  p_rf     : {out.get('p_rf'):.3f}")
    print(f"  p_cnn    : {out.get('p_cnn'):.3f}")
    print(f"  p_ens    : {out.get('p_ens'):.3f}")


if __name__ == "__main__":
    main()