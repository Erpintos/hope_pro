#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Empaqueta RF V7 + ruta CNN en un solo joblib:
pintos_shock_v7_hybrid.joblib
"""

from __future__ import annotations
import sys
from pathlib import Path

import joblib
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RF_PATH = ROOT / "train" / "models" / "pintos_shock_v7_multibase_rf.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v6_cnn_raw.keras"
OUT_PATH = ROOT / "train" / "models" / "pintos_shock_v7_hybrid.joblib"


def main():
    print(f"📂 RF V7 : {RF_PATH}")
    print(f"📂 CNN   : {CNN_PATH}")
    print(f"💾 OUT   : {OUT_PATH}")

    rf_obj = joblib.load(RF_PATH)
    # permitir que RF_PATH tenga dict {"rf": modelo}
    if hasattr(rf_obj, "predict_proba"):
        rf = rf_obj
    elif isinstance(rf_obj, dict) and "rf" in rf_obj:
        rf = rf_obj["rf"]
    else:
        raise TypeError("❌ El RF cargado NO es un modelo sklearn válido.")

    # Solo comprobamos que la CNN carga; no la guardamos dentro
    _ = tf.keras.models.load_model(str(CNN_PATH))

    bundle = {
        "rf": rf,
        "cnn_path": str(CNN_PATH),
        "alpha": 0.7,
    }

    joblib.dump(bundle, OUT_PATH)
    print("✅ Modelo híbrido V7 guardado.")


if __name__ == "__main__":
    main()