import joblib
import tensorflow as tf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Rutas REALES de tu proyecto
RF_PATH = ROOT / "train" / "models" / "pintos_shock_v6_multibase_rf.joblib"
CNN_PATH = ROOT / "train" / "models" / "pintos_shock_v6_cnn_raw.keras"
OUT_PATH = ROOT / "train" / "models" / "pintos_shock_v7_hybrid.joblib"

ALPHA = 0.7  # peso RF

def main():
    print("📂 Cargando RF...")
    rf = joblib.load(RF_PATH)

    # Seguridad: rf debe tener predict_proba
    if not hasattr(rf, "predict_proba"):
        raise TypeError("❌ RF cargado no tiene predict_proba. Archivo corrupto.")

    print("📂 Cargando CNN (solo para verificar)...")
    cnn = tf.keras.models.load_model(CNN_PATH)

    print("💾 Guardando híbrido V7...")
    bundle = {
        "rf": rf,
        "cnn_path": str(CNN_PATH),
        "alpha": ALPHA,
        "version": "v7"
    }

    joblib.dump(bundle, OUT_PATH, compress=3)
    print(f"✅ Híbrido V7 guardado en:\n   {OUT_PATH}")

if __name__ == "__main__":
    main()