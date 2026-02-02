from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CNN_MODEL_PATH = ROOT / "train" / "models" / "pintos_shock_v10_cnn_mix_60_40.keras"
RF_MODEL_PATH  = ROOT / "train" / "rf_shock_dataset" / "rf_shock_model_70_30.joblib"
SCALER_PATH    = ROOT / "train" / "rf_shock_dataset" / "scaler_rf_shock.joblib"

PHYSIONET_DIR  = ROOT / "data" / "physionet"
