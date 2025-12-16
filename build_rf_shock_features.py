import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# IMPORTA TU EXTRACTOR V7 (28 FEATURES)
# Ajusta el import a dónde tengas el archivo extractor_features_v7.py
# Si está en /train, esto funciona:
from extractor_features_v7 import compute_features_v7, FEATURE_NAMES_V7

BASE_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset")

X_windows_path = BASE_DIR / "X_windows.npy"
y_labels_path = BASE_DIR / "y_labels.npy"

assert X_windows_path.exists(), "No existe X_windows.npy"
assert y_labels_path.exists(), "No existe y_labels.npy"

X_win = np.load(X_windows_path)   # shape: (N, L)
y = np.load(y_labels_path)        # shape: (N,)

print("Ventanas cargadas:", X_win.shape, "Etiquetas:", y.shape)

# Asumimos que todas las ventanas están a 250 Hz (como tu engine).
FS = 250.0

X_feats_list = []
y_feats_list = []

n_total = X_win.shape[0]
for i, w in enumerate(X_win):
    feats, debug = compute_features_v7(w, FS)
    if feats is None:
        # ventana demasiado corta o fallo → la descartamos
        continue
    X_feats_list.append(feats)
    y_feats_list.append(y[i])

    if (i + 1) % 1000 == 0:
        print(f"Procesadas {i+1}/{n_total} ventanas...")

X_feats = np.vstack(X_feats_list)
y_final = np.array(y_feats_list, dtype=np.int8)

print("Features generadas:", X_feats.shape)
print("Etiquetas finales:", y_final.shape)
print("Nº de features por ventana:", X_feats.shape[1])
print("Debe ser 28  -> len(FEATURE_NAMES_V7) =", len(FEATURE_NAMES_V7))

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_feats)

joblib.dump(X_scaled, BASE_DIR / "X_rf_shock.joblib")
joblib.dump(y_final, BASE_DIR / "y_rf_shock.joblib")
joblib.dump(scaler, BASE_DIR / "scaler_rf_shock.joblib")

print("✅ Features RF_SHOCK V7 guardadas.")