import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# RUTAS (CORREGIDAS)
# =========================
BASE_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset")
X_path = BASE_DIR / "X_rf_shock.joblib"
y_path = BASE_DIR / "y_rf_shock.joblib"
OUT_MODEL = BASE_DIR / "rf_shock_model_90_10.joblib"

# =========================
# CARGA DE DATOS
# =========================
X = joblib.load(X_path)   # shape: (N, n_features)
y = joblib.load(y_path)   # 1 = SHOCK, 0 = CASI-SHOCK

idx_shock = np.where(y == 1)[0]
idx_noshock = np.where(y == 0)[0]

n_shock = len(idx_shock)
n_noshock = len(idx_noshock)

print(f"Antes de balancear -> SHOCK: {n_shock} | CASI-SHOCK: {n_noshock}")

# =========================
# BALANCE 90 / 10
# =========================
target_noshock = int(n_shock * 0.11)   # ~10%
target_noshock = min(target_noshock, n_noshock)

idx_noshock_sel = np.random.choice(idx_noshock, size=target_noshock, replace=False)
idx_final = np.concatenate([idx_shock, idx_noshock_sel])

np.random.shuffle(idx_final)

X_final = X[idx_final]
y_final = y[idx_final]

print("Después de balancear:")
print("  SHOCK:", np.sum(y_final == 1))
print("  CASI-SHOCK:", np.sum(y_final == 0))

# =========================
# SPLIT
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    X_final,
    y_final,
    test_size=0.2,
    stratify=y_final,
    random_state=42
)

# =========================
# RF SHOCK 90/10
# =========================
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=1,
    n_jobs=-1,
    random_state=42,
    class_weight={0: 3.0, 1: 1.0}
)

print("Entrenando RF_SHOCK 90/10...")
rf.fit(X_train, y_train)

# =========================
# EVALUACIÓN
# =========================
y_pred = rf.predict(X_val)
cm = confusion_matrix(y_val, y_pred)

print("\nMATRIZ DE CONFUSIÓN:")
print(cm)

print("\nINFORME DE CLASIFICACIÓN:")
print(classification_report(y_val, y_pred, digits=4))

tp = np.sum((y_val == 1) & (y_pred == 1))
fn = np.sum((y_val == 1) & (y_pred == 0))
recall_shock = tp / (tp + fn + 1e-9)

print(f"\nRECALL SHOCK = {recall_shock:.6f}")

# =========================
# GUARDADO
# =========================
joblib.dump(rf, OUT_MODEL)
print(f"\n✅ Modelo guardado en: {OUT_MODEL}")