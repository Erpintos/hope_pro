import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, recall_score

BASE_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/train/rf_shock_dataset")

X_path = BASE_DIR / "X_rf_shock.joblib"
y_path = BASE_DIR / "y_rf_shock.joblib"

X = joblib.load(X_path)
y = joblib.load(y_path)

print("Dataset cargado:")
print("X:", X.shape)
print("y:", y.shape)

n_shock = int(np.sum(y == 1))
n_neg   = int(np.sum(y == 0))
print(f"Antes -> SHOCK: {n_shock} | NO_SHOCK difícil: {n_neg}")

if n_shock == 0 or n_neg == 0:
    raise RuntimeError("FATAL: Necesitas SHOCK y NO_SHOCK en el dataset")

# =========================
# BALANCE 70 / 30
# =========================
idx_shock = np.where(y == 1)[0]
idx_neg   = np.where(y == 0)[0]

rng = np.random.default_rng(42)

total_base = min(n_shock / 0.7, n_neg / 0.3)

n_shock_sel = int(total_base * 0.7)
n_neg_sel   = int(total_base * 0.3)

n_shock_sel = min(n_shock_sel, n_shock)
n_neg_sel   = min(n_neg_sel, n_neg)

sel_shock = rng.choice(idx_shock, size=n_shock_sel, replace=False)
sel_neg   = rng.choice(idx_neg,   size=n_neg_sel,   replace=False)

idx_sel = np.concatenate([sel_shock, sel_neg])
rng.shuffle(idx_sel)

X_sel = X[idx_sel]
y_sel = y[idx_sel]

print(f"Usados -> SHOCK: {np.sum(y_sel==1)} | NO_SHOCK: {np.sum(y_sel==0)}")

X_train, X_test, y_train, y_test = train_test_split(
    X_sel, y_sel, test_size=0.2, random_state=42, stratify=y_sel
)

rf = RandomForestClassifier(
    n_estimators=600,
    max_depth=None,
    n_jobs=-1,
    random_state=42
)

print("Entrenando RF 70/30...")
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("\nMATRIZ DE CONFUSIÓN:")
print(confusion_matrix(y_test, y_pred))

print("\nINFORME:")
print(classification_report(y_test, y_pred, digits=4))

recall_shock = recall_score(y_test, y_pred, pos_label=1)
print(f"\nRECALL SHOCK = {recall_shock:.6f}")

out = BASE_DIR / "rf_shock_model_70_30.joblib"
joblib.dump(rf, out)

print(f"\n✅ Modelo 70/30 guardado en: {out}")