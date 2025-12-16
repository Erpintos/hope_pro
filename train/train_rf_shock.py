import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = Path("/Volumes/Crucial_X9/Proyecto/hope_pro/rf_shock_dataset")

X = joblib.load(BASE_DIR / "X_rf_shock.joblib")
y = joblib.load(BASE_DIR / "y_rf_shock.joblib")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    n_jobs=-1,
    class_weight="balanced",
    random_state=42,
)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_val)
y_proba = rf.predict_proba(X_val)[:, 1]

print(confusion_matrix(y_val, y_pred))
print(classification_report(y_val, y_pred, digits=3))

joblib.dump(rf, BASE_DIR / "rf_shock_model.joblib")