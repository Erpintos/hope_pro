import pandas as pd
import joblib
import numpy as np

CSV_IN = "pintos_mitbih_from_7pro_with_wqrs.csv"
CSV_OUT = "pintos_mitbih_with_pintos.csv"
MODEL = "pintos_mitbih_rf_from_7pro.joblib"
THR = 0.5564   # tu threshold óptimo


def main():
    df = pd.read_csv(CSV_IN)
    model = joblib.load(MODEL)

    # Columnas que NO son features
    drop_cols = ["y", "record"]
    if "db" in df.columns:
        drop_cols.append("db")
    if "wqrs" in df.columns:
        drop_cols.append("wqrs")   # <-- clave: NO usar wqrs como feature

    feature_cols = [c for c in df.columns if c not in drop_cols]

    print("Features usadas para PINTOS:", feature_cols)

    X = df[feature_cols]  # pasamos DataFrame con nombres
    proba = model.predict_proba(X)[:, 1]

    df["PINTOS"] = (proba >= THR).astype(int)

    df.to_csv(CSV_OUT, index=False)
    print("CSV generado:", CSV_OUT)


if __name__ == "__main__":
    main()