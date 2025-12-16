import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

CSV_PATH = "pintos_incartdb_from_7pro.csv"
MODEL_PATH = "pintos_incartdb_from_7pro.joblib"


def main():
    print(f"📂 Cargando dataset desde {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)

    # Columnas que NO son features
    drop_cols = ["record", "sample", "fs", "label"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values
    y = df["label"].values

    print(f"🧮 Nº muestras: {len(df)}, features: {len(feature_cols)}")
    print("Features:", feature_cols)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )

    print("🚀 Entrenando RandomForest (Pintos INCART) ...")
    clf.fit(X_train, y_train)

    print("\n📊 Evaluación en test:")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=3))

    joblib.dump(clf, MODEL_PATH)
    print(f"\n💾 Modelo guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()