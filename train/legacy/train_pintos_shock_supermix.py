#!/usr/bin/env python3
import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    confusion_matrix, roc_curve
)

ROOT = Path(__file__).resolve().parent

FILES = [
    "shock_windows_mitbih.csv",
    "shock_windows_incart.csv",
    "shock_windows_fantasia.csv",
    "shock_windows_nsrdb.csv",
    "shock_windows_vfdb.csv",
    "shock_windows_cudb.csv",
]

OUT_MODEL = ROOT / "pintos_shock_supermix_rf.joblib"
OUT_METRICS = ROOT / "metrics_SHOCK_SUPERMIX.json"

def main():
    print("📂 Cargando TODAS las ventanas (supermix)...")
    dfs = []
    for f in FILES:
        p = ROOT/f
        if p.exists():
            print("→", f)
            df = pd.read_csv(p)
            dfs.append(df)
        else:
            print("⚠️ Falta", f)

    if not dfs:
        print("❌ No hay datos")
        return

    df = pd.concat(dfs, ignore_index=True)

    drop = {"db","record","start_sec","end_sec","shock"}
    features = [c for c in df.columns if c not in drop]

    X = df[features].fillna(0.0).to_numpy(float)
    y = df["shock"].astype(int).to_numpy()

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    clf.fit(Xtr, ytr)

    yp = clf.predict_proba(Xte)[:,1]

    auc = roc_auc_score(yte, yp)

    # buscar threshold óptimo
    fpr,tpr,thr = roc_curve(yte, yp)
    best_f1=-1; best_thr=0.5
    for t in thr:
        pred=(yp>=t).astype(int)
        f1=f1_score(yte,pred)
        if f1>best_f1:
            best_f1=f1; best_thr=t

    print("\n=== SHOCK SUPERMIX REPORT ===")
    print("AUC:", auc)
    print("Best thr:", best_thr)
    print("Best F1:", best_f1)
    print(classification_report(yte,(yp>=best_thr).astype(int)))
    print(confusion_matrix(yte,(yp>=best_thr).astype(int)))

    clf.threshold_ = float(best_thr)
    joblib.dump(clf, OUT_MODEL)
    print("💾 Modelo guardado en", OUT_MODEL)

    with open(OUT_METRICS,"w") as f:
        json.dump({
            "AUC":float(auc),
            "best_thr":float(best_thr),
            "best_f1":float(best_f1),
            "features":features,
            "n_samples":int(len(df))
        }, f, indent=2)

if __name__ == "__main__":
    main()