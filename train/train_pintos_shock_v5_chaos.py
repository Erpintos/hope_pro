#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TRAIN PINTOS-SHOCK V4 MULTIBASE
-------------------------------
Entrena un único RandomForest V4 usando varias bases WFDB a la vez.

- Usa features matemáticas v4 (extract_shock_features_v4)
- Etiquetado por base:
      VFDB, CUDB -> SHOCK
      MITBIH, EDB, NSRDB, FANTASIA -> NO_SHOCK
- Normalización robusta por amplitud (evita falsos SHOCK en EDB)
- Guarda:
      train/models/pintos_shock_v4_multibase.joblib
      train/reports/train_summary_v4_multibase.json
"""

import json
from pathlib import Path
import numpy as np
import joblib
import wfdb

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

from dea_core.shock_features_v5_chaos import (
    extract_shock_features_v5_chaos as extract_feats
)

# ============================================================
# CONFIGURACIÓN MULTIBASE
# ============================================================

DB_CONFIG = {
    "MITBIH": {
        "path": "mitbih",
        "fs": 360.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": False,
        "all_no_shock": True,
    },
    "VFDB": {
        "path": "vfdb",
        "fs": 250.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": True,
        "all_no_shock": False,
    },
    "CUDB": {
        "path": "cudb",
        "fs": 250.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": True,
        "all_no_shock": False,
    },
    "EDB": {
        "path": "edb",
        "fs": 250.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": False,
        "all_no_shock": True,
    },
    "NSRDB": {
        "path": "nsrdb",
        "fs": 128.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": False,
        "all_no_shock": True,
    },
    "FANTASIA": {
        "path": "fantasia",
        "fs": 250.0,
        "win_sec": 8.0,
        "step_sec": 4.0,
        "all_shock": False,
        "all_no_shock": True,
    },
}


# ============================================================
# WRAPPER DE FEATURES (V4)
# ============================================================

def get_features(segment: np.ndarray, fs: float) -> np.ndarray:
    """Wrapper simple para permitir ampliaciones futuras."""
    return extract_shock_features_v4(segment, fs)


# ============================================================
# CARGA UNA BASE WFDB
# ============================================================

def load_one_database(name: str, cfg: dict):

    base_path = Path(cfg["path"])
    fs = float(cfg["fs"])
    win_samp = int(cfg["win_sec"] * fs)
    step_samp = int(cfg["step_sec"] * fs)

    records = sorted(base_path.glob("*.dat"))

    print(f"📂 Cargando base {name}")
    print(f"   Ruta   : {base_path}")
    print(f"   fs     : {fs}")
    print(f"   Ventana: {cfg['win_sec']}s, paso {cfg['step_sec']}s")

    X_list = []
    y_list = []

    for rec in records:
        rec_name = rec.stem

        try:
            record = wfdb.rdrecord(str(base_path / rec_name))
        except Exception as e:
            print(f"   ⚠️ Error leyendo {rec_name}: {e}")
            continue

        sig = record.p_signal[:, 0]

        # Normalización robusta por amplitud (clave para EDB)
        max_val = np.max(np.abs(sig))
        if max_val > 1e-6:
            sig = sig / max_val

        # Etiquetado por grupo (sin 'label' en DB_CONFIG)
        if cfg.get("all_shock", False):
            label = 1
        else:
            label = 0

        n_windows_rec = 0
        for start in range(0, len(sig) - win_samp, step_samp):
            seg = sig[start:start + win_samp]
            feats = get_features(seg, fs)
            X_list.append(feats)
            y_list.append(label)
            n_windows_rec += 1

        print(f"   → {rec_name}: "
              f"{'SHOCK' if label == 1 else 'NO_SHOCK'} "
              f"({n_windows_rec} ventanas)")

    X = np.vstack(X_list) if len(X_list) > 0 else np.zeros((0, 20))
    y = np.array(y_list, dtype=int)

    print(f"   ✅ Total ventanas {name}: {len(y)} "
          f"(shock={np.sum(y == 1)}, no_shock={np.sum(y == 0)})\n")

    return X, y


# ============================================================
# ENTRENAMIENTO MULTIBASE
# ============================================================

def train_pintos_shock_v4_multibase():

    print("🔍 Cargando datos de todas las bases...\n")

    all_X = []
    all_y = []
    per_db_stats = {}

    for name, cfg in DB_CONFIG.items():
        X_db, y_db = load_one_database(name, cfg)

        if len(y_db) == 0:
            continue

        all_X.append(X_db)
        all_y.append(y_db)

        per_db_stats[name] = {
            "n_windows": int(X_db.shape[0]),
            "n_shock": int(np.sum(y_db == 1)),
            "n_noshock": int(np.sum(y_db == 0)),
        }

    if not all_X:
        print("❌ No se cargaron datos de ninguna base.")
        return

    X = np.vstack(all_X)
    y = np.concatenate(all_y)

    print("📊 RESUMEN MULTIBASE")
    for db, st in per_db_stats.items():
        print(f"   {db}: ventanas={st['n_windows']}, "
              f"shock={st['n_shock']}, no_shock={st['n_noshock']}")

    print(f"\n   TOTAL: {X.shape[0]} ventanas, "
          f"shock={np.sum(y == 1)}, no_shock={np.sum(y == 0)}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("🧠 Entrenando RandomForest V4 MULTIBASE...")
    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=16,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    pred = clf.predict(X_te)

    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred)
    rec = recall_score(y_te, pred)
    prec = precision_score(y_te, pred)

    print("\n✅ MÉTRICAS MULTIBASE (TEST)")
    print(f"   ACC : {acc:.3f}")
    print(f"   F1  : {f1:.3f}")
    print(f"   REC : {rec:.3f}")
    print(f"   PREC: {prec:.3f}")

    models_dir = Path("train/models")
    reports_dir = Path("train/reports")
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    out_model = models_dir / "pintos_shock_v5_chaos_multibase.joblib"
    joblib.dump(clf, out_model)

    out_summary = reports_dir / "train_summary_v4_multibase.json"
    with open(out_summary, "w") as f:
        json.dump({
            "acc": acc,
            "f1": f1,
            "recall": rec,
            "precision": prec,
            "total_windows": int(X.shape[0]),
            "per_db": per_db_stats
        }, f, indent=2)

    print("\n💾 Modelo guardado en:")
    print(f"   {out_model}")
    print("\n📄 Resumen guardado en:")
    print(f"   {out_summary}")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    train_pintos_shock_v4_multibase()