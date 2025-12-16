#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TRAIN PINTOS-SHOCK V4
---------------------
Entrenamiento del clasificador Shock/No-Shock para el motor PINTOS-DEA V4.

Incluye:
  - Features matemáticos (energía, entropía, espectro, morfología).
  - Persistencia y normalización estándar.
  - Hook para futura CNN (no se usa aún).
  - Preparación para fusión multimodal.

Salida:
  train/models/pintos_shock_v4.joblib
  train/reports/train_summary_v4.json
"""

import json
import numpy as np
import joblib
import wfdb
from pathlib import Path

from scipy.signal import welch
from scipy.stats import entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from dea_core.shock_features_v4 import extract_shock_features_v4


# ============================================================
#   FEATURE EXTRACTION V4
# ============================================================

def extract_features_v4(segment, fs):
    """
    Extrae features matemáticos robustos V4 para shock/no-shock.

    - Usa el bloque clásico de shock_features_v4 (núcleo histórico).
    - Añade un bloque de 10 features extra (energía, espectro, morfología).
    - Devuelve un vector 20D (10 + 10).
    """

    seg = np.asarray(segment, dtype=float)
    if seg.size < 10:
        # Vector nulo con tamaño esperado (20) para no romper el modelo
        return np.zeros(20, dtype=float)

    # --- Normalización de amplitud ---
    seg_norm = seg / (np.max(np.abs(seg)) + 1e-9)

    # --- ENERGÍA TOTAL ---
    energy = np.sum(seg_norm**2)

    # --- ENTROPÍA ESPECTRAL ---
    f, Pxx = welch(seg_norm, fs=fs, nperseg=min(1024, len(seg_norm)))
    Pxx_norm = Pxx / (np.sum(Pxx) + 1e-9)
    spec_entropy = entropy(Pxx_norm)

    # --- DENSIDAD ESPECTRAL POR BANDAS ---
    def band_power(bmin, bmax):
        m = (f >= bmin) & (f <= bmax)
        if not np.any(m):
            return 0.0
        return float(np.sum(Pxx[m]))

    p_vf = band_power(3.0, 9.0)
    p_vt = band_power(2.0, 4.0)
    p_low = band_power(0.5, 2.0)
    p_hi = band_power(10.0, 20.0)
    total = p_vf + p_vt + p_low + p_hi + 1e-9

    vf_ratio = p_vf / total
    vt_ratio = p_vt / total
    low_ratio = p_low / total
    hi_ratio = p_hi / total

    # --- MORFOLOGÍA BÁSICA ---
    amp_pp = np.ptp(seg_norm)              # amplitud pico-pico normalizada
    var_seg = np.var(seg_norm)             # varianza del segmento
    mean_abs = np.mean(np.abs(seg_norm))   # valor medio absoluto

    # Derivada como proxy de "slope"
    d1 = np.diff(seg_norm)
    slope_mean = np.mean(np.abs(d1))       # pendiente media (magnitud)

    # --- FEATURES CLÁSICOS DEL NÚCLEO V4 ---
    core_feats = extract_shock_features_v4(seg, fs)  # vector base (ej. 10D)

    # --- BLOQUE EXTRA V4 (10 features) ---
    extra_feats = np.array(
        [
            energy,
            spec_entropy,
            vf_ratio,
            vt_ratio,
            low_ratio,
            hi_ratio,
            amp_pp,
            var_seg,
            mean_abs,
            slope_mean,
        ],
        dtype=float,
    )

    # Concatenar: núcleo histórico + bloque extra
    feats = np.concatenate([core_feats, extra_feats])

    return feats


# ============================================================
#   CARGA BASES WFDB
# ============================================================

def load_database(db_path, fs, win_sec=8.0, step_sec=4.0):
    """
    Recorre una base WFDB (ej. MITBIH) y genera:
      - X: matriz de ventanas (n_ventanas x n_features)
      - y: vector de etiquetas shock/no-shock por ventana

    Etiquetado simple:
      shock = 1 si en el registro aparece alguna anotación VF/VFL/VT,
      shock = 0 en caso contrario.
    """

    db_path = Path(db_path)
    records = sorted(db_path.glob("*.dat"))

    X, y = [], []

    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)

    for rec in records:
        base = rec.stem
        try:
            record = wfdb.rdrecord(str(db_path / base))
            ann = wfdb.rdann(str(db_path / base), "atr")
        except Exception:
            # Si un registro falla, lo saltamos
            continue

        sig = record.p_signal[:, 0]
        ann_symbols = ann.symbol

        # Etiqueta shock/no-shock por anotación global del registro
        shock = 1 if any(s in ["VF", "VFL", "VT"] for s in ann_symbols) else 0

        # Ventanas deslizantes
        for start in range(0, len(sig) - win_samp, step_samp):
            seg = sig[start:start + win_samp]
            feats = extract_features_v4(seg, fs)
            X.append(feats)
            y.append(shock)

    return np.array(X, dtype=float), np.array(y, dtype=int)


# ============================================================
#   ENTRENAMIENTO RF V4
# ============================================================

def train_pintos_shock_v4(db_path, fs):
    print("🔍 Cargando datos...")
    X, y = load_database(db_path, fs)

    print(f"Total ventanas: {len(X)}")
    if len(X) == 0:
        print("❌ No hay datos.")
        return

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("🧠 Entrenando RandomForest V4...")
    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=14,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    clf.fit(X_tr, y_tr)

    # Evaluación
    pred = clf.predict(X_te)
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, zero_division=0)
    rec = recall_score(y_te, pred, zero_division=0)
    prec = precision_score(y_te, pred, zero_division=0)

    print(f"ACC: {acc:.3f}  F1: {f1:.3f}  REC: {rec:.3f}  PREC: {prec:.3f}")

    # Guardado
    models_dir = Path("train/models")
    models_dir.mkdir(parents=True, exist_ok=True)

    out_model = models_dir / "pintos_shock_v4.joblib"
    joblib.dump(clf, out_model)

    reports_dir = Path("train/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "acc": float(acc),
        "f1": float(f1),
        "recall": float(rec),
        "precision": float(prec),
        "n_windows": int(len(X)),
        "fs": float(fs),
        "db_path": str(db_path),
    }

    with open(reports_dir / "train_summary_v4.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n💾 Modelo guardado en:")
    print(f"   {out_model}")
    print("\n📄 Resumen guardado en:")
    print(f"   {reports_dir / 'train_summary_v4.json'}")


# ============================================================
#   MAIN
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", type=str, required=True)
    parser.add_argument("--fs", type=float, required=True)
    args = parser.parse_args()

    train_pintos_shock_v4(args.db_path, args.fs)