#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SCAN ENSEMBLE V6
----------------
Fusiona RF V6 + CNN V6 sobre un subset equilibrado de ventanas
y escanea thresholds para el ensemble:

    p_ens = alpha * p_rf + (1 - alpha) * p_cnn

Requisitos:
- CSV global con columnas: db, record, start_sec, end_sec, shock, y las 18 features V6.
- Modelo RF entrenado sobre esas 18 features.
- Modelo CNN entrenado sobre ventanas crudas de 8 s @ 250 Hz (2000 muestras).
- Bases PhysioNet descargadas en data/physionet/...
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import wfdb
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, roc_auc_score


# -----------------------------
# CONFIG GLOBAL
# -----------------------------

FS_TARGET = 250.0
WIN_SEC = 8.0
WIN_SAMPLES = int(FS_TARGET * WIN_SEC)

# Ruta raíz de PhysioNet (ajústala si la tienes en otro sitio)
DB_ROOT = Path("data/physionet")

DB_MAP = {
    "MITBIH": "mitdb",
    "VFDB": "vfdb",
    "AFDB": "afdb",
    "LTAFDB": "ltafdb",
    "SDDB": "sddb",
    "NSRDB": "nsrdb",
}

# Features V6 (las mismas que usaste para entrenar el RF)
FEATURES_V6 = [
    "acf_max",
    "acf_decay",
    "sdnn",
    "rmssd",
    "sampen",
    "lzc",
    "spec_energy_fv",
    "spec_bw",
    "amsa",
    "spec_ent",
    "org_idx",
    "slope_mean",
    "amp_std",
    "acc_rms",
    "phase_area",
    "flow_proxy",
    "energy",
    "zcr",
]


@dataclass
class EnsembleConfig:
    alpha: float = 0.7        # peso RF en el ensemble
    n_samples: int = 40000    # nº total de ventanas a usar (balanceadas 50/50)


# -----------------------------
# HELPERS
# -----------------------------

def load_ecg_segment(db: str, record: str, start_sec: float, end_sec: float,
                    fs: float = FS_TARGET) -> np.ndarray | None:
    """
    Carga robusta de un segmento de ECG (canal 0) entre start_sec y end_sec.

    Devuelve:
        np.ndarray (N,) float32 con la señal, o None si falla algo.
    """
    try:
        folder = DB_MAP.get(db, db.lower())
        rec_str = str(record)

        # Limpiar posibles prefijos tipo "1.0.0/04015"
        rec_clean = rec_str.replace("1.0.0/", "")
        if "/" in rec_clean:
            rec_clean = rec_clean.split("/")[-1]

        # Ruta base: data/physionet/<folder>/<record>
        path = DB_ROOT / folder / rec_clean

        # Si no existe .hea, probar subcarpeta 1.0.0
        if not path.with_suffix(".hea").exists():
            path = DB_ROOT / folder / "1.0.0" / rec_clean
            if not path.with_suffix(".hea").exists():
                # No está el registro
                return None

        samp_from = int(start_sec * fs)
        samp_to = int(end_sec * fs)

        sig, _ = wfdb.rdsamp(str(path), sampfrom=samp_from, sampto=samp_to, channels=[0])
        return sig[:, 0].astype(np.float32)

    except Exception:
        return None


def build_raw_and_features(df: pd.DataFrame):
    """
    A partir de un DataFrame con columnas:
       db, record, start_sec, end_sec, shock, FEATURES_V6
    construye:
       X_raw  -> (N, 2000, 1) señal cruda para CNN
       X_feat -> (N, 18)      features para RF
       y      -> (N,)         etiquetas 0/1
    Solo se quedan las filas para las que se puede cargar correctamente la señal
    cruda con longitud exacta WIN_SAMPLES.
    """
    X_raw_list = []
    X_feat_list = []
    y_list = []

    print(f"🧱 Construyendo X_raw + X_feat desde {len(df)} ventanas...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        db = str(row["db"])
        record = row["record"]
        start_sec = float(row["start_sec"])
        end_sec = float(row["end_sec"])

        sig = load_ecg_segment(db, record, start_sec, end_sec, FS_TARGET)
        if sig is None:
            continue

        if sig.shape[0] != WIN_SAMPLES:
            # Longitud inesperada, mejor saltar
            continue

        # Señal cruda para CNN
        X_raw_list.append(sig.reshape(-1, 1))  # (2000, 1)

        # Features para RF
        feats = row[FEATURES_V6].to_numpy(dtype=np.float32)
        X_feat_list.append(feats)

        # Etiqueta
        y_list.append(int(row["shock"]))

    if not X_raw_list:
        raise RuntimeError("No se pudo construir ninguna ventana válida para el ensemble.")

    X_raw = np.stack(X_raw_list, axis=0).astype(np.float32)   # (N, 2000, 1)
    X_feat = np.stack(X_feat_list, axis=0).astype(np.float32) # (N, 18)
    y = np.array(y_list, dtype=np.int64)

    print(f"✅ X_raw:  {X_raw.shape}  | X_feat: {X_feat.shape} | y: {y.shape}")
    print(f"   Clases: {{0: {(y==0).sum()}, 1: {(y==1).sum()}}}")

    return X_raw, X_feat, y


def get_rf_model(path: Path):
    """Carga el modelo RF independientemente de si está envuelto en dict."""
    obj = joblib.load(path)
    if isinstance(obj, dict):
        if "model" in obj:
            return obj["model"]
        if "rf" in obj:
            return obj["rf"]
        raise ValueError(f"Dict del modelo no contiene 'model' ni 'rf': claves={list(obj.keys())}")
    return obj


# -----------------------------
# MAIN
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="shock_windows_new_global.csv",
        help="CSV global con ventanas V6 (db, record, start_sec, end_sec, shock, features...).",
    )
    parser.add_argument(
        "--rf_model",
        default="train/models/pintos_shock_v6_multibase_rf.joblib",
        help="Modelo RF V6.",
    )
    parser.add_argument(
        "--cnn_model",
        default="train/models/pintos_shock_v6_cnn_raw.keras",
        help="Modelo CNN V6 (señal cruda).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=40000,
        help="Número total de ventanas a usar (balanceadas 50/50).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.7,
        help="Peso de RF en el ensemble: p_ens = alpha*p_rf + (1-alpha)*p_cnn.",
    )
    parser.add_argument(
        "--out",
        default="ensemble_scan_v6",
        help="Carpeta de salida (se guardará un CSV con las probabilidades).",
    )
    args = parser.parse_args()

    cfg = EnsembleConfig(alpha=args.alpha, n_samples=args.samples)

    csv_path = Path(args.csv)
    rf_path = Path(args.rf_model)
    cnn_path = Path(args.cnn_model)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True, parents=True)

    print(f"📂 CSV:      {csv_path.resolve()}")
    print(f"🌲 RF modelo: {rf_path.resolve()}")
    print(f"🧠 CNN:      {cnn_path.resolve()}")
    print(f"📁 Out dir:  {out_dir.resolve()}")
    print(f"⚙️  alpha={cfg.alpha:.2f}, n_samples={cfg.n_samples}")

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")
    if not rf_path.exists():
        raise FileNotFoundError(f"No se encuentra el modelo RF: {rf_path}")
    if not cnn_path.exists():
        raise FileNotFoundError(f"No se encuentra el modelo CNN: {cnn_path}")

    # 1) Cargar CSV
    df = pd.read_csv(csv_path)
    print(f"\n📊 Filas totales en CSV: {len(df)}")

    # Asegurar que las columnas necesarias existen
    needed_cols = {"db", "record", "start_sec", "end_sec", "shock"} | set(FEATURES_V6)
    missing = needed_cols - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing}")

    # Limpiar NaNs
    df = df.dropna(subset=list(needed_cols))
    print(f"   Tras dropna: {len(df)} filas")

    # 2) Muestreo balanceado 50/50
    df0 = df[df["shock"] == 0]
    df1 = df[df["shock"] == 1]

    n_each = cfg.n_samples // 2
    n0 = min(n_each, len(df0))
    n1 = min(n_each, len(df1))

    df0_s = df0.sample(n=n0, random_state=42)
    df1_s = df1.sample(n=n1, random_state=42)

    df_sub = pd.concat([df0_s, df1_s], axis=0)
    df_sub = df_sub.sample(frac=1.0, random_state=123).reset_index(drop=True)

    print(f"\n🎯 Subset para ensemble: {len(df_sub)} filas (0: {n0}, 1: {n1})")

    # 3) Construir X_raw + X_feat + y
    X_raw, X_feat, y = build_raw_and_features(df_sub)

    # 4) Cargar modelos
    print("\n🌲 Cargando RF...")
    rf = get_rf_model(rf_path)

    print("🧠 Cargando CNN...")
    from tensorflow import keras
    cnn = keras.models.load_model(cnn_path)

    # 5) Probabilidades individuales
    print("\n🧮 Probabilidades RF...")
    p_rf = rf.predict_proba(X_feat)[:, 1].astype(np.float32)

    print("🧮 Probabilidades CNN...")
    p_cnn = cnn.predict(X_raw, batch_size=256, verbose=0).ravel().astype(np.float32)

    # 6) Ensemble
    p_ens = cfg.alpha * p_rf + (1.0 - cfg.alpha) * p_cnn

    # 7) Métricas globales (AUC)
    auc_rf = roc_auc_score(y, p_rf)
    auc_cnn = roc_auc_score(y, p_cnn)
    auc_ens = roc_auc_score(y, p_ens)

    print("\n📈 AUC global:")
    print(f"   RF   : {auc_rf:.5f}")
    print(f"   CNN  : {auc_cnn:.5f}")
    print(f"   ENS  : {auc_ens:.5f}   (alpha={cfg.alpha:.2f})")

    # 8) Barrido de thresholds
    print("\n📊 ESCANEO DE THRESHOLDS (ensemble):")
    print("-" * 90)
    print(f"{'Thr':<6} | {'Sens (Recall)':<15} | {'Spec':<10} | {'FN':<8} | {'FP':<8}")
    print("-" * 90)

    for thr in np.arange(0.20, 0.81, 0.05):
        y_pred = (p_ens >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        mark = "⭐" if sens >= 0.999 and spec >= 0.99 else ""
        print(f"{thr:>4.2f}  | {sens:>7.4%}       | {spec:>7.4%} | {fn:<8d} | {fp:<8d} {mark}")

    print("-" * 90)

    # 9) Guardar CSV con probabilidades
    out_csv = out_dir / "ensemble_v6_scores.csv"
    df_out = pd.DataFrame(
        {
            "db": df_sub["db"].values[: len(y)],
            "record": df_sub["record"].values[: len(y)],
            "start_sec": df_sub["start_sec"].values[: len(y)],
            "end_sec": df_sub["end_sec"].values[: len(y)],
            "shock": y,
            "p_rf": p_rf,
            "p_cnn": p_cnn,
            "p_ens": p_ens,
        }
    )
    df_out.to_csv(out_csv, index=False)
    print(f"\n💾 Probabilidades guardadas en: {out_csv}")


if __name__ == "__main__":
    main()