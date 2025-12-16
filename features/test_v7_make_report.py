#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
test_v7_make_report.py

Genera un PDF con:
 - Tira de ECG (8 s) del registro correspondiente.
 - Curvas p_rf, p_cnn, p_ens.
 - Curvas ratio y debt.
 - Curva de decisión (0 = NO_SHOCK, 1 = SHOCK_ADVISED).

Uso:
    python features/test_v7_make_report.py \
        path/al_csv.csv \
        path/salida.pdf \
        --title "Título opcional"
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import wfdb
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ---------------------------------------------------------------------
# Rutas base del proyecto
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent  # features/.. = hope_pro
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Dónde buscar las bases WFDB
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",                           # afdb, mitdb, sddb, edb, ltafdb...
    ROOT,                                                  # vfdb, cudb, qtdb, fantasia en la raíz del proyecto
    Path.home() / "ecg_bases" / "physionet.org" / "files", # afdb, ltafdb, ptb-xl, ptbdb, sddb en el Mac
]


def _find_record_path(db: str, record: str) -> Path | None:
    """
    Busca el registro WFDB en las rutas conocidas.
    Soporta subcarpeta 1.0.0 (formato PhysioNet).
    """
    db = str(db).lower().strip()
    record = str(record).strip()

    candidates: list[Path] = []
    for base in PHYSIONET_DIRS:
        candidates.append(base / db / record)
        candidates.append(base / db / "1.0.0" / record)

    for c in candidates:
        if c.with_suffix(".hea").exists():
            return c

    return None


def _infer_db_record_from_name(csv_path: Path) -> tuple[str, str]:
    """
    Intenta inferir db y record a partir del nombre del CSV.

    Ejemplos:
      mitdb_200_300s_540s_v7.csv  -> db=mitdb, record=200
      vfdb_418_full_v7.csv        -> db=vfdb, record=418
      qtdb_sele0104_full_v7.csv   -> db=qtdb, record=sele0104
      sddb_31_full_v7.csv         -> db=sddb, record=31
    """
    name = csv_path.stem  # sin .csv
    parts = name.split("_")

    if len(parts) < 2:
        raise ValueError(f"No puedo inferir db/record desde nombre: {name}")

    db = parts[0].lower()
    record = parts[1]
    return db, record


def _get_db_record(df: pd.DataFrame, csv_path: Path) -> tuple[str, str]:
    """
    Primero intenta usar columnas 'db' y 'record' del CSV.
    Si no existen, cae al nombre del fichero.
    """
    if "db" in df.columns and "record" in df.columns:
        db = str(df["db"].iloc[0]).strip().lower()
        record = str(df["record"].iloc[0]).strip()
        return db, record
    else:
        return _infer_db_record_from_name(csv_path)


def _choose_ecg_window(df: pd.DataFrame, win_sec: float = 8.0) -> tuple[float, float]:
    """
    Elige [start_sec, end_sec] para mostrar el ECG.

    Estrategia:
      - Si existe 'ratio', tomo el t donde ratio es máx.
      - Si no, uso p_ens.
      - Si tampoco, uso el primer 't'.
    """
    if "t" not in df.columns:
        # fallback bruto
        return 0.0, win_sec

    if "ratio" in df.columns and df["ratio"].notna().any():
        idx = int(df["ratio"].values.argmax())
    elif "p_ens" in df.columns and df["p_ens"].notna().any():
        idx = int(df["p_ens"].values.argmax())
    else:
        idx = 0

    t0 = float(df["t"].iloc[idx])
    start = max(t0 - win_sec / 2.0, 0.0)
    end = start + win_sec
    return start, end


def _load_ecg_segment(db: str, record: str, start_sec: float, end_sec: float):
    """
    Carga un segmento de ECG [start_sec, end_sec] (canal 0).
    Devuelve (t_segundos, sig_segmento, fs).
    Si no se puede, devuelve (None, None, None).
    """
    path = _find_record_path(db, record)
    if path is None:
        print(f"⚠️ No encuentro registro WFDB para {db}/{record}")
        return None, None, None

    try:
        sig, meta = wfdb.rdsamp(str(path), channels=[0])
        fs = float(meta["fs"])
        full = sig[:, 0].astype(np.float32)

        i1 = int(start_sec * fs)
        i2 = int(end_sec * fs)
        n = full.shape[0]

        if i1 < 0:
            i1 = 0
        if i2 > n:
            i2 = n
        if i2 <= i1:
            print(f"⚠️ Ventana ECG vacía para {db}/{record}")
            return None, None, None

        seg = full[i1:i2]
        t = np.arange(i1, i2) / fs

        # re-referenciar el tiempo al inicio de la ventana
        t = t - t[0]

        return t, seg, fs

    except Exception as e:
        print(f"⚠️ Error leyendo WFDB {db}/{record}: {e}")
        return None, None, None


def plot_v7_report(csv_path: Path, pdf_path: Path, title: str | None = None):
    """
    Genera el PDF con ECG + curvas V7 + decisión.
    """
    df = pd.read_csv(csv_path)

    # 1) db/record robusto
    db, record = _get_db_record(df, csv_path)

    # 2) ventana de ECG
    start_sec, end_sec = _choose_ecg_window(df, win_sec=8.0)
    t_ecg, ecg_seg, fs = _load_ecg_segment(db, record, start_sec, end_sec)

    # 3) tiempos para curvas
    if "t" in df.columns:
        tt = df["t"].values
    else:
        tt = np.arange(len(df))

    # 4) PDF
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=False)
        fig.suptitle(title or csv_path.name, fontsize=12)

        # -------------------------
        # Panel 1: ECG
        # -------------------------
        ax1 = axes[0]
        if t_ecg is not None:
            ax1.plot(t_ecg, ecg_seg, linewidth=0.7)
            ax1.set_ylabel("ECG (mV)")
            ax1.set_xlabel("Tiempo (s)")
            ax1.set_title(f"{db.upper()} {record}  |  ventana ≈ {start_sec:.1f}s–{end_sec:.1f}s")
            ax1.grid(True, linewidth=0.3)
        else:
            ax1.text(
                0.5,
                0.5,
                "ECG no disponible",
                ha="center",
                va="center",
                transform=ax1.transAxes,
            )
            ax1.set_axis_off()

        # -------------------------
        # Panel 2: probabilidades
        # -------------------------
        ax2 = axes[1]

        if "p_rf" in df.columns:
            ax2.plot(tt, df["p_rf"].values, label="p_rf", linewidth=0.8)
        if "p_cnn" in df.columns:
            ax2.plot(tt, df["p_cnn"].values, label="p_cnn", linewidth=0.8)
        if "p_ens" in df.columns:
            ax2.plot(tt, df["p_ens"].values, label="p_ens", linewidth=1.0)

        ax2.set_ylim(-0.05, 1.05)
        ax2.set_ylabel("Probabilidades")
        ax2.grid(True, linewidth=0.3)
        ax2.legend(loc="upper right", fontsize=8)

        # -------------------------
        # Panel 3: ratio + debt + decisión
        # -------------------------
        ax3 = axes[2]

        if "ratio" in df.columns:
            ax3.plot(tt, df["ratio"].values, label="ratio", linewidth=0.8)
        if "debt" in df.columns:
            ax3.plot(tt, df["debt"].values, label="debt", linewidth=0.8)

        # Decisión: NO_SHOCK / SHOCK_ADVISED
        dec_col = None
        for c in ["dec", "decision"]:
            if c in df.columns:
                dec_col = c
                break

        if dec_col is not None:
            dec_raw = df[dec_col].astype(str)
            dec_num = dec_raw.map({"NO_SHOCK": 0.0, "SHOCK_ADVISED": 1.0})
            # si hay NaN, los bajamos a 0
            dec_num = dec_num.fillna(0.0).values.astype(float)

            ax3.step(tt, dec_num, where="post", label="decision(0/1)", linewidth=0.8, alpha=0.6)

        ax3.set_ylim(-0.05, 1.05)
        ax3.set_ylabel("Ratio / Deuda / Decisión")
        ax3.set_xlabel("t (s)")
        ax3.grid(True, linewidth=0.3)
        ax3.legend(loc="upper right", fontsize=8)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        pdf.savefig(fig)
        plt.close(fig)

    print(f"✅ PDF generado: {pdf_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Ruta al CSV debug V7")
    parser.add_argument("out_path", help="Ruta al PDF de salida")
    parser.add_argument("--title", help="Título opcional", default=None)
    args = parser.parse_args()

    csv_path = Path(args.csv_path).resolve()
    pdf_path = Path(args.out_path).resolve()

    print(f"📂 CSV: {csv_path}")
    plot_v7_report(csv_path, pdf_path, title=args.title)


if __name__ == "__main__":
    main()