#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re

import pandas as pd
import matplotlib.pyplot as plt
import wfdb
import numpy as np


def parse_from_csv_name(csv_path: str):
    """
    Intenta extraer: db, rec, t_start, t_end
    de nombres tipo: mitdb_200_300s_540s_v7.csv
    """
    base = os.path.basename(csv_path)
    # mitdb_200_300s_540s_v7.csv -> ["mitdb","200","300s","540s","v7.csv"]
    parts = base.split("_")
    if len(parts) < 4:
        return None

    db = parts[0]
    rec = parts[1]

    def parse_s(x):
        m = re.match(r"(\d+)s", x)
        return float(m.group(1)) if m else None

    t_start = parse_s(parts[2])
    t_end = parse_s(parts[3])

    if t_start is None or t_end is None:
        return None

    return {
        "db": db,
        "rec": rec,
        "t_start": t_start,
        "t_end": t_end,
    }


def load_ecg_segment(db: str, rec: str, t_start: float, t_end: float):
    """
    Carga el ECG de [t_start, t_end] en segundos para (db, rec).
    Usa canal 0.
    """
    try:
        record = wfdb.rdsamp(os.path.join(db, rec))
    except Exception:
        record = wfdb.rdsamp(rec, pn_dir=db)

    sig, fields = record
    fs = fields["fs"]
    ecg = sig[:, 0].astype(float)

    n = len(ecg)
    idx_start = int(t_start * fs)
    idx_end = int(t_end * fs)
    idx_end = min(idx_end, n)

    seg = ecg[idx_start:idx_end]
    t_ecg = np.arange(idx_start, idx_end) / fs

    return t_ecg, seg


def plot_v7_report(csv_path: str, pdf_path: str, title: str | None = None):
    df = pd.read_csv(csv_path)

    # Columnas V7
    t = df["t"]
    p_rf = df["p_rf"]
    p_cnn = df["p_cnn"]
    p_ens = df["p_ens"]
    ratio = df["ratio"]
    debt = df["debt"]
    dec = df["decision"].map({"NO_SHOCK": 0, "SHOCK_ADVISED": 1})

    if title is None:
        title = os.path.basename(csv_path)

    # Intentar cargar ECG a partir del nombre del CSV
    ecg_info = parse_from_csv_name(csv_path)
    have_ecg = ecg_info is not None

    t_ecg = None
    ecg_seg = None
    if have_ecg:
        try:
            t_ecg, ecg_seg = load_ecg_segment(
                db=ecg_info["db"],
                rec=ecg_info["rec"],
                t_start=ecg_info["t_start"],
                t_end=ecg_info["t_end"],
            )
        except Exception as e:
            print(f"⚠️ No se pudo cargar ECG para {csv_path}: {e}")
            have_ecg = False

    # Si tenemos ECG, hacemos 4 subplots; si no, 3
    n_rows = 4 if have_ecg else 3
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3 * n_rows), sharex=True)
    fig.suptitle(f"Reporte V7 – {title}", fontsize=14)

    row = 0

    # 0) ECG (si está disponible)
    if have_ecg:
        ax_ecg = axes[row]
        ax_ecg.plot(t_ecg, ecg_seg, linewidth=0.8)
        ax_ecg.set_ylabel("ECG")
        ax_ecg.set_title(
            f"ECG {ecg_info['db']}/{ecg_info['rec']}  "
            f"[{int(ecg_info['t_start'])}s–{int(ecg_info['t_end'])}s]"
        )
        ax_ecg.grid(True, linestyle="--", alpha=0.3)
        row += 1

    # 1) Probabilidades
    ax1 = axes[row]
    ax1.plot(t, p_rf, label="p_rf (RF)", alpha=0.8)
    ax1.plot(t, p_cnn, label="p_cnn (CNN)", alpha=0.8)
    ax1.plot(t, p_ens, label="p_ens (fusión)", linewidth=2)
    ax1.set_ylabel("Probabilidad")
    ax1.set_title("Probabilidades RF / CNN / ENS")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.3)
    row += 1

    # 2) Ratio y deuda
    ax2 = axes[row]
    ax2.plot(t, ratio, label="ratio", linewidth=2)
    ax2.plot(t, debt, label="debt", linewidth=2)
    ax2.set_ylabel("Valor")
    ax2.set_title("Ratio y Deuda")
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle="--", alpha=0.3)
    row += 1

    # 3) Decisión 0/1
    ax3 = axes[row]
    ax3.step(t, dec, where="post")
    ax3.set_ylabel("Decisión")
    ax3.set_xlabel("Tiempo (s)")
    ax3.set_title("NO_SHOCK (0) / SHOCK_ADVISED (1)")
    ax3.set_yticks([0, 1])
    ax3.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(pdf_path)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(
        description="Genera un PDF de reporte V7 a partir de un CSV (determinista o explore)."
    )
    p.add_argument(
        "--csv",
        required=True,
        help="Ruta al CSV (ej: debug_v7_explore/mitdb_200_300s_540s_v7.csv)",
    )
    p.add_argument(
        "--pdf",
        required=False,
        help="Ruta salida PDF (por defecto: mismo nombre con _report.pdf)",
    )
    p.add_argument(
        "--title",
        required=False,
        help="Título opcional para el gráfico",
    )
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = args.csv

    if args.pdf:
        pdf_path = args.pdf
    else:
        base, _ = os.path.splitext(csv_path)
        pdf_path = base + "_report.pdf"

    plot_v7_report(csv_path, pdf_path, title=args.title)
    print(f"✅ PDF generado: {pdf_path}")


if __name__ == "__main__":
    main()
