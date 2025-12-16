#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv

import numpy as np
import wfdb

from dea_core.engine_v7 import PintosSDK


def load_mit200():
    """
    Intenta cargar MITDB 200 desde PN (si está en wfdb) o desde carpeta local mitdb/.
    """
    try:
        # Si tienes la base descargada con wfdb.dl_database("mitdb", dl_dir="mitdb")
        record = wfdb.rdsamp("200", pn_dir="mitdb")
    except Exception:
        # fallback: ruta local tipo "mitdb/200"
        record = wfdb.rdsamp(os.path.join("mitdb", "200"))
    sig, fields = record
    fs = fields["fs"]
    return sig[:, 0].astype(float), fs  # canal 0


def main():
    # 1) Cargar señal MIT200
    ecg, fs_in = load_mit200()
    print(f"Señal MITDB 200 cargada: {len(ecg)} muestras @ {fs_in} Hz")

    # 2) Crear SDK Pintos V7 (usa tu ruta de modelos si hace falta)
    sdk = PintosSDK(models_dir=None, fs=250.0, debug=True)

    # 3) Definir ventana y paso (8 s ventana, 2 s paso)
    win_sec = 8.0
    step_sec = 2.0

    fs_target = sdk.fs  # debería ser 250.0
    win_len = int(win_sec * fs_in)    # usamos fs_in para cortar, brain ya re-muestrea
    step_len = int(step_sec * fs_in)

    rows = []

    n = len(ecg)
    idx = 0
    while idx + win_len <= n:
        win = ecg[idx:idx + win_len]
        t_center = (idx + win_len / 2) / fs_in  # tiempo en segundos del centro de ventana

        out = sdk.analyze(win, t_now=t_center)
        # out viene de core.step() + añadidos:
        # {
        #   "decision": ..., "ratio": ..., "debt": ..., "p_ens": ...,
        #   "p_rf": ..., "p_cnn": ...
        # }

        rows.append({
            "t": round(t_center, 3),
            "p_rf": out.get("p_rf", None),
            "p_cnn": out.get("p_cnn", None),
            "p_ens": out.get("p_ens", None),
            "ratio": out.get("ratio", None),
            "debt": out.get("debt", None),
            "decision": out.get("decision", None),
        })

        idx += step_len

    # 4) Guardar CSV
    out_path = "mitdb_200_v7_hybrid.csv"
    fieldnames = ["t", "p_rf", "p_cnn", "p_ens", "ratio", "debt", "decision"]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"✅ Guardado: {out_path} ({len(rows)} ventanas)")


if __name__ == "__main__":
    main()
