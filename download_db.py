#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import wfdb
import os

# Bases que realmente tienes sentido descargar
DBS = {
    "mitdb":     "mitdb",
    "qtdb":      "qtdb",
    "edb":       "edb",
    "nstdb":     "nstdb",
    "fantasia":  "fantasia",
    "cudb":      "cudb",
    "incartdb":  "incartdb",
    "afdb":      "afdb",
    "ltafdb":    "ltafdb",
    "sddb":      "sddb",
    "ptbdb":     "ptbdb",
}

print("🚀 Inicio descarga bases PhysioNet\n")

for folder, db_name in DBS.items():
    print(f"=== Descargando {db_name} → carpeta ./{folder} ===")

    os.makedirs(folder, exist_ok=True)

    try:
        wfdb.dl_database(db_name, dl_dir=folder)
        print(f"✅ {db_name} descargado correctamente.\n")
    except Exception as e:
        print(f"❌ Error descargando {db_name}: {e}\n")

print("🎉 Proceso completado.")