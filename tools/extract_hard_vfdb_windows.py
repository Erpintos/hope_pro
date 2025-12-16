#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_hard_vfdb_windows.py
----------------------------
Extrae ventanas de los registros VFDB fallidos para Hard Mining.
Etiqueta forzada: SHOCK (1).
"""

from __future__ import annotations
import numpy as np
import wfdb
from pathlib import Path
import sys

# CONFIGURACIÓN
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "train" / "datasets" / "hard_mining"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Lista de registros fallidos (Los "Ciegos" y "Dormidos")
HARD_VFDB_RECORDS = ["420", "421", "422", "424", "426"]
DB_NAME = "vfdb"

# Rutas PhysioNet
PHYSIONET_DIRS = [
    ROOT / "data" / "physionet",
    Path("/Volumes/Crucial_X9/Proyecto/hope_pro/data/physionet"),
    Path("/Volumes/Crucial_X9/ecg_bases/physionet.org/files"),
]

def load_record(db, record):
    for base in PHYSIONET_DIRS:
        path = base / db / record
        if not path.with_suffix(".hea").exists():
            path = base / db / "1.0.0" / record
        
        if path.with_suffix(".hea").exists():
            sig, meta = wfdb.rdsamp(str(path), channels=[0])
            return sig[:, 0].astype(np.float32), float(meta["fs"])
    raise FileNotFoundError(f"No encuentro {db}/{record}")

def main():
    print(f"⛏️  INICIANDO EXTRACCIÓN DE HARD POSITIVES (VFDB)...")
    
    all_windows = []
    
    for rec in HARD_VFDB_RECORDS:
        try:
            print(f"   Procesando {rec}...", end="")
            sig, fs = load_record(DB_NAME, rec)
            
            # Extraemos ventanas de 8s cada 2s (primeros 5 min)
            # Esto nos da ~150 ejemplos de "FV difícil" por registro
            win_len = int(8.0 * fs)
            step = int(2.0 * fs)
            limit = int(300 * fs)
            
            count = 0
            for i in range(0, min(len(sig), limit) - win_len, step):
                window = sig[i : i+win_len]
                # Validar que no sea plano (desconexión)
                if np.ptp(window) > 0.05: 
                    all_windows.append(window)
                    count += 1
            
            print(f" -> {count} ventanas extraídas.")
            
        except Exception as e:
            print(f" -> ERROR: {e}")

    # Guardar
    if all_windows:
        X = np.array(all_windows, dtype=np.float32)
        y = np.ones(len(X), dtype=np.int8) # FORZAMOS SHOCK (1)
        
        out_file = OUT_DIR / "hard_vfdb_shock.npz"
        np.savez_compressed(out_file, X=X, y=y)
        
        print(f"\n✅ MUNICIÓN LISTA: {out_file}")
        print(f"   Dimensiones: {X.shape}")
        print("   Siguiente paso: Re-entrenar RF incluyendo este archivo.")
    else:
        print("\n⚠️ No se extrajo nada.")

if __name__ == "__main__":
    main()