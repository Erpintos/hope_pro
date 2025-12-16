#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FULL SCAN V7 – Escanea TODOS los episodios de TODAS las bases disponibles.

Genera:
  - CSV en debug_v7_fullscan/csv/
  - PDF en debug_v7_fullscan/pdf/

Para cada ventana:
  t, p_rf, p_cnn, p_ens, ratio, debt, decision

Turbo:
  - Multiprocessing con N_WORKERS = max(1, cpu_count() - 1)
  - Cada worker carga su propio PintosSDK (RF + CNN + engine V7)
"""

from __future__ import annotations
from pathlib import Path
import os
import multiprocessing as mp

import numpy as np
import pandas as pd
import wfdb

from dea_core.engine_v7 import PintosSDK
from test_v7_make_report import plot_v7_report


# ============================================================
# 1) BASES DISPONIBLES Y RAÍCES
# ============================================================

# Bases que tienes en:
#   hope_pro/<db_name>/
#   hope_pro/data/physionet/<db_name>/
DB_NAMES = [
    "cudb",
    "edb",
    "fantasia",
    "incartdb",
    "nsrdb",
    "qtdb",
    "vfdb",
    "afdb",
    "ltafdb",
    "mitdb",
    "sddb",
]

WINDOW_SEC = 8.0
STEP_SEC = 2.0

ROOT = Path(__file__).resolve().parent
DB_ROOT_CANDIDATES = [
    ROOT,                          # p.ej. hope_pro/mitdb
    ROOT / "data" / "physionet",   # p.ej. hope_pro/data/physionet/mitdb
]

# ============================================================
# 2) DIRECTORIOS DE SALIDA (CSV / PDF)
# ============================================================

OUT_ROOT = ROOT / "debug_v7_fullscan"
CSV_DIR = OUT_ROOT / "csv"
PDF_DIR = OUT_ROOT / "pdf"

CSV_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3) UTILIDADES PARA LOCALIZAR BASES Y EPISODIOS
# ============================================================

def find_db_dir(db_name: str) -> Path | None:
    """
    Devuelve el directorio local donde está la base (si existe) probando:
      hope_pro/<db_name>/
      hope_pro/data/physionet/<db_name>/
    """
    for base in DB_ROOT_CANDIDATES:
        cand = base / db_name
        if cand.is_dir():
            return cand
    return None


def list_records(db_dir: Path) -> list[str]:
    """
    Lista todos los episodios (records) en una base local en formato WFDB.
    Busca archivos *.dat y devuelve la lista de 'record names' (stem).
    """
    recs = []
    for dat in sorted(db_dir.glob("*.dat")):
        recs.append(dat.stem)
    return recs


# ============================================================
# 4) WORKER: PROCESA UN EPISODIO COMPLETO (PARA MULTIPROCESS)
# ============================================================

def worker_process(job: tuple[str, str, str]):
    """
    Worker para un episodio:
      job = (db_name, db_dir_str, rec_name)
    Cada worker crea su propio PintosSDK (TF + RF + CNN + engine).
    """
    db_name, db_dir_str, rec_name = job
    db_dir = Path(db_dir_str)

    rec_path = db_dir / rec_name

    try:
        sig, fields = wfdb.rdsamp(str(rec_path))
    except Exception as e:
        print(f"[{db_name}/{rec_name}] ❌ Error cargando episodio: {e}")
        return

    ecg = sig[:, 0]  # canal 0
    fs = float(fields["fs"])
    total_len = len(ecg)

    # SDK híbrido (Pintos_V7 completo)
    try:
        sdk = PintosSDK(fs=fs, debug=False)
    except Exception as e:
        print(f"[{db_name}/{rec_name}] ❌ Error inicializando SDK: {e}")
        return

    rows = []

    step_samples = int(STEP_SEC * fs)
    window_samples = int(WINDOW_SEC * fs)

    for center in range(window_samples // 2,
                        total_len - window_samples // 2,
                        step_samples):

        left = center - window_samples // 2
        right = center + window_samples // 2
        window = ecg[left:right]
        t_now = center / fs

        out = sdk.analyze(window, t_now)

        rows.append({
            "t": t_now,
            "p_rf": out["p_rf"],
            "p_cnn": out["p_cnn"],
            "p_ens": out["p_ens"],
            "ratio": out["ratio"],
            "debt": out["debt"],
            "decision": out["decision"],
        })

    if not rows:
        print(f"[{db_name}/{rec_name}] ⚠️ Sin ventanas válidas")
        return

    # --- guardar CSV en carpeta única ---
    csv_path = CSV_DIR / f"{db_name}_{rec_name}_full_v7.csv"
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    # --- generar PDF en carpeta única ---
    pdf_path = PDF_DIR / f"{db_name}_{rec_name}_full_v7.pdf"
    try:
        plot_v7_report(csv_path, pdf_path,
                       title=f"{db_name}/{rec_name} – FULLSCAN V7")
        print(f"[{db_name}/{rec_name}] ✅ CSV y PDF OK")
    except Exception as e:
        print(f"[{db_name}/{rec_name}] ⚠️ CSV OK pero error en PDF: {e}")


# ============================================================
# 5) ORQUESTADOR: CREA LA LISTA DE TRABAJOS Y LANZA EL POOL
# ============================================================

def main():
    print("=======================================================")
    print("      PINTOS V7 FULLSCAN – TODAS LAS BASES LOCALES")
    print("=======================================================")
    print(f"Raíz proyecto : {ROOT}")
    print(f"Salidas CSV   : {CSV_DIR}")
    print(f"Salidas PDF   : {PDF_DIR}")
    print("Bases a buscar: " + ", ".join(DB_NAMES))
    print("=======================================================")

    jobs: list[tuple[str, str, str]] = []

    for db_name in DB_NAMES:
        db_dir = find_db_dir(db_name)
        if db_dir is None:
            print(f"\n⚠️ Base {db_name} NO encontrada en:")
            for base in DB_ROOT_CANDIDATES:
                print(f"   - {base / db_name}")
            continue

        recs = list_records(db_dir)
        if not recs:
            print(f"\n⚠️ Base {db_name} sin episodios (*.dat) en {db_dir}")
            continue

        print(f"\n>>> Base detectada: {db_name}  ({db_dir})")
        print(f"    Episodios: {len(recs)}")

        for rec_name in recs:
            jobs.append((db_name, str(db_dir), rec_name))

    if not jobs:
        print("\n❌ No hay trabajos que procesar. Revisa las bases locales.")
        return

    # --- Turbo: usar todos los núcleos menos uno ---
    n_cpu = os.cpu_count() or 1
    n_workers = max(1, n_cpu - 1)

    # Limitar threads internos de libs numéricas para no pelear con el pool
    os.environ["OMP_NUM_THREADS"] = str(n_workers)
    os.environ["MKL_NUM_THREADS"] = str(n_workers)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n_workers)

    print("\n=======================================================")
    print(f"TOTAL episodios a procesar: {len(jobs)}")
    print(f"CPUs físicos           : {n_cpu}")
    print(f"Workers en paralelo    : {n_workers}")
    print("=======================================================\n")

    # En macOS/TF mejor 'spawn'
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        # ya estaba configurado, ignorar
        pass

    with mp.Pool(processes=n_workers) as pool:
        # chunk_size=1 para repartir bien episodios entre workers
        pool.map(worker_process, jobs, chunksize=1)

    print("\n>>> FULLSCAN COMPLETADO.")


# ============================================================

if __name__ == "__main__":
    main()