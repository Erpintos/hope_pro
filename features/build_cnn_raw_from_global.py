#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_cnn_raw_from_global.py
----------------------------

Genera un dataset NPZ para la CNN a partir del mapa global de ventanas
(shock_windows_new_global.csv), usando la SEÑAL CRUDA de ECG.

- Lee filas del CSV global (db, record, start_sec, end_sec, shock, ...)
- Carga el segmento de ECG crudo con la misma función que usamos para V6:
    load_ecg_segment(...)
- Balancea por clase (shock / no-shock) hasta max_per_class por cada una.
- Guarda un NPZ con:
    X: (N, L, 1)   -> señal cruda para la CNN
    y: (N,)        -> etiquetas 0/1
    db, record, start_sec, end_sec -> metadatos útiles

Uso típico:

    python3 features/build_cnn_raw_from_global.py \
        --csv shock_windows_new_global.csv \
        --out cnn_windows_raw_v6_balanced.npz \
        --max_per_class 200000
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

# --- PATHS / IMPORTS DEL PROYECTO ---

THIS_DIR = Path(__file__).resolve().parent       # .../hope_pro/features
ROOT_DIR = THIS_DIR.parent                       # .../hope_pro

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Reutilizamos el loader de ventanas que ya funciona con todas las DB
from features.build_shock_features_v6_from_global import load_ecg_segment


def iter_csv_rows(csv_path: Path):
    """Itera sobre el CSV fila a fila (sin cargar todo en memoria)."""
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            yield idx, row


def main():
    parser = argparse.ArgumentParser(
        description="Construye dataset RAW para CNN a partir del mapa global."
    )
    parser.add_argument(
        "--csv",
        default="shock_windows_new_global.csv",
        help="CSV global de ventanas (db,record,start_sec,end_sec,shock,...)",
    )
    parser.add_argument(
        "--out",
        default="cnn_windows_raw_v6_balanced.npz",
        help="Ruta de salida del NPZ.",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=200000,
        help="Máximo de ventanas por clase (0 / 1) para balancear.",
    )
    parser.add_argument(
        "--fs",
        type=float,
        default=250.0,
        help="Frecuencia de muestreo asumida para las ventanas (Hz).",
    )
    args = parser.parse_args()

    # Resolver ruta CSV
    csv_path = (
        (ROOT_DIR / args.csv).resolve()
        if not Path(args.csv).is_absolute()
        else Path(args.csv)
    )

    if not csv_path.exists():
        raise FileNotFoundError(f"No se encuentra el CSV: {csv_path}")

    print(f"📂 CSV de entrada: {csv_path}")
    print(f"💾 NPZ de salida:  {args.out}")
    print(f"🎯 max_per_class:  {args.max_per_class}")
    print(f"⚙️  Fs asumido:     {args.fs} Hz")
    print("-" * 60)

    fs = args.fs
    max_per_class = args.max_per_class

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    db_list: list[str] = []
    rec_list: list[str] = []
    start_list: list[float] = []
    end_list: list[float] = []

    count_0 = 0
    count_1 = 0
    total_rows = 0
    used_rows = 0

    # Longitud esperada de la ventana (en muestras) si todos son 8 s
    # No lo usamos como dogma, pero sirve para sanity check ligero.
    # Si las ventanas tienen otra duración, se adapta al primer segmento válido.
    expected_len: int | None = None

    for idx, row in iter_csv_rows(csv_path):
        total_rows += 1

        try:
            label = int(row["shock"])
        except Exception:
            # Si no hay etiqueta valida, saltamos
            continue

        if label not in (0, 1):
            continue

        # Paramos si ya hemos llenado ambas clases
        if label == 0 and count_0 >= max_per_class:
            # seguimos por si encontramos más 1, pero ignoramos más 0
            pass
        if label == 1 and count_1 >= max_per_class:
            # idem para clase 1
            pass

        if count_0 >= max_per_class and count_1 >= max_per_class:
            break

        # Si esta clase ya está llena, saltamos la fila
        if (label == 0 and count_0 >= max_per_class) or (
            label == 1 and count_1 >= max_per_class
        ):
            continue

        db = row["db"]
        record = row["record"]
        try:
            start_sec = float(row["start_sec"])
            end_sec = float(row["end_sec"])
        except Exception:
            continue

        try:
            ecg = load_ecg_segment(db, record, start_sec, end_sec, fs)
        except Exception as e:
            # Algunas ventanas pueden fallar (archivos raros, etc.)
            # Para NPZ de CNN nos da igual; las saltamos.
            # Si quieres ver los primeros errores, puedes descomentar este print.
            # if idx < 10:
            #     print(f"⚠️  Fila {idx} saltada ({db}/{record}): {e}")
            continue

        # Sanity checks básicos
        if ecg is None or ecg.size == 0:
            continue

        if expected_len is None:
            expected_len = ecg.size
            print(f"📏 Longitud detectada de ventana: {expected_len} muestras")
        else:
            if ecg.size != expected_len:
                # Para CNN queremos ventanas homogéneas. Si alguna no cuadra, la saltamos.
                continue

        # Todo OK → guardamos
        X_list.append(ecg.astype(np.float32))
        y_list.append(label)
        db_list.append(str(db))
        rec_list.append(str(record))
        start_list.append(start_sec)
        end_list.append(end_sec)

        used_rows += 1
        if label == 0:
            count_0 += 1
        else:
            count_1 += 1

        # Pequeño log de progreso
        if used_rows % 10000 == 0:
            print(
                f"   · Ventanas aceptadas: {used_rows} "
                f"(NO_SHOCK={count_0}, SHOCK={count_1})"
            )

    print("-" * 60)
    print(f"🏁 Fin del escaneo CSV.")
    print(f"   Filas totales leídas:    {total_rows}")
    print(f"   Ventanas aceptadas:      {used_rows}")
    print(f"   NO_SHOCK (0):            {count_0}")
    print(f"   SHOCK (1):               {count_1}")

    if used_rows == 0:
        print("❌ No se ha podido construir ningún ejemplo. Revisa el CSV o la ruta.")
        return

    # Convertir a arrays
    X = np.stack(X_list, axis=0)  # (N, L)
    y = np.array(y_list, dtype=np.int8)
    db_arr = np.array(db_list, dtype=object)
    rec_arr = np.array(rec_list, dtype=object)
    start_arr = np.array(start_list, dtype=np.float32)
    end_arr = np.array(end_list, dtype=np.float32)

    # Añadir canal para CNN: (N, L, 1)
    X = X[:, :, np.newaxis]

    print(f"\n📐 Shape final X: {X.shape}  (N, L, 1)")
    print(f"📐 Shape y:       {y.shape}")
    print(f"🧾 db shape:      {db_arr.shape}")
    print(f"🧾 record shape:  {rec_arr.shape}")

    # Guardar NPZ comprimido
    out_path = (ROOT_DIR / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out)
    print(f"\n💾 Guardando NPZ en: {out_path}")
    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        db=db_arr,
        record=rec_arr,
        start_sec=start_arr,
        end_sec=end_arr,
    )
    print("🎉 NPZ RAW para CNN generado correctamente.")


if __name__ == "__main__":
    main()