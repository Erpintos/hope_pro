import wfdb
import os
import numpy as np

QTDB_DIR = "qtdb"

for f in sorted(os.listdir(QTDB_DIR)):
    if not f.startswith("sel") or not f.endswith(".dat"):
        continue

    rec_id = f.split(".")[0]
    try:
        ann = wfdb.rdann(f"{QTDB_DIR}/{rec_id}", "pu")
        symbols = np.unique(ann.symbol)
        print(f"{rec_id}: {symbols}")
    except:
        print(f"{rec_id}: ERROR leyendo anotaciones")