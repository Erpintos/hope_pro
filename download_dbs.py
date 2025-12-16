import wfdb
import os

# Bases de datos a descargar desde PhysioNet
DBS = {
    "mitdb": "mitbih",        # MIT-BIH Arrhythmia
    "qtdb": "qtdb",           # QT Database
    "edb": "edb",             # European ST-T Database
    "nstdb": "nstdb",         # Noise Stress Test DB
    "fantasia": "fantasia",   # Fantasia Database
    "incartdb": "incartdb",   # INCART Arrhythmia DB
}

for db_name, folder in DBS.items():
    print(f"\n=== Descargando {db_name} ===")
    os.makedirs(folder, exist_ok=True)
    try:
        wfdb.dl_database(db_name, dl_dir=folder)
        print(f">>> {db_name} descargado en ./{folder}")
    except Exception as e:
        print(f"⚠️ Error descargando {db_name}: {e}")
