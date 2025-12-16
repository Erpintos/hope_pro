#!/usr/bin/env python3
import wfdb
import os

def download_db(db_name, target):
    os.makedirs(target, exist_ok=True)
    print(f"📥 Descargando {db_name} → {target} ...")
    wfdb.dl_database(db_name, target)

def main():
    download_db("vfdb", "vfdb")
    download_db("cudb", "cudb")
    print("✅ Descarga completada.")

if __name__ == "__main__":
    main()