import os
from validate_base_template import run_validation

def discover_records(folder: str):
    files = os.listdir(folder)
    recs = sorted({f.split(".")[0] for f in files if f.endswith(".dat")})
    return recs

def run_base_validation(base_path: str, mode: str = "pro"):
    records = discover_records(base_path)
    print(f"Usando {len(records)} registros en {base_path}")
    run_validation(base_path, records, mode=mode)