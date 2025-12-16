import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "validate" / "reports"

def load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except:
        return None

def main():
    print("📊 Construyendo tabla global de resultados...")
    print(f"Buscando JSON en: {REPORTS}")

    json_files = sorted(REPORTS.glob("base_*.json"))
    print(f"→ Encontrados {len(json_files)} informes")

    rows = []
    for jf in json_files:
        data = load_json(jf)
        if not data: 
            print(f"⚠️ No se pudo leer {jf.name}")
            continue

        row = {
            "base": data.get("base"),
            "records": data.get("records", 0),
            "fp_patients": data.get("false_positives", 0),
            "tn_patients": data.get("true_negatives", 0),
            "fp_rate_%": round(data.get("fp_rate", 0) * 100, 2),
        }

        rows.append(row)

    out_csv = REPORTS.parent / "dea_global_results.csv"

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"💾 CSV global guardado en: {out_csv}")

if __name__ == "__main__":
    main()