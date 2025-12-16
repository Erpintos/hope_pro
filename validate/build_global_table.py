import json
import pandas as pd
from pathlib import Path

# Raíz del proyecto (hope_pro)
ROOT = Path(__file__).resolve().parent.parent

# Carpeta donde están los JSON de cada registro
REPORTS_DIR = ROOT / "validate" / "reports"

# Salidas
OUT_CSV = ROOT / "validate" / "dea_global_results.csv"
OUT_XLSX = ROOT / "validate" / "dea_global_results.xlsx"


def load_reports():
    rows = []

    for path in REPORTS_DIR.glob("*.json"):
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ Error leyendo {path.name}: {e}")
            continue

        row = {
            "file": path.name,
            "base": data.get("base", ""),
            "record": data.get("record", ""),
            "qrs_detected": data.get("qrs_detected", None),
            "total_windows": data.get("total_windows", None),
            "shock_count": data.get("shock_count", None),
            "shock_ratio": data.get("shock_ratio", None),
            "engine_decision": data.get("decision", ""),
            "engine_reason": data.get("engine_reason", ""),
            "mean_p_shock": data.get("mean_p_shock", None),
            "max_p_shock": data.get("max_p_shock", None),
            "x_of_y_hit": data.get("x_of_y_hit", None),
            "time_to_first_shock": data.get("time_to_first_shock", None),
        }

        rows.append(row)

    return rows


def main():
    print(f"📂 Leyendo informes desde: {REPORTS_DIR}")

    rows = load_reports()
    if not rows:
        print("❌ No se han encontrado informes JSON en 'validate/reports'.")
        return

    df = pd.DataFrame(rows)
    print(f"📊 Registros encontrados: {len(df)}")

    # CSV
    df.to_csv(OUT_CSV, index=False)
    print(f"💾 CSV guardado en {OUT_CSV}")

    # Excel (si hay openpyxl disponible)
    try:
        df.to_excel(OUT_XLSX, index=False)
        print(f"💾 Excel guardado en {OUT_XLSX}")
    except Exception as e:
        print(f"⚠️ No se pudo generar XLSX: {e}")


if __name__ == "__main__":
    main()