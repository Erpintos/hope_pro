# validate/summarize_bases_with_engine_v5.py
# -*- coding: utf-8 -*-

"""
SUMMARIZE BASES WITH ENGINE V5
------------------------------
Lee los JSON:

    validate/reports/base_<DB>_v4.json

y construye el resumen de TP/FN/TN/FP usando:

    final_decision:
        "SHOCK_ADVISED" -> pred_label = 1
        cualquier otra  -> pred_label = 0

Bases:
  - VFDB, CUDB                 -> verdad = SHOCK (1)
  - MITBIH, EDB, NSRDB, FANTASIA -> verdad = NO_SHOCK (0)
"""

from __future__ import annotations

from pathlib import Path
import json

DB_GROUPS = {
    "VFDB": 1,
    "CUDB": 1,
    "MITBIH": 0,
    "EDB": 0,
    "NSRDB": 0,
    "FANTASIA": 0,
}

REPORTS_DIR = Path("validate/reports")


def load_base_json(db_name: str):
    path = REPORTS_DIR / f"base_{db_name}_v4.json"
    if not path.exists():
        print(f"⚠️  No se encuentra JSON para {db_name}: {path}")
        return None
    with open(path, "r") as f:
        return json.load(f)


def main():
    global_tp = global_fn = 0
    global_tn = global_fp = 0

    print("==============================================")
    print("  RESUMEN ENGINE V5 (final_decision)")
    print("==============================================\n")

    for db_name, true_label in DB_GROUPS.items():
        data = load_base_json(db_name)
        if data is None:
            continue

        records = data.get("records", [])
        n_rec = len(records)

        tp = fn = tn = fp = 0

        print(f"📂 BASE {db_name} (verdad = {'SHOCK' if true_label == 1 else 'NO_SHOCK'})")
        print(f"   Registros: {n_rec}")

        for rec in records:
            final_decision = rec.get("final_decision", "NO_DATA")
            pred_label = 1 if final_decision == "SHOCK_ADVISED" else 0

            if true_label == 1:
                if pred_label == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                if pred_label == 0:
                    tn += 1
                else:
                    fp += 1

        if true_label == 1:
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            print(f"   -> TP={tp}, FN={fn}, Sensibilidad={sens*100:.1f}%")
        else:
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            print(f"   -> TN={tn}, FP={fp}, Especificidad={spec*100:.1f}%")

        print()

        global_tp += tp
        global_fn += fn
        global_tn += tn
        global_fp += fp

    global_sens = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    global_spec = global_tn / (global_tn + global_fp) if (global_tn + global_fp) > 0 else 0.0

    print("==============================================")
    print("  RESUMEN GLOBAL (ENGINE V5)")
    print("==============================================")
    print(f"  TP={global_tp}, FN={global_fn}  -> Sensibilidad global: {global_sens*100:.1f}%")
    print(f"  TN={global_tn}, FP={global_fp}  -> Especificidad global: {global_spec*100:.1f}%")
    print("==============================================")


if __name__ == "__main__":
    main()