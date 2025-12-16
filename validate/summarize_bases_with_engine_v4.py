#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SUMMARIZE BASES WITH ENGINE V4
------------------------------
Lee los JSON de validación:
  validate/reports/base_<DB>_v4.json

Bases esperadas:
  - VFDB, CUDB                   -> pacientes en PARADA (verdad = SHOCK)
  - MITBIH, EDB, NSRDB, FANTASIA -> pacientes VIVOS (verdad = NO_SHOCK)

Usa EXCLUSIVAMENTE:
  - final_decision del motor:
        "SHOCK_ADVISED" -> pred_label = 1 (SHOCK)
        cualquier otro  -> pred_label = 0 (NO_SHOCK)

Calcula:
  - TP, FN para bases de parada (sensibilidad)
  - TN, FP para bases de vivos (especificidad)
  a nivel de PACIENTE.

Guarda resumen en:
  validate/reports/summary_engine_operating_point_v4.json
"""

from pathlib import Path
import json

# 1 = paciente en parada (verdad = SHOCK)
# 0 = paciente vivo (verdad = NO_SHOCK)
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
        print(f"⚠️  No se encuentra el JSON para {db_name}: {path}")
        return None
    with open(path, "r") as f:
        return json.load(f)


def decision_to_label(decision: str) -> int:
    """
    Traduce la decisión del motor a etiqueta binaria:
      1 = SHOCK, 0 = NO_SHOCK.
    """
    if decision is None:
        return 0
    d = decision.upper()
    if "SHOCK_ADVISED" in d or d == "SHOCK":
        return 1
    return 0


def summarize_engine():
    per_db_stats = {}

    global_tp = global_fn = 0
    global_tn = global_fp = 0

    print("==============================================")
    print("  RESUMEN ENGINE V4 (final_decision)")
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
            rec_name = rec.get("record", "UNKNOWN")
            final_decision = rec.get("final_decision", "NO_DATA")

            pred_label = decision_to_label(final_decision)

            if true_label == 1:
                # Paciente en parada: queremos SHOCK
                if pred_label == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                # Paciente vivo: queremos NO_SHOCK
                if pred_label == 0:
                    tn += 1
                else:
                    fp += 1

        if true_label == 1:
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = None
        else:
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            sens = None

        per_db_stats[db_name] = {
            "true_label": int(true_label),
            "n_records": n_rec,
            "tp": int(tp),
            "fn": int(fn),
            "tn": int(tn),
            "fp": int(fp),
            "sensitivity": sens,
            "specificity": spec,
        }

        global_tp += tp
        global_fn += fn
        global_tn += tn
        global_fp += fp

        if true_label == 1:
            print(f"   -> TP={tp}, FN={fn}, Sensibilidad={sens*100:.1f}%")
        else:
            print(f"   -> TN={tn}, FP={fp}, Especificidad={spec*100:.1f}%")

        print()

    global_sens = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    global_spec = global_tn / (global_tn + global_fp) if (global_tn + global_fp) > 0 else 0.0

    print("==============================================")
    print("  RESUMEN GLOBAL (PACIENTE) - ENGINE")
    print("==============================================")
    print(f"  TP={global_tp}, FN={global_fn}  -> Sensibilidad global: {global_sens*100:.1f}%")
    print(f"  TN={global_tn}, FP={global_fp}  -> Especificidad global: {global_spec*100:.1f}%")
    print("==============================================\n")

    summary = {
        "global": {
            "tp": int(global_tp),
            "fn": int(global_fn),
            "tn": int(global_tn),
            "fp": int(global_fp),
            "sensitivity": global_sens,
            "specificity": global_spec,
        },
        "per_database": per_db_stats,
    }

    out_path = REPORTS_DIR / "summary_engine_operating_point_v4.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"💾 Resumen ENGINE guardado en:\n   {out_path}")


def main():
    summarize_engine()


if __name__ == "__main__":
    main()