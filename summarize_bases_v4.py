#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SUMMARIZE BASES V4
------------------
Lee los JSON de validación de:
  validate/reports/base_<DB>_v4.json

Bases esperadas:
  - VFDB, CUDB                 -> pacientes en PARADA (verdad = SHOCK)
  - MITBIH, EDB, NSRDB, FANTASIA -> pacientes VIVOS (verdad = NO_SHOCK)

Para cada registro usa:
  - shock_ratio (ventanas shock / total)
y aplica una regla de decisión simple a nivel PACIENTE:

  pred_label = 1 (SHOCK) si shock_ratio >= ratio_th
              = 0 (NO_SHOCK) en caso contrario

Con eso calcula:
  - TP, FN para bases de parada (sensibilidad)
  - TN, FP para bases de vivos (especificidad)
  - Resumen por base y resumen global.

Además guarda:
  validate/reports/summary_operating_point_v4.json
con todo el resumen y el umbral usado.
"""

from pathlib import Path
import json
import argparse

# ------------------------------------------------------------
# CONFIG: GRUPOS DE BASES
# ------------------------------------------------------------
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
    """
    Carga validate/reports/base_<DB>_v5.json.
    Devuelve el dict o None si no existe.
    """
    path = REPORTS_DIR / f"base_{db_name}_v5.json"
    if not path.exists():
        print(f"⚠️  No se encuentra el JSON para {db_name}: {path}")
        return None

    with open(path, "r") as f:
        data = json.load(f)
    return data


def summarize_bases(ratio_th: float):
    """
    Recorre todas las bases definidas en DB_GROUPS y calcula:
      - TP, FN (para bases de parada)
      - TN, FP (para bases de vivos)
      a nivel de PACIENTE (registro).
    """

    per_db_stats = {}  # db_name -> dict

    # Acumulados globales
    global_tp = global_fn = 0
    global_tn = global_fp = 0

    print("==============================================")
    print(f"  OPERATING POINT: shock_ratio >= {ratio_th:.2f}")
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
            shock_ratio = float(rec.get("shock_ratio", 0.0))
            final_decision = rec.get("final_decision", "NO_DATA")

            # Predicción por RATIO
            pred_label = 1 if shock_ratio >= ratio_th else 0

            # Comparación con la verdad (por grupo)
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

            # Debug opcional por registro (si quieres verlo, descomenta):
            # print(f"   - {rec_name}: ratio={shock_ratio:.3f}, "
            #       f"pred={'SHOCK' if pred_label==1 else 'NO_SHOCK'}, "
            #       f"engine={final_decision}")

        # Métricas por base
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

        # Acumular globales
        global_tp += tp
        global_fn += fn
        global_tn += tn
        global_fp += fp

        # Imprimir resumen de la base
        if true_label == 1:
            print(f"   -> TP={tp}, FN={fn}, Sensibilidad={sens*100:.1f}%")
        else:
            print(f"   -> TN={tn}, FP={fp}, Especificidad={spec*100:.1f}%")

        print()

    # Resumen global
    global_sens = global_tp / (global_tp + global_fn) if (global_tp + global_fn) > 0 else 0.0
    global_spec = global_tn / (global_tn + global_fp) if (global_tn + global_fp) > 0 else 0.0

    print("==============================================")
    print("  RESUMEN GLOBAL (PACIENTE)")
    print("==============================================")
    print(f"  TP={global_tp}, FN={global_fn}  -> Sensibilidad global: {global_sens*100:.1f}%")
    print(f"  TN={global_tn}, FP={global_fp}  -> Especificidad global: {global_spec*100:.1f}%")
    print("==============================================\n")

    # Guardar JSON de resumen
    summary = {
        "ratio_threshold": ratio_th,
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

    out_path = REPORTS_DIR / "summary_operating_point_v5.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"💾 Resumen guardado en:\n   {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ratio_th",
        type=float,
        default=0.60,
        help="Umbral de shock_ratio para decidir SHOCK a nivel paciente (por defecto 0.60)",
    )
    args = parser.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summarize_bases(ratio_th=args.ratio_th)


if __name__ == "__main__":
    main()
