import argparse
import json
from pathlib import Path
import sys

import wfdb
import joblib
import numpy as np

# Añadir raíz del proyecto al path
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from dea_core.qrs_module import detect_qrs_pintos
from dea_core.engine import PintosDEAEngine
from simulate_dea import extract_shock_features


def run_dea_on_record(
    rec_path: Path,
    qrs_model,
    shock_model,
    fs: float,
    win_sec: float = 8.0,
    step_sec: float = 4.0,
):
    """
    Lanza el DEA completo sobre un registro WFDB y devuelve:
      - decision final (SHOCK_ADVISED / NO_SHOCK / NO_DATA)
      - nº de ventanas analizadas
      - nº de ventanas shock
      - ratio de ventanas shock
    """
    record = wfdb.rdrecord(str(rec_path))
    sig = record.p_signal[:, 0]

    # QRS con PINTOS
    rpeaks = detect_qrs_pintos(sig, fs, qrs_model, thr=0.5564)

    engine = PintosDEAEngine(fs=fs)

    win_samp = int(win_sec * fs)
    step_samp = int(step_sec * fs)

    start = 0
    n_windows = 0
    n_shock_windows = 0
    last_state = None

    while start + win_samp <= len(sig):
        end = start + win_samp
        segment = sig[start:end]

        # R-peaks dentro de la ventana
        r_in_win = rpeaks[(rpeaks >= start) & (rpeaks < end)] - start

        # Features shock
        feats = extract_shock_features(segment, fs)
        X = feats.reshape(1, -1)
        p_shock = shock_model.predict_proba(X)[0, 1]

        state = engine.update(
            p_shock,
            segment=segment,
            rpeaks=r_in_win,
            duration_sec=win_sec,
        )
        last_state = state

        if state["window_decision"] == "SHOCK":
            n_shock_windows += 1

        n_windows += 1
        start += step_samp

    shock_ratio = n_shock_windows / (n_windows + 1e-9)

    return {
        "windows": n_windows,
        "shock_windows": n_shock_windows,
        "shock_ratio": shock_ratio,
        "final_decision": last_state["decision"] if last_state else "NO_DATA",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--db",
        type=str,
        required=True,
        help="Nombre de la base: MITBIH, INCART, NSRDB, FANTASIA, EDB, VFDB, CUDB...",
    )
    parser.add_argument(
        "--db_path",
        type=str,
        required=True,
        help="Carpeta donde están los .dat/.hea de la base",
    )
    parser.add_argument(
        "--qrs_model",
        type=str,
        required=True,
        help="Modelo PINTOS QRS para esta base",
    )
    parser.add_argument(
        "--shock_model",
        type=str,
        required=True,
        help="Modelo PINTOS-SHOCK (ej: pintos_shock_real_mix.joblib)",
    )
    parser.add_argument(
        "--fs",
        type=float,
        required=True,
        help="Frecuencia de muestreo de la base (Hz)",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.dat",
        help="Patrón de ficheros WFDB (por defecto *.dat)",
    )
    args = parser.parse_args()

    db_name = args.db.upper()
    db_path = Path(args.db_path)

    reports_dir = ROOT / "validate" / "reports"
    reports_dir.mkdir(exist_ok=True)

    out_path = reports_dir / f"base_{db_name}.json"

    print(f"📂 Base: {db_name}")
    print(f"📁 Ruta: {db_path}")
    print(f"🔍 Buscando registros con patrón: {args.pattern}")

    records = sorted(p.stem for p in db_path.glob(args.pattern))
    if not records:
        print("❌ No se han encontrado registros.")
        return

    print(f"→ Registros encontrados: {len(records)}")

    # Cargar modelos
    print("🧠 Cargando modelo QRS PINTOS...")
    qrs_model = joblib.load(args.qrs_model)

    print("🧠 Cargando modelo PINTOS-SHOCK...")
    shock_model = joblib.load(args.shock_model)

    fs = float(args.fs)

    base_summary = {
        "database": db_name,
        "n_records": 0,
        "records": [],
    }

    for rec in records:
        rec_path = db_path / rec
        print(f"\n➡️ Validando {db_name}/{rec} ...")

        res = run_dea_on_record(rec_path, qrs_model, shock_model, fs)

        base_summary["n_records"] += 1
        base_summary["records"].append(
            {
                "record": rec,
                **res,
            }
        )

        print(
            f"   ventanas={res['windows']}, "
            f"shock_win={res['shock_windows']}, "
            f"ratio={res['shock_ratio']*100:.1f} %, "
            f"final={res['final_decision']}"
        )

    with open(out_path, "w") as f:
        json.dump(base_summary, f, indent=2)

    print(f"\n💾 Informe JSON de base guardado en:\n   {out_path}")


if __name__ == "__main__":
    main()