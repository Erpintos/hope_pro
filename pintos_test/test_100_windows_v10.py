#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import csv
import random
import argparse
from typing import List, Dict, Any, Optional

import numpy as np

import wfdb
from scipy.signal import resample_poly


# =============================================================================
# 0) IMPORT MOTOR (robusto)
# =============================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

def _import_engine():
    """
    Intenta varias rutas de import, según cómo tengas empaquetado pintos_v10.
    """
    try:
        from pintos_v10 import compute_metrics_v10  # type: ignore
        return compute_metrics_v10
    except Exception:
        pass

    try:
        from pintos_v10.pintos_v10 import compute_metrics_v10  # type: ignore
        return compute_metrics_v10
    except Exception:
        pass

    try:
        from pintos_v10.core import compute_metrics_v10  # type: ignore
        return compute_metrics_v10
    except Exception:
        pass

    raise ImportError(
        "No puedo importar compute_metrics_v10.\n"
        "- O bien exporta compute_metrics_v10 en pintos_v10/__init__.py\n"
        "- O el archivo debe ser pintos_v10/pintos_v10.py\n"
        "- O pintos_v10/core.py"
    )

compute_metrics_v10 = _import_engine()


# =============================================================================
# 1) HELPERS
# =============================================================================

def safe_get(d: Dict[str, Any], path: List[str], default=None):
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def mean(xs) -> float:
    xs = [float(x) for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")

def p50(xs) -> float:
    xs = [float(x) for x in xs if np.isfinite(x)]
    return float(np.percentile(xs, 50.0)) if xs else float("nan")

def p95(xs) -> float:
    xs = [float(x) for x in xs if np.isfinite(x)]
    return float(np.percentile(xs, 95.0)) if xs else float("nan")

def in_range(x: float, lo: float, hi: float) -> bool:
    return np.isfinite(x) and (lo <= x <= hi)

def in01(x: float) -> bool:
    return in_range(x, 0.0, 1.0)

def _find_wfdb_records(db_dir: str) -> List[str]:
    """
    Devuelve lista de 'record base path' (sin .hea) para wfdb.rdsamp().
    Busca .hea en árbol.
    """
    records: List[str] = []
    for root, _, files in os.walk(db_dir):
        for fn in files:
            if fn.endswith(".hea"):
                records.append(os.path.join(root, fn[:-4]))
    return sorted(list(set(records)))

def _pick_channel(sig: np.ndarray) -> np.ndarray:
    """
    Elige canal con mayor RMS (evita canal muerto).
    sig: (N, ch)
    """
    if sig.ndim == 1:
        return sig.astype(np.float32)
    rms = np.sqrt(np.mean(sig.astype(np.float64) ** 2, axis=0) + 1e-12)
    ch = int(np.argmax(rms))
    return sig[:, ch].astype(np.float32)

def _resample_if_needed(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if fs_in <= 0 or fs_out <= 0:
        return x
    if abs(fs_in - fs_out) < 1e-6:
        return x

    # ratio racional estable
    from fractions import Fraction
    frac = Fraction(fs_out / fs_in).limit_denominator(2000)
    up, down = frac.numerator, frac.denominator

    y = resample_poly(x, up, down)
    return np.asarray(y, dtype=np.float32)

def _window_signal(x: np.ndarray, win_n: int, step_n: int, max_wins: int) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    n = int(x.size)
    if n < win_n:
        return out
    count = 0
    for s in range(0, n - win_n + 1, step_n):
        out.append(x[s:s + win_n].copy())
        count += 1
        if count >= max_wins:
            break
    return out


# =============================================================================
# 2) LOADER
# =============================================================================

def load_candidate_windows(
    db_dir: str,
    fs_target: float,
    win_sec: float,
    step_sec: float,
    max_wins_per_rec: int,
    limit_records: Optional[int] = None
) -> List[np.ndarray]:

    if not os.path.isdir(db_dir):
        raise RuntimeError(f"DB_DIR no existe o no es carpeta: {db_dir}")

    records = _find_wfdb_records(db_dir)
    if not records:
        raise RuntimeError(
            f"No encuentro .hea en: {db_dir}\n"
            f"-> Usa --db-dir apuntando a una carpeta con .hea (por ejemplo mitbih/).\n"
            f"-> O exporta env PINTOS_DB_DIR."
        )

    if limit_records is not None and limit_records > 0:
        records = records[:limit_records]

    win_n = int(round(win_sec * fs_target))
    step_n = int(round(step_sec * fs_target))
    if win_n <= 0 or step_n <= 0:
        raise RuntimeError("WIN_SEC/STEP_SEC inválidos")

    windows: List[np.ndarray] = []
    for rec in records:
        try:
            sig, fields = wfdb.rdsamp(rec)
            sig = np.asarray(sig, dtype=np.float32)
            fs_in = float(fields.get("fs", fs_target))

            x = _pick_channel(sig)
            x = _resample_if_needed(x, fs_in, fs_target)

            windows.extend(_window_signal(x, win_n, step_n, max_wins_per_rec))
        except Exception:
            continue

    return windows


# =============================================================================
# 3) VALIDACIÓN SANITY (lo que quieres)
# =============================================================================

def _sanity_checks(row: Dict[str, Any]) -> List[str]:
    """
    Devuelve lista de errores de sanity por ventana.
    No aborta el script; acumula fallos para inspección.
    """
    errs: List[str] = []

    # 0..1
    for k in ["noise_index", "hf_ratio", "lf_ratio", "sfm", "noise_van",
              "sqi", "sqi_struct_raw", "sqi_struct",
              "lpm_conf", "df_conf", "df_rel_power"]:
        if not np.isfinite(row[k]):
            errs.append(f"{k}=NON_FINITE")
        else:
            # hf_ratio/lf_ratio pueden ser >1 en casos raros si hay bugs; deben ser 0..1
            if k in ("hf_ratio", "lf_ratio", "sfm", "noise_van", "noise_index",
                     "sqi", "sqi_struct_raw", "sqi_struct", "lpm_conf", "df_conf", "df_rel_power"):
                if not in01(float(row[k])):
                    errs.append(f"{k}=OUT_OF_[0,1]({row[k]})")

    # spec 0..100
    if not np.isfinite(row["spec_4_10"]) or not (0.0 <= float(row["spec_4_10"]) <= 100.0):
        errs.append(f"spec_4_10=OUT_OF_[0,100]({row['spec_4_10']})")

    # amplitudes >=0
    if (not np.isfinite(row["amp_ptp"])) or (float(row["amp_ptp"]) < 0.0):
        errs.append(f"amp_ptp=NEG_OR_NON_FINITE({row['amp_ptp']})")
    if (not np.isfinite(row["amp_rms"])) or (float(row["amp_rms"]) < 0.0):
        errs.append(f"amp_rms=NEG_OR_NON_FINITE({row['amp_rms']})")

    # lpm en rango si es plausible
    if np.isfinite(row["lpm"]) and float(row["lpm"]) > 0.0:
        if not (10.0 <= float(row["lpm"]) <= 300.0):
            errs.append(f"lpm=OUT_OF_[10,300]({row['lpm']})")

    # df_hz en rango si >0
    if np.isfinite(row["df_hz"]) and float(row["df_hz"]) > 0.0:
        if not (0.4 <= float(row["df_hz"]) <= 12.0):
            errs.append(f"df_hz=OUT_OF_[0.4,12]({row['df_hz']})")

    # sampen típico 0..3 (tu engine lo clipea)
    if (not np.isfinite(row["sampen"])) or not (0.0 <= float(row["sampen"]) <= 3.0):
        errs.append(f"sampen=OUT_OF_[0,3]({row['sampen']})")

    # consistencia global_valid vs valid_metrics_count (si el motor aplica esa regla)
    gv = bool(row["global_valid"])
    vcnt = int(row["valid_metrics_count"])
    if gv and vcnt < 3:
        errs.append(f"global_valid=True_but_valid_metrics_count={vcnt}")
    if (not gv) and vcnt >= 3:
        errs.append(f"global_valid=False_but_valid_metrics_count={vcnt}")

    return errs


# =============================================================================
# 4) MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", type=str, default=os.environ.get("PINTOS_DB_DIR", ""),
                    help="Ruta raíz con .hea/.dat (WFDB). Alternativa: env PINTOS_DB_DIR")
    ap.add_argument("--fs", type=float, default=250.0, help="FS objetivo para el motor (resample si hace falta)")
    ap.add_argument("--n", type=int, default=100, help="Número de ventanas a muestrear")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--win-sec", type=float, default=8.0)
    ap.add_argument("--step-sec", type=float, default=8.0)
    ap.add_argument("--max-wins-per-rec", type=int, default=50)
    ap.add_argument("--limit-records", type=int, default=0, help="0 = sin límite")
    ap.add_argument("--out", type=str, default="pintos_v10_test100.csv")
    ap.add_argument("--fail-fast", action="store_true", help="Si hay sanity errors, aborta al primero")
    args = ap.parse_args()

    if not args.db_dir:
        raise RuntimeError("Falta --db-dir o env PINTOS_DB_DIR apuntando a una carpeta con .hea")

    random.seed(args.seed)
    np.random.seed(args.seed)

    windows = load_candidate_windows(
        db_dir=args.db_dir,
        fs_target=float(args.fs),
        win_sec=float(args.win_sec),
        step_sec=float(args.step_sec),
        max_wins_per_rec=int(args.max_wins_per_rec),
        limit_records=(int(args.limit_records) if int(args.limit_records) > 0 else None),
    )

    if len(windows) < int(args.n):
        raise RuntimeError(
            f"Necesito {args.n} ventanas, tengo {len(windows)}.\n"
            f"Sube --max-wins-per-rec o baja --win-sec/--step-sec o apunta a más registros."
        )

    idxs = random.sample(range(len(windows)), int(args.n))

    rows: List[Dict[str, Any]] = []
    sanity_failures: List[Dict[str, Any]] = []

    for i, idx in enumerate(idxs):
        w = np.asarray(windows[idx], dtype=np.float32).ravel()
        res = compute_metrics_v10(w, float(args.fs))

        row = {
            "id": i,
            "src_idx": idx,
            "n": int(w.size),

            "global_valid": bool(res.get("global_valid", False)),
            "valid_metrics_count": int(res.get("valid_metrics_count", 0)),

            # NOISE
            "noise_index": float(safe_get(res, ["noise", "noise_index"], 0.0)),
            "noise_cat": str(safe_get(res, ["noise", "category"], "UNK")),
            "hf_ratio": float(safe_get(res, ["noise", "hf_ratio"], 0.0)),
            "lf_ratio": float(safe_get(res, ["noise", "lf_ratio"], 0.0)),
            "sfm": float(safe_get(res, ["noise", "spectral_flatness"], 1.0)),
            "noise_van": float(safe_get(res, ["noise", "van_index"], 0.0)),

            # SQI
            "sqi": float(safe_get(res, ["sqi", "sqi"], 0.0)),
            "sqi_struct_raw": float(safe_get(res, ["sqi", "sqi_struct_raw"], 0.0)),
            "sqi_struct": float(safe_get(res, ["sqi", "sqi_struct"], 0.0)),

            # LPM
            "lpm": float(safe_get(res, ["lpm", "lpm"], 0.0)),
            "lpm_conf": float(safe_get(res, ["lpm", "confidence"], 0.0)),

            # DF
            "df_hz": float(safe_get(res, ["df", "df_hz"], 0.0)),
            "df_conf": float(safe_get(res, ["df", "df_confidence"], 0.0)),
            "df_rel_power": float(safe_get(res, ["df", "df_rel_power"], 0.0)),
            "df_tag": str(safe_get(res, ["df", "df_tag"], "UNK")),

            # SPEC
            "spec_4_10": float(safe_get(res, ["spec", "spec_power_4_10"], 0.0)),

            # AMP
            "amp_ptp": float(safe_get(res, ["amp", "amp_ptp_mv"], 0.0)),
            "amp_rms": float(safe_get(res, ["amp", "amp_rms_mv"], 0.0)),

            # INSTABILITY
            "inst_van": float(safe_get(res, ["instability", "van_index"], 0.0)),

            # SAMPEN
            "sampen": float(safe_get(res, ["sampen", "sampen"], 0.0)),

            # RPM (EDR)
            "rpm": float(safe_get(res, ["edr", "rpm"], 0.0)),
            "rpm_conf": float(safe_get(res, ["edr", "edr_confidence"], 0.0)),
        }

        errs = _sanity_checks(row)
        if errs:
            fail = {"id": i, "src_idx": idx, "errors": ";".join(errs)}
            sanity_failures.append(fail)
            if args.fail_fast:
                raise RuntimeError(f"SANITY_FAIL: {fail}")

        rows.append(row)

    # CSV principal
    cols = list(rows[0].keys())
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    # CSV de fallos sanity (si hay)
    out_fail = os.path.splitext(args.out)[0] + "_sanity_failures.csv"
    if sanity_failures:
        with open(out_fail, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=["id", "src_idx", "errors"])
            wr.writeheader()
            wr.writerows(sanity_failures)

    # ===========================
    # RESUMEN: “da lo que tiene que dar”
    # ===========================
    cats: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cats.setdefault(r["noise_cat"], []).append(r)

    # métricas clave para ver distribución
    keys = {
        "noise_index": "noise_index",
        "sqi": "sqi",
        "lpm": "lpm",
        "lpm_conf": "lpm_conf",
        "df_hz": "df_hz",
        "df_conf": "df_conf",
        "spec_4_10": "spec_4_10",
        "amp_ptp": "amp_ptp",
        "inst_van": "inst_van",
        "sampen": "sampen",
        "rpm": "rpm",
        "rpm_conf": "rpm_conf",
    }

    print("\n=== TEST V10 (SANITY + DISTRIBUCIÓN) ===")
    print(f"DB_DIR: {args.db_dir}")
    print(f"FS_TARGET: {float(args.fs)}  WIN: {float(args.win_sec)}s  STEP: {float(args.step_sec)}s")
    print(f"N: {len(rows)}")
    print(f"CSV: {args.out}")

    if sanity_failures:
        print(f"SANITY_FAILS: {len(sanity_failures)}  -> {out_fail}")
    else:
        print("SANITY_FAILS: 0")

    # global validity
    gv = [1.0 if r["global_valid"] else 0.0 for r in rows]
    vcnt = [float(r["valid_metrics_count"]) for r in rows]
    print(f"%global_valid: {100.0 * mean(gv):.1f}%   mean_valid_metrics_count: {mean(vcnt):.2f}")

    print("\n--- Distribución global (min / p50 / p95 / max) ---")
    for name, k in keys.items():
        xs = [float(r[k]) for r in rows if np.isfinite(r[k])]
        if not xs:
            print(f"{name:10s}: (sin datos)")
            continue
        print(
            f"{name:10s}: "
            f"{min(xs):8.3f} / {p50(xs):8.3f} / {p95(xs):8.3f} / {max(xs):8.3f}"
        )

    print("\n--- Resumen por noise.category ---")
    for c, items in sorted(cats.items(), key=lambda kv: len(kv[1]), reverse=True):
        gv_c = [1.0 if it["global_valid"] else 0.0 for it in items]
        print(
            f"{c:8s} n={len(items):3d}  "
            f"%global_valid={100*mean(gv_c):5.1f}  "
            f"mean_noise={mean([it['noise_index'] for it in items]):.3f}  "
            f"mean_sqi={mean([it['sqi'] for it in items]):.3f}  "
            f"mean_lpm={mean([it['lpm'] for it in items]):.1f}  "
            f"mean_df={mean([it['df_hz'] for it in items]):.2f}  "
            f"mean_spec={mean([it['spec_4_10'] for it in items]):.1f}  "
            f"mean_amp_ptp={mean([it['amp_ptp'] for it in items]):.3f}  "
            f"mean_van={mean([it['inst_van'] for it in items]):.3f}  "
            f"mean_sampen={mean([it['sampen'] for it in items]):.3f}  "
            f"mean_rpm={mean([it['rpm'] for it in items]):.1f}"
        )


if __name__ == "__main__":
    main()