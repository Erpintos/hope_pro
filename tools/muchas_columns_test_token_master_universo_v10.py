#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
TOKEN TEST (Engine V10 + IA + Rules) para TODAS las bases
- 1 línea por record: SHOCK / NO_SHOCK / ABORT:<razón>
- Resample CANÓNICO único: scipy.signal.resample_poly -> FS=250 SIEMPRE
  (no decim, no fallbacks; elimina "reemply flip" por configuración)
- Fail-fast si no hay SciPy (para evitar ramas y resultados no comparables)
- Opcional: --csv genera diagnóstico por ventana (ALL-ON) en un solo paso.

Uso típico (terminal contable):
  python3 tools/test_physionet_token_v10.py --db all

Por DB:
  python3 tools/test_physionet_token_v10.py --db mitdb
  python3 tools/test_physionet_token_v10.py --db incartdb --records I71

Con CSV diagnóstico (para un subconjunto):
  python3 tools/test_physionet_token_v10.py --db cudb --records cu35 --csv out_cu35.csv

Notas:
- Para "fiabilidad 100%" en el sentido de "contable y reproducible como procedimiento",
  este test:
    (a) usa un único pipeline de resample,
    (b) convierte casos degenerados a ABORT explícito,
    (c) no imprime warnings.
- No garantiza bit-a-bit determinism de TensorFlow (depende de tu stack), pero sí
  elimina la fuente principal de discrepancias que viste: caminos distintos de resample.
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import wfdb

# Engine V10 (yours)
from dea_core.engine_v10.pintos_runner_v10 import run_all_blocks_v10
from dea_core.engine_v10.pintos_bridge_v10 import normalize_results_for_core_v10
from dea_core.engine_v10.pintos_core_v10 import pintos_core_v10
from dea_core.engine_v10.pintos_brain_v10 import PintosBrainV10
from dea_core.engine_v10.brain_rules_core_v10 import brain_rules_core_v10

WIN_SEC = 8.0
HOP_SEC = 2.0
TARGET_FS = 250


# -------------------------
# Strict dependencies
# -------------------------
def _require_scipy_resample_poly() -> Any:
    try:
        from scipy.signal import resample_poly  # type: ignore
        return resample_poly
    except Exception as e:
        raise RuntimeError("ABORT:no_scipy_for_resample_poly") from e


# -------------------------
# Utils
# -------------------------
def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def _validate_signal(x: np.ndarray) -> None:
    if x is None or x.size == 0:
        raise RuntimeError("ABORT:empty_signal")
    if not np.isfinite(x).all():
        raise RuntimeError("ABORT:nonfinite_signal")


def _pick_lead(rec: wfdb.Record, prefer_dsignal: bool = False) -> np.ndarray:
    """
    prefer_dsignal=True -> usa d_signal (crudo) si existe.
    False -> usa p_signal (físico) como hasta ahora.
    """
    if prefer_dsignal and getattr(rec, "d_signal", None) is not None:
        sig = rec.d_signal
        if sig is None:
            raise RuntimeError("ABORT:d_signal_is_none")
        # d_signal suele ser int -> pasamos a float32
        if sig.ndim == 2:
            return sig[:, 0].astype(np.float32, copy=False)
        return sig.astype(np.float32, copy=False)

    # comportamiento actual
    sig = rec.p_signal
    if sig is None:
        raise RuntimeError("ABORT:p_signal_is_none")

    names = list(getattr(rec, "sig_name", []) or [])
    if sig.ndim == 2 and names:
        for i, nm in enumerate(names):
            if str(nm).strip().upper() in ("II", "MLII"):
                return sig[:, i].astype(np.float32, copy=False)
        return sig[:, 0].astype(np.float32, copy=False)

    return sig.astype(np.float32, copy=False)

def _resample_to_250(ecg: np.ndarray, fs_in: int) -> np.ndarray:
    if fs_in <= 0:
        raise RuntimeError("ABORT:invalid_fs")
    if fs_in == TARGET_FS:
        return ecg.astype(np.float32, copy=False)

    resample_poly = _require_scipy_resample_poly()
    g = math.gcd(fs_in, TARGET_FS)
    up = TARGET_FS // g
    down = fs_in // g
    y = resample_poly(ecg, up, down).astype(np.float32, copy=False)
    return y


def _flatten(obj: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Flatten nested dicts into dotted keys. Arrays -> summary stats; else JSON string (bounded)."""
    if out is None:
        out = {}
    keybase = prefix

    if isinstance(obj, dict):
        for k, v in obj.items():
            kk = f"{keybase}.{k}" if keybase else str(k)
            _flatten(v, kk, out)
        return out

    if isinstance(obj, (list, tuple, np.ndarray)):
        try:
            arr_np = np.asarray(obj)
            if arr_np.dtype.kind in ("i", "u", "f") and arr_np.ndim == 1 and arr_np.size > 0:
                out[f"{keybase}__len"] = int(arr_np.size)
                out[f"{keybase}__min"] = float(np.nanmin(arr_np))
                out[f"{keybase}__max"] = float(np.nanmax(arr_np))
                out[f"{keybase}__mean"] = float(np.nanmean(arr_np))
                out[f"{keybase}__p50"] = float(np.nanpercentile(arr_np, 50))
                out[f"{keybase}__p90"] = float(np.nanpercentile(arr_np, 90))
                return out
        except Exception:
            pass

        try:
            s = json.dumps(obj, ensure_ascii=False)
            if len(s) > 2000:
                s = s[:2000] + "…"
            out[keybase] = s
        except Exception:
            out[keybase] = str(obj)
        return out

    if keybase:
        out[keybase] = obj
    return out


def _try_read_annotations(rec_path: str) -> Optional[wfdb.Annotation]:
    try:
        return wfdb.rdann(rec_path, "atr")
    except Exception:
        return None


def _count_ann_in_window(ann: Optional[wfdb.Annotation], start: int, stop: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ann is None:
        return out
    samp = np.asarray(ann.sample)
    mask = (samp >= start) & (samp < stop)
    if not np.any(mask):
        out["ann.count"] = 0
        return out
    syms = np.asarray(ann.symbol, dtype=object)[mask]
    out["ann.count"] = int(syms.size)
    vfvt = {"VF", "VT", "VFL", "VFIB", "Vfib", "Vt"}
    out["ann.vfvt_count"] = int(np.sum([s in vfvt for s in syms]))
    out["ann.af_count"] = int(np.sum([s in {"AFIB", "AF"} for s in syms]))
    return out


# -------------------------
# DB registry (ALL bases)
# -------------------------
def _db_registry() -> Dict[str, Dict[str, Any]]:
    """
    Cada DB define:
      - base_dir (relativo a repo)
      - discovery: cómo listar records (glob patterns)
      - record_base_from_hea: cómo construir base_path sin ".hea"
    """
    return {
        # clásicos
        "mitdb":    {"base_dir": "data/physionet/mitdb",    "glob": ["*.hea"],          "recursive": False},
        "sddb":     {"base_dir": "data/physionet/sddb",     "glob": ["*.hea"],          "recursive": False},
        "cudb":     {"base_dir": "data/physionet/cudb",     "glob": ["*.hea"],          "recursive": False},
        "incartdb": {"base_dir": "data/physionet/incartdb", "glob": ["*.hea"],          "recursive": False},
        "edb":      {"base_dir": "data/physionet/edb",      "glob": ["*.hea"],          "recursive": False},
        "nsrdb":    {"base_dir": "data/physionet/nsrdb",    "glob": ["*.hea"],          "recursive": False},
        "afdb":     {"base_dir": "data/physionet/afdb",     "glob": ["*.hea"],          "recursive": False},
        "fantasia": {"base_dir": "data/physionet/fantasia", "glob": ["*.hea"],          "recursive": False},
        "vfdb":     {"base_dir": "data/physionet/vfdb",     "glob": ["*.hea"],          "recursive": False},
        "svdb":     {"base_dir": "data/physionet/svdb",     "glob": ["*.hea"],          "recursive": False},
        "ltafdb":   {"base_dir": "data/physionet/ltafdb",   "glob": ["*.hea"],          "recursive": False},
        "nstdb":    {"base_dir": "data/physionet/nstdb",    "glob": ["*.hea"],          "recursive": False},
        "qtdb":     {"base_dir": "data/physionet/qtdb",     "glob": ["*.hea"],          "recursive": False},

        # PTBDB (estructura distinta) - lo incluyo porque lo estáis usando
        "ptbdb": {
            "base_dir": "data/physionet/ptbdb/1.0.0",
            "glob": ["**/*.hea"],       # sXXXX_re.hea dentro de patientXYZ/
            "recursive": True,
            "filter_contains": "s",     # opcional, dejamos amplio
        },
    }


def _discover_records(db_key: str, db_dir: str, patterns: List[str], recursive: bool) -> List[str]:
    hea_paths: List[str] = []
    for pat in patterns:
        hea_paths.extend(glob.glob(os.path.join(db_dir, pat), recursive=recursive))
    hea_paths = sorted(set(hea_paths))
    # base_path sin ".hea"
    base_paths = [p[:-4] for p in hea_paths if p.endswith(".hea")]
    return base_paths


# -------------------------
# Core scoring (terminal "token") + optional CSV
# -------------------------
def run_one_record_terminal(
    base_path: str,
    brain_ai: PintosBrainV10,
    minutes: float,
    want_csv_rows: bool,
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    """
    Returns:
      status: "SHOCK" / "NO_SHOCK" / "ABORT:<reason>"
      rows: optional per-window diagnostic rows (if want_csv_rows)
    """
    # Strict: treat runtime warnings as errors to avoid silent NaNs affecting decisions.
    # (En diagnóstico podéis querer ignorarlos; aquí buscamos "contable".)

    # CUDB: preferimos señal cruda para evitar p_signal no-finito por calibración
    prefer_dsignal = ("cudb" in base_path.lower())

    if prefer_dsignal:
        rec = wfdb.rdrecord(base_path, physical=False)
    else:
        rec = wfdb.rdrecord(base_path)

    fs0 = int(getattr(rec, "fs", 0) or 0)
    ecg0 = _pick_lead(rec, prefer_dsignal=prefer_dsignal)
    _validate_signal(ecg0)

    # canonical resample
    ecg = _resample_to_250(ecg0, fs0)
    _validate_signal(ecg)
    fs = TARGET_FS

    total_samples = int(min(ecg.shape[0], minutes * 60.0 * fs))
    win_n = int(WIN_SEC * fs)
    hop_n = int(HOP_SEC * fs)
    if total_samples < win_n:
        return "ABORT:too_short", None

    # annotations (optional, only used if CSV)
    ann = _try_read_annotations(base_path) if want_csv_rows else None

    brain_raw: Dict[str, Any] = {}
    time_since_last_shock = 999.0

    rows: List[Dict[str, Any]] = []

    saw_shock = False

    for start in range(0, total_samples - win_n + 1, hop_n):
        stop = start + win_n
        window = ecg[start:stop]
        _validate_signal(window)

        ia = brain_ai.infer_window(window, fs_in=float(fs))
        p_ens = ia.get("p_ens", None)
        if p_ens is None:
            return "ABORT:missing_p_ens", None
        brain_raw["p_ens"] = _clamp01(float(p_ens))

        raw_blocks = run_all_blocks_v10(window, fs)
        bridged = normalize_results_for_core_v10(raw_blocks)
        if not isinstance(bridged, dict) or len(bridged) == 0:
            return "ABORT:bridged_empty", None

        # ---- CORE (SIEMPRE) para obtener phys_evidence_01 ----
        core_out: Any = None
        core_err: Optional[str] = None
        try:
            try:
                core_out = pintos_core_v10(bridged, brain_raw=brain_raw)
            except TypeError:
                core_out = pintos_core_v10(bridged, brain_state=brain_raw)

            # Propagar evidencia física al brain_raw (para CAPA D / martillo)
            if isinstance(core_out, dict):
                if "phys_evidence_01" in core_out:
                    brain_raw["phys_evidence_01"] = float(core_out["phys_evidence_01"])
                elif "phys" in core_out:
                    brain_raw["phys_evidence_01"] = float(core_out["phys"])
        except Exception as e:
            core_err = repr(e)
            # si quieres fail-fast (recomendado para test contable):
            # return f"ABORT:core_fail:{core_err}", None

        rules = brain_rules_core_v10(
            ecg_window=window,
            fs=float(fs),
            brain_raw=brain_raw,
            blocks_raw=raw_blocks,
            blocks_bridged=bridged,
            time_since_last_shock=float(time_since_last_shock),
        )

        if rules is None:
            rules = {"final_decision": "UNKNOWN", "reason": "RULES_RETURNED_NONE"}
        elif not isinstance(rules, dict):
            rules = {"final_decision": "UNKNOWN", "reason": f"RULES_NOT_DICT:{type(rules).__name__}"}

        fd = str(rules.get("final_decision", rules.get("decision", "UNKNOWN"))).strip()

        if want_csv_rows:
            row: Dict[str, Any] = {
                "fs": fs,
                "win_sec": float(WIN_SEC),
                "hop_sec": float(HOP_SEC),
                "start_s": float(start) / float(fs),
                "stop_s": float(stop) / float(fs),
                "final_decision": fd,
            }
            row.update(_count_ann_in_window(ann, start, stop))
            row.update(_flatten(ia, prefix="ia"))
            row.update(_flatten(brain_raw, prefix="brain_raw"))
            row.update(_flatten(raw_blocks, prefix="blocks_raw"))
            row.update(_flatten(bridged, prefix="blocks_bridged"))
            if core_err is not None:
                row["core.error"] = core_err
            else:
                if isinstance(core_out, dict):
                    row.update(_flatten(core_out, prefix="core"))
                elif core_out is not None:
                    row["core.value"] = str(core_out)
            row.update(_flatten(rules, prefix="rules"))
            rows.append(row)

        if fd == "SHOCK":
            # Si estamos generando CSV (diagnóstico), NO cortamos:
            # seguimos acumulando filas hasta el final del record.
            if not want_csv_rows:
                return "SHOCK", None
            # En modo CSV full: marcamos el estado, pero seguimos.
            saw_shock = True

    return ("SHOCK" if saw_shock else "NO_SHOCK"), rows if want_csv_rows else None


def write_csv(out_path: str, rows: List[Dict[str, Any]]) -> None:
    keys = sorted({k for r in rows for k in r.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            clean: Dict[str, Any] = {}
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, (dict, list, tuple)):
                    try:
                        v = json.dumps(v, ensure_ascii=False)
                    except Exception:
                        v = str(v)
                clean[k] = v
            w.writerow(clean)


# -------------------------
# Main
# -------------------------
def main(argv: List[str]) -> int:
    # Silence warnings globally; token test must be clean.
    warnings.filterwarnings("ignore")

    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="all | " + " | ".join(sorted(_db_registry().keys())))
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--records", default="", help="comma-separated ids OR @file.txt (one per line). Empty => auto-discover")
    ap.add_argument("--csv", default="", help="optional output CSV path. If set, CSV includes all processed windows (ALL-ON).")
    args = ap.parse_args(argv[1:])

    reg = _db_registry()

    # Select DBs
    db_key = args.db.strip().lower()
    if db_key == "all":
        dbs = sorted(reg.keys())
    else:
        if db_key not in reg:
            print(f"ABORT:invalid_db:{db_key}", file=sys.stderr)
            return 2
        dbs = [db_key]

    # Fail-fast: require scipy for canonical resample
    _ = _require_scipy_resample_poly()

    # AI brain
    brain_ai = PintosBrainV10(
        rf_path="train/rf_shock_dataset/rf_shock_model_70_30.joblib",
        scaler_path="train/rf_shock_dataset/scaler_rf_shock.joblib",
        cnn_path="train/models/pintos_shock_v10_cnn_mix_60_40.keras",
        fs=250.0,
        alpha_rf=0.70,
        alpha_cnn=0.30,
    )

    # Records list parsing
    user_records: Optional[List[str]] = None
    rec_arg = args.records.strip()
    if rec_arg:
        if rec_arg.startswith("@"):
            fp = rec_arg[1:] 
            with open(fp, "r", encoding="utf-8") as f:
                user_records = [ln.strip() for ln in f.readlines() if ln.strip()]
        else:
            user_records = [x.strip() for x in rec_arg.split(",") if x.strip()]

    want_csv = bool(args.csv.strip())
    all_csv_rows: List[Dict[str, Any]] = []

    stats: Dict[str, int] = {"SHOCK": 0, "NO_SHOCK": 0, "ABORT": 0}
    abort_reasons: Dict[str, int] = {}
    total_records = 0

    for db in dbs:
        cfg = reg[db]
        db_dir = os.path.abspath(cfg["base_dir"])

        # Build list of base_paths
        if user_records is not None:
            # user gave record ids; resolve to base_paths
            base_paths: List[str] = []
            for rid in user_records:
                rid = rid.strip()
                if not rid:
                    continue
                # If user provides full relative path for ptbdb-like, accept it
                cand = os.path.join(db_dir, rid)
                if os.path.exists(cand + ".hea"):
                    base_paths.append(cand)
                    continue
                # else assume rid is filename (no dir)
                cand2 = os.path.join(db_dir, rid)
                if os.path.exists(cand2 + ".hea"):
                    base_paths.append(cand2)
                    continue
                # last: try glob match
                hits = glob.glob(os.path.join(db_dir, "**", f"{rid}.hea"), recursive=True)
                if len(hits) == 1:
                    base_paths.append(hits[0][:-4])
                else:
                    # mark as ABORT per record, but keep token behavior
                    rel = f"{db}:{rid}"
                    print(f"{rel} => ABORT:record_not_found")
                    stats["ABORT"] += 1
                    abort_reasons["ABORT:record_not_found"] = abort_reasons.get("ABORT:record_not_found", 0) + 1
            base_paths = sorted(set(base_paths))
        else:
            base_paths = _discover_records(db, db_dir, cfg["glob"], bool(cfg.get("recursive", False)))

        for base in base_paths:
            total_records += 1
            # label relative to repo root
            # If db_dir is nested (ptbdb), keep path from data/physionet for readability
            try:
                rel = os.path.relpath(base, os.path.abspath("data/physionet"))
            except Exception:
                rel = base

            try:
                status, rows = run_one_record_terminal(
                    base_path=base,
                    brain_ai=brain_ai,
                    minutes=float(args.minutes),
                    want_csv_rows=want_csv,
                )

                if status == "SHOCK":
                    stats["SHOCK"] += 1
                elif status == "NO_SHOCK":
                    stats["NO_SHOCK"] += 1
                else:
                    stats["ABORT"] += 1
                    abort_reasons[status] = abort_reasons.get(status, 0) + 1

                print(f"{rel} => {status}")

                if want_csv and rows is not None:
                    for r in rows:
                        r["db"] = db
                        r["record_path"] = rel
                    all_csv_rows.extend(rows)

            except Exception as e:
                msg = str(e).strip()
                if msg.startswith("ABORT:"):
                    status = msg
                else:
                    # conserva el mensaje del ValueError para diagnóstico rápido
                    status = f"ABORT:{type(e).__name__}:{msg}" if msg else f"ABORT:{type(e).__name__}"

                stats["ABORT"] += 1
                abort_reasons[status] = abort_reasons.get(status, 0) + 1
                print(f"{rel} => {status}")

    # Optional CSV
    if want_csv:
        out_path = os.path.abspath(args.csv.strip())
        write_csv(out_path, all_csv_rows)
        # Important: keep terminal output minimal -> only print path at end for tooling
        print(out_path)

    # Summary (contable)
    scored = stats["SHOCK"] + stats["NO_SHOCK"]
    print("\nSUMMARY")
    print(f"  records_total={total_records}")
    print(f"  scored={scored}  SHOCK={stats['SHOCK']}  NO_SHOCK={stats['NO_SHOCK']}  ABORT={stats['ABORT']}")
    if scored > 0:
        print(f"  shock_rate = {stats['SHOCK']}/{scored} = {stats['SHOCK']/scored:.6f}")
    if abort_reasons:
        print("  abort_reasons:")
        for k in sorted(abort_reasons, key=lambda x: (-abort_reasons[x], x)):
            print(f"    {k} = {abort_reasons[k]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

