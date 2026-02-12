#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
TOKEN MASTER UNIVERSO V10 (Engine V10 + IA + Rules) — CSV MINIMAL "CONTABLE"

Objetivo
- 1 línea por record en terminal: SHOCK / NO_SHOCK / ABORT:<razón>
- Si --csv: genera CSV por ventana SOLO con:
  - meta (db/record/times)
  - decisión final
  - winner_episode/policy/score
  - veto_layer (C/B/A/G) + veto_type (sin duplicados)
  - anti-vetos + streaks relevantes
  - 19 evidencias (SIN duplicados)

Notas
- Resample CANÓNICO único: scipy.signal.resample_poly -> FS=250 SIEMPRE
- Fail-fast si no hay SciPy
- Fail-fast si falta p_ens (si falta, "no se juega")
- No flattener masivo: whitelisting fijo => CSV estable (sin columnas fantasma)

Uso
  python3 tools/test_token_master_universo_v10.py --db qtdb --records sel103 --csv out_sel103.csv
  python3 tools/test_token_master_universo_v10.py --db all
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

# Engine V10 (repo)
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
# Small helpers
# -------------------------
def _validate_signal(x: np.ndarray) -> None:
    if x is None or x.size == 0:
        raise RuntimeError("ABORT:empty_signal")
    if not np.isfinite(x).all():
        raise RuntimeError("ABORT:nonfinite_signal")


def _pick_lead(rec: wfdb.Record, prefer_dsignal: bool = False) -> np.ndarray:
    """Prefer lead II/MLII if available, else first channel."""
    if prefer_dsignal and getattr(rec, "d_signal", None) is not None:
        sig = rec.d_signal
        if sig is None:
            raise RuntimeError("ABORT:d_signal_is_none")
        if sig.ndim == 2:
            return sig[:, 0].astype(np.float32, copy=False)
        return sig.astype(np.float32, copy=False)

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


def _get_path(d: Any, dotted: str, default: Any = None) -> Any:
    """Safe dotted-get for nested dicts."""
    cur = d
    for part in dotted.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            if part in cur:
                cur = cur[part]
            else:
                return default
        else:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                return default
    return cur if cur is not None else default


def _to_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, (bool, np.bool_)):
            return float(1.0 if bool(x) else 0.0)
        v = float(x)
        if not math.isfinite(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def _to_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        return int(x)
    except Exception:
        return int(default)


def _to_str(x: Any) -> str:
    try:
        return "" if x is None else str(x)
    except Exception:
        return ""


def _clamp_layer(x: Any) -> str:
    s = _to_str(x).strip().upper()
    if not s:
        return ""
    ch = s[0]
    return ch if ch in {"C", "B", "A", "G"} else ""


# -------------------------
# 19 evidencias (clean->path)
# -------------------------
EVIDENCE_MAP: List[Tuple[str, str]] = [
    # SQI (4)
    ("sqi", "blocks_bridged.sqi.score01"),
    ("p_ecg_ratio", "blocks_bridged.sqi.p_ecg_ratio"),
    ("clipping_pct", "blocks_bridged.sqi.clipping_pct"),
    ("spectral_flatness", "blocks_bridged.df_hz.spectral_flatness"),
    # ENE (2)
    ("ene01", "blocks_bridged.energia.ene01"),
    ("ene_pct", "blocks_bridged.energia.ene_pct"),
    # AMP (2)
    ("amp_val", "blocks_bridged.amplitud.val"),
    ("amp_ptp_mv", "blocks_raw._base_metrics.amp_ptp_mv"),
    # RR (5)
    ("lpm", "blocks_bridged.ritmo.lpm"),
    ("df_hz", "blocks_bridged.df_hz.val"),
    ("rr_cv", "blocks_bridged.ritmo.rr_cv"),
    ("rr_cond_entropy_01", "blocks_bridged.ritmo.rr_cond_entropy_01"),
    ("rr_short_frac", "blocks_bridged.twave.metrics.rr_short_frac"),
    # ORG (4)
    ("org01", "blocks_bridged.organizacion.details.org01"),
    ("spec_coh", "blocks_bridged.organizacion.details.spectral.score_spec_coherence"),
    ("morph_consistency_01", "blocks_bridged.organizacion.details.morph_consistency_01"),
    ("cluster_fracs_max", "blocks_bridged.organizacion.details.clusters.cluster_fracs__max"),
    # MORFO (2)
    ("qrs_width_ms", "blocks_bridged.morfologia.details.qrs_width_ms"),
    ("qrs_conf_adj", "blocks_bridged.morfologia.details.qrs_confidence_adj"),
]


# -------------------------
# Annotations (optional, CSV only)
# -------------------------
def _try_read_annotations(rec_path: str) -> Optional[wfdb.Annotation]:
    try:
        return wfdb.rdann(rec_path, "atr")
    except Exception:
        return None


def _count_ann_in_window(ann: Optional[wfdb.Annotation], start: int, stop: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ann.count": 0, "ann.vfvt_count": 0, "ann.af_count": 0}
    if ann is None:
        return out
    samp = np.asarray(ann.sample)
    mask = (samp >= start) & (samp < stop)
    if not np.any(mask):
        return out
    syms = np.asarray(ann.symbol, dtype=object)[mask]
    out["ann.count"] = int(syms.size)
    vfvt = {"VF", "VT", "VFL", "VFIB", "Vfib", "Vt"}
    out["ann.vfvt_count"] = int(np.sum([s in vfvt for s in syms]))
    out["ann.af_count"] = int(np.sum([s in {"AFIB", "AF"} for s in syms]))
    return out


# -------------------------
# DB registry
# -------------------------
def _db_registry() -> Dict[str, Dict[str, Any]]:
    return {
        "mitdb":    {"base_dir": "data/physionet/mitdb",    "glob": ["*.hea"],    "recursive": False},
        "sddb":     {"base_dir": "data/physionet/sddb",     "glob": ["*.hea"],    "recursive": False},
        "cudb":     {"base_dir": "data/physionet/cudb",     "glob": ["*.hea"],    "recursive": False},
        "incartdb": {"base_dir": "data/physionet/incartdb", "glob": ["*.hea"],    "recursive": False},
        "edb":      {"base_dir": "data/physionet/edb",      "glob": ["*.hea"],    "recursive": False},
        "nsrdb":    {"base_dir": "data/physionet/nsrdb",    "glob": ["*.hea"],    "recursive": False},
        "afdb":     {"base_dir": "data/physionet/afdb",     "glob": ["*.hea"],    "recursive": False},
        "fantasia": {"base_dir": "data/physionet/fantasia", "glob": ["*.hea"],    "recursive": False},
        "vfdb":     {"base_dir": "data/physionet/vfdb",     "glob": ["*.hea"],    "recursive": False},
        "svdb":     {"base_dir": "data/physionet/svdb",     "glob": ["*.hea"],    "recursive": False},
        "ltafdb":   {"base_dir": "data/physionet/ltafdb",   "glob": ["*.hea"],    "recursive": False},
        "nstdb":    {"base_dir": "data/physionet/nstdb",    "glob": ["*.hea"],    "recursive": False},
        "qtdb":     {"base_dir": "data/physionet/qtdb",     "glob": ["*.hea"],    "recursive": False},
        "ptbdb":    {"base_dir": "data/physionet/ptbdb/1.0.0", "glob": ["**/*.hea"], "recursive": True},
    }


def _discover_records(db_dir: str, patterns: List[str], recursive: bool) -> List[str]:
    hea_paths: List[str] = []
    for pat in patterns:
        hea_paths.extend(glob.glob(os.path.join(db_dir, pat), recursive=recursive))
    hea_paths = sorted(set(hea_paths))
    return [p[:-4] for p in hea_paths if p.endswith(".hea")]


# -------------------------
# CSV schema (fixed)
# -------------------------
def _fieldnames() -> List[str]:
    fields: List[str] = []
    # meta
    fields += ["db", "record_path", "fs", "win_sec", "hop_sec", "start_s", "stop_s"]
    fields += ["ann.count", "ann.vfvt_count", "ann.af_count"]
    # decision + winners
    fields += ["final_decision", "winner_episode", "winner_policy", "winner_score"]
    # IA / phys (mínimo auditables)
    fields += ["p_ens", "phys"]
    # veto / anti-veto
    fields += [
        "veto_layer", "veto_type",
        "veto_sqi",
        "anti_veto_martillo", "vf_confirmada", "anti_veto_vf_intermitente", "anti_veto_infiltrada",
        "override", "override_reason",
        "winner_override_name",
    ]
    # twave (control)
    fields += ["tw_susp"]

    # evidences: SOLO clean (sin duplicar paths)
    for clean, _path in EVIDENCE_MAP:
        fields.append(clean)

    # safety: no duplicates
    assert len(fields) == len(set(fields)), "CSV schema has duplicated columns"
    return fields


FIELDNAMES = _fieldnames()


# -------------------------
# Extract minimal rule fields + override name
# -------------------------
def _extract_rules_min(rules: Dict[str, Any], tw_susp: bool) -> Dict[str, Any]:
    fd = _to_str(rules.get("final_decision", rules.get("decision", ""))).strip().upper()

    override = _to_str(rules.get("override", "")).strip()  # <-- AHORA ES STRING
    override_reason = _to_str(rules.get("override_reason", "")).strip()

    out: Dict[str, Any] = {
        "final_decision": fd,
        "winner_episode": _to_str(rules.get("winner_episode", "")),
        "winner_policy": _to_str(rules.get("winner_policy", "")),
        "winner_score": _to_float(rules.get("winner_score", 0.0), 0.0),

        "veto_layer": _clamp_layer(rules.get("veto_layer", "")),
        "veto_type": _to_str(rules.get("veto_type", "")),

        "veto_sqi": bool(rules.get("veto_sqi", False)),
        "anti_veto_martillo": bool(rules.get("anti_veto_martillo", False)),
        "vf_confirmada": bool(rules.get("vf_confirmada", False)),  # <-- KEY REAL
        "anti_veto_vf_intermitente": bool(rules.get("anti_veto_vf_intermitente", False)),
        "anti_veto_infiltrada": bool(rules.get("anti_veto_infiltrada", False)),

        "override": override,
        "override_reason": override_reason,
        "tw_susp": bool(tw_susp),
    }

    # Nombre "humano" para la columna winner_override_name
    winner_override = ""
    if override:
        # Si hay override, lo mostramos SIEMPRE (aunque no haya reason)
        winner_override = f"OVERRIDE:{override}"
        if override_reason:
            winner_override += f":{override_reason}"
    else:
        veto_type = out["veto_type"].strip()
        if fd != "SHOCK" and veto_type:
            winner_override = f"VETO:{veto_type}"
        elif fd == "SHOCK":
            if out["anti_veto_martillo"]:
                winner_override = "ANTIVETO:martillo"
            elif out["vf_confirmada"]:
                winner_override = "ANTIVETO:vf_confirmada"
            elif out["anti_veto_vf_intermitente"]:
                winner_override = "ANTIVETO:vf_intermitente"
            elif out["anti_veto_infiltrada"]:
                winner_override = "ANTIVETO:infiltrada"

    out["winner_override_name"] = winner_override
    return out


def _extract_19_evidences(raw_blocks: Dict[str, Any], bridged: Dict[str, Any]) -> Dict[str, Any]:
    """Returns dict with clean keys ONLY (no path duplication)."""
    out: Dict[str, Any] = {}
    container = {"blocks_raw": raw_blocks, "blocks_bridged": bridged}
    for clean, path in EVIDENCE_MAP:
        val = _get_path(container, path, None)
        out[clean] = _to_float(val, 0.0)
    return out


# -------------------------
# Record processing
# -------------------------
def run_one_record(
    base_path: str,
    brain_ai: PintosBrainV10,
    minutes: float,
    want_csv_rows: bool,
    db_key_for_signal_pref: str,
) -> Tuple[str, Optional[List[Dict[str, Any]]]]:
    warnings.filterwarnings("ignore")

    prefer_dsignal = (db_key_for_signal_pref == "cudb")

    rec = wfdb.rdrecord(base_path, physical=not prefer_dsignal) if prefer_dsignal else wfdb.rdrecord(base_path)
    fs0 = int(getattr(rec, "fs", 0) or 0)
    ecg0 = _pick_lead(rec, prefer_dsignal=prefer_dsignal)
    _validate_signal(ecg0)

    ecg = _resample_to_250(ecg0, fs0)
    _validate_signal(ecg)
    fs = TARGET_FS

    total_samples = int(min(ecg.shape[0], minutes * 60.0 * fs))
    win_n = int(WIN_SEC * fs)
    hop_n = int(HOP_SEC * fs)
    if total_samples < win_n:
        return "ABORT:too_short", None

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
        brain_raw["p_ens"] = float(p_ens)

        raw_blocks = run_all_blocks_v10(window, fs)
        bridged = normalize_results_for_core_v10(raw_blocks)
        if not isinstance(bridged, dict) or len(bridged) == 0:
            return "ABORT:bridged_empty", None

        # ---- CORE (siempre) para obtener phys_evidence_01 ----
        core_out: Any = None
        core_err: Optional[str] = None
        try:
            try:
                core_out = pintos_core_v10(bridged, brain_raw=brain_raw)
            except TypeError:
                core_out = pintos_core_v10(bridged, brain_state=brain_raw)

            if isinstance(core_out, dict):
                if core_out.get("phys_evidence_01", None) is not None:
                    brain_raw["phys_evidence_01"] = float(core_out["phys_evidence_01"])
                elif core_out.get("phys", None) is not None:
                    brain_raw["phys_evidence_01"] = float(core_out["phys"])
        except Exception as e:
            core_err = repr(e)
            return f"ABORT:core_fail:{core_err}", None

        rules = brain_rules_core_v10(
            ecg_window=window,
            fs=float(fs),
            brain_raw=brain_raw,
            blocks_raw=raw_blocks,
            blocks_bridged=bridged,
            time_since_last_shock=float(time_since_last_shock),
        )
        if rules is None:
            rules = {"final_decision": "UNKNOWN", "override_reason": "RULES_RETURNED_NONE"}
        elif not isinstance(rules, dict):
            rules = {"final_decision": "UNKNOWN", "override_reason": f"RULES_NOT_DICT:{type(rules).__name__}"}

        fd = _to_str(rules.get("final_decision", rules.get("decision", "UNKNOWN"))).strip().upper()
        if fd == "SHOCK":
            saw_shock = True
            if not want_csv_rows:
                return "SHOCK", None

        if want_csv_rows:
            # twave suspicion (per-window; NO globals)
            tw_susp = bool(
                _get_path(bridged, "twave.suspicion_double_count", False)
                or _get_path(bridged, "twave.persistent_suspicion", False)
            )

            row: Dict[str, Any] = {k: "" for k in FIELDNAMES}
            row["fs"] = fs
            row["win_sec"] = float(WIN_SEC)
            row["hop_sec"] = float(HOP_SEC)
            row["start_s"] = float(start) / float(fs)
            row["stop_s"] = float(stop) / float(fs)

            row.update(_count_ann_in_window(ann, start, stop))
            row.update(_extract_rules_min(rules, tw_susp))

            # IA/phys
            row["p_ens"] = _to_float(brain_raw.get("p_ens", 0.0), 0.0)
            _phys_val = rules.get("phys", rules.get("phys_evidence_01", brain_raw.get("phys_evidence_01", 0.0)))
            row["phys"] = _to_float(_phys_val, 0.0)

            # evidences (clean only)
            row.update(_extract_19_evidences(raw_blocks, bridged))

            rows.append(row)

    return ("SHOCK" if saw_shock else "NO_SHOCK"), rows if want_csv_rows else None


def write_csv(out_path: str, rows: List[Dict[str, Any]]) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# -------------------------
# Main
# -------------------------
def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="all | " + " | ".join(sorted(_db_registry().keys())))
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--records", default="", help="comma-separated ids OR @file.txt. Empty => auto-discover")
    ap.add_argument("--csv", default="", help="optional output CSV path. If set, CSV includes all processed windows (minimal schema).")
    args = ap.parse_args(argv[1:])

    reg = _db_registry()
    db_key = args.db.strip().lower()
    if db_key == "all":
        dbs = sorted(reg.keys())
    else:
        if db_key not in reg:
            print(f"ABORT:invalid_db:{db_key}", file=sys.stderr)
            return 2
        dbs = [db_key]

    # strict: require scipy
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
            base_paths = []
            for rid in user_records:
                rid = rid.strip()
                if not rid:
                    continue
                cand = os.path.join(db_dir, rid)
                if os.path.exists(cand + ".hea"):
                    base_paths.append(cand)
                    continue
                hits = glob.glob(os.path.join(db_dir, "**", f"{rid}.hea"), recursive=True)
                if len(hits) == 1:
                    base_paths.append(hits[0][:-4])
                else:
                    rel = f"{db}:{rid}"
                    print(f"{rel} => ABORT:record_not_found")
                    stats["ABORT"] += 1
                    abort_reasons["ABORT:record_not_found"] = abort_reasons.get("ABORT:record_not_found", 0) + 1
            base_paths = sorted(set(base_paths))
        else:
            base_paths = _discover_records(db_dir, cfg["glob"], bool(cfg.get("recursive", False)))

        for base in base_paths:
            total_records += 1
            try:
                rel = os.path.relpath(base, os.path.abspath("data/physionet"))
            except Exception:
                rel = base

            try:
                status, rows = run_one_record(
                    base_path=base,
                    brain_ai=brain_ai,
                    minutes=float(args.minutes),
                    want_csv_rows=want_csv,
                    db_key_for_signal_pref=db,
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
                    status = f"ABORT:{type(e).__name__}:{msg}" if msg else f"ABORT:{type(e).__name__}"

                stats["ABORT"] += 1
                abort_reasons[status] = abort_reasons.get(status, 0) + 1
                print(f"{rel} => {status}")

    if want_csv:
        out_path = os.path.abspath(args.csv.strip())
        write_csv(out_path, all_csv_rows)
        print(out_path)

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