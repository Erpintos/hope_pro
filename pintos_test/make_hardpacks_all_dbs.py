#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import wfdb

# IMPORTA TU PIPELINE (ajusta el import según tu repo)
from pintos_v10 import compute_baseline_context_v10


# =============================================================================
# Utilidades
# =============================================================================

def cpu_turbo_workers() -> int:
    try:
        n = os.cpu_count() or 2
        return max(1, n - 1)
    except Exception:
        return 1


def list_records_from_dir(db_dir: Path) -> List[str]:
    """Lista records por .hea (sin extensión)."""
    if not db_dir.exists():
        return []
    return sorted({p.stem for p in db_dir.glob("*.hea")})


def robust_percentile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.percentile(x, q))


def safe_read_segment(record_path: str, sampfrom: int, sampto: int, channels: Optional[List[int]] = None):
    """Lee un tramo de ECG de un record con wfdb."""
    try:
        sig, fields = wfdb.rdsamp(record_path, sampfrom=sampfrom, sampto=sampto, channels=channels)
        fs = float(fields["fs"])
        if sig.ndim == 2:
            x = sig[:, 0].astype(np.float32)
        else:
            x = np.asarray(sig, dtype=np.float32).reshape(-1)
        return x, fs
    except Exception:
        return None, None


# =============================================================================
# Métricas por record
# =============================================================================

def compute_record_metrics(
    record_full_path: str,
    minutes: float,
    window_sec: float,
    step_sec: float,
    max_windows: int = 5000,
) -> Dict[str, Any]:
    """
    Ejecuta baseline sobre X minutos del record y devuelve métricas “hardness”.
    """
    try:
        hdr = wfdb.rdheader(record_full_path)
        fs = float(hdr.fs)
        siglen = int(hdr.sig_len)
    except Exception as e:
        return {"ok": False, "error": "RDHEADER_FAIL", "err": repr(e)}

    sampto = min(siglen, int(minutes * 60.0 * fs))
    if sampto <= int(2.0 * fs):
        return {"ok": False, "error": "TOO_SHORT"}

    x, fs2 = safe_read_segment(record_full_path, 0, sampto, channels=[0])
    if x is None or fs2 is None:
        return {"ok": False, "error": "RDSAMP_FAIL"}

    fs = float(fs2)
    n = int(x.size)
    wlen = int(round(window_sec * fs))
    step = int(round(step_sec * fs))

    if n < wlen or wlen < 10 or step < 1:
        return {"ok": False, "error": "BAD_WINDOW_PARAMS", "n": n, "wlen": wlen, "step": step}

    levels = []
    drifts = []
    wanders = []
    invalid = 0
    fallback = 0
    phys_invalid = 0
    unusable = 0
    flags_counter: Dict[str, int] = {}

    count = 0
    for start in range(0, n - wlen + 1, step):
        win = x[start:start + wlen]
        res = compute_baseline_context_v10(win, fs)

        lvl = float(res.get("baseline_level_mv", np.nan))
        drf = float(res.get("baseline_drift_mv_s", np.nan))
        wnd = float(res.get("baseline_wander_mv", np.nan))

        levels.append(abs(lvl))
        drifts.append(abs(drf))
        wanders.append(abs(wnd))

        if not bool(res.get("is_valid", False)):
            invalid += 1

        if bool(res.get("used_fallback", False)):
            fallback += 1

        fl = res.get("flags", []) or []
        for f in fl:
            flags_counter[f] = flags_counter.get(f, 0) + 1

        if "BASELINE_PHYSICALLY_INVALID" in fl:
            phys_invalid += 1
        if "BASELINE_UNUSABLE" in fl:
            unusable += 1

        count += 1
        if count >= max_windows:
            break

    if count == 0:
        return {"ok": False, "error": "NO_WINDOWS"}

    levels = np.asarray(levels, dtype=np.float64)
    drifts = np.asarray(drifts, dtype=np.float64)
    wanders = np.asarray(wanders, dtype=np.float64)

    invalid_pct = 100.0 * invalid / count
    fallback_pct = 100.0 * fallback / count

    p95_drift = robust_percentile(drifts, 95)
    p95_wander = robust_percentile(wanders, 95)
    p99_level = robust_percentile(levels, 99)

    def nan0(v: float) -> float:
        return 0.0 if (not np.isfinite(v)) else float(v)

    score = (
        3.0 * invalid_pct +
        1.5 * fallback_pct +
        40.0 * nan0(p95_drift) +
        15.0 * nan0(p95_wander) +
        8.0 * nan0(p99_level) +
        2.0 * (100.0 * phys_invalid / count) +
        2.0 * (100.0 * unusable / count)
    )

    return {
        "ok": True,
        "windows": count,
        "invalid_pct": float(invalid_pct),
        "fallback_pct": float(fallback_pct),
        "p95_abs_drift": float(p95_drift),
        "p95_abs_wander": float(p95_wander),
        "p99_abs_level": float(p99_level),
        "phys_invalid_pct": float(100.0 * phys_invalid / count),
        "unusable_pct": float(100.0 * unusable / count),
        "score": float(score),
        "top_flags": sorted(flags_counter.items(), key=lambda kv: kv[1], reverse=True)[:10],
    }


# =============================================================================
# Worker
# =============================================================================

def worker_task(task: Tuple[str, str, float, float, float, int]) -> Tuple[str, str, Dict[str, Any]]:
    db_name, record_full_path, minutes, window_sec, step_sec, max_windows = task
    rec_name = Path(record_full_path).name
    try:
        m = compute_record_metrics(
            record_full_path=record_full_path,
            minutes=minutes,
            window_sec=window_sec,
            step_sec=step_sec,
            max_windows=max_windows,
        )
        return db_name, rec_name, m
    except Exception as e:
        return db_name, rec_name, {
            "ok": False,
            "error": "WORKER_EXCEPTION",
            "err": repr(e),
            "traceback": traceback.format_exc(),
        }


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description="Discover HARD records across multiple PhysioNet DBs using baseline_context_v10.")
    ap.add_argument("--root", type=str, default="../data/physionet", help="Root dir that contains mitdb/edb/vfdb/etc.")
    ap.add_argument("--dbs", type=str, default="mitdb,edb,cudb,vfdb,nstdb,ltafdb,sddb,svdb",
                    help="Comma list of db folder names under root.")
    ap.add_argument("--minutes", type=float, default=10.0, help="Minutes per record to score (default 10).")
    ap.add_argument("--window", type=float, default=4.0, help="Window seconds (default 4).")
    ap.add_argument("--step", type=float, default=4.0, help="Step seconds (default 4).")
    ap.add_argument("--topk", type=int, default=10, help="Top-K hard records per DB.")
    ap.add_argument("--max_windows", type=int, default=5000, help="Max windows per record (safety).")
    ap.add_argument("--workers", type=int, default=0, help="Workers (0 = turbo CPU-1).")
    ap.add_argument("--out_json", type=str, default="hard_records.json", help="Output JSON (solo OK topk).")
    ap.add_argument("--out_txt", type=str, default="hard_records.txt", help="Output TXT.")
    ap.add_argument("--out_all_json", type=str, default="results_all.json", help="Output JSON (OK + FAIL).")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    dbs = [d.strip() for d in args.dbs.split(",") if d.strip()]
    workers = args.workers if args.workers > 0 else cpu_turbo_workers()

    tasks: List[Tuple[str, str, float, float, float, int]] = []
    inventory: Dict[str, List[str]] = {}
    for db in dbs:
        db_dir = root / db
        recs = list_records_from_dir(db_dir)
        inventory[db] = recs
        for r in recs:
            record_full_path = str(db_dir / r)
            tasks.append((db, record_full_path, args.minutes, args.window, args.step, args.max_windows))

    if not tasks:
        print("No tasks found. Check --root and --dbs.")
        return

    print("==========================================================================================")
    print("HARDPACK DISCOVERY – BASELINE CONTEXT V10")
    print(f"root={root}")
    print(f"dbs={dbs}")
    print(f"minutes={args.minutes} | window={args.window}s | step={args.step}s | topk={args.topk}")
    print(f"workers={workers} | tasks={len(tasks)}")
    print("==========================================================================================")

    from multiprocessing import Pool

    results_by_db: Dict[str, List[Dict[str, Any]]] = {db: [] for db in dbs}

    with Pool(processes=workers) as pool:
        for db_name, rec_name, metrics in pool.imap_unordered(worker_task, tasks, chunksize=1):
            results_by_db[db_name].append({"record": rec_name, **metrics})

    # Guarda TODO (OK + FAIL) para depurar
    payload_all = {
        "config": {
            "root": str(root),
            "dbs": dbs,
            "minutes": args.minutes,
            "window": args.window,
            "step": args.step,
            "topk": args.topk,
            "workers": workers,
            "max_windows": args.max_windows,
        },
        "results_all": results_by_db,
    }
    Path(args.out_all_json).write_text(json.dumps(payload_all, indent=2), encoding="utf-8")

    # Filtra OK y rankea topk
    hardpacks: Dict[str, List[Dict[str, Any]]] = {}
    for db in dbs:
        rows = results_by_db[db]
        ok = [r for r in rows if r.get("ok", False)]
        fail = [r for r in rows if not r.get("ok", False)]

        ok_sorted = sorted(ok, key=lambda r: r.get("score", -1.0), reverse=True)
        hardpacks[db] = ok_sorted[: args.topk]

        print(f"\n--- {db} --- records={len(inventory.get(db, []))} scored_ok={len(ok)} failed={len(fail)}")

        # imprime top errores si no hay OK
        if len(ok) == 0 and len(fail) > 0:
            # cuenta por "error"
            errc: Dict[str, int] = {}
            for r in fail:
                e = r.get("error", "UNKNOWN_FAIL")
                errc[e] = errc.get(e, 0) + 1
            top = sorted(errc.items(), key=lambda kv: kv[1], reverse=True)[:5]
            print("Top FAIL reasons:", ", ".join([f"{k}:{v}" for k, v in top]))
            # muestra 1 ejemplo con traceback si existe
            ex = next((r for r in fail if r.get("error") == "WORKER_EXCEPTION"), None)
            if ex is not None:
                print("Example WORKER_EXCEPTION:", ex.get("err"))
                tb = ex.get("traceback", "")
                if tb:
                    print(tb[:900])

        for i, r in enumerate(hardpacks[db], 1):
            print(f"{i:02d}. {r['record']} | score={r['score']:.2f} | invalid={r['invalid_pct']:.1f}% | "
                  f"fallback={r['fallback_pct']:.1f}% | p95drift={r['p95_abs_drift']:.4f} | "
                  f"p95wander={r['p95_abs_wander']:.4f} | p99lvl={r['p99_abs_level']:.4f}")

    payload = {"config": payload_all["config"], "hardpacks": hardpacks}
    Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # TXT simple
    lines = []
    for db in dbs:
        recs = [r["record"] for r in hardpacks[db]]
        lines.append(f"{db}: " + ",".join(recs))
    Path(args.out_txt).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n==========================================================================================")
    print(f"✅ JSON (topk OK): {args.out_json}")
    print(f"✅ JSON (all)    : {args.out_all_json}")
    print(f"✅ TXT           : {args.out_txt}")
    print("==========================================================================================")


if __name__ == "__main__":
    main()