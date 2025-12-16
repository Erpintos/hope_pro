#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import numpy as np
import wfdb

from pintos_v10 import compute_baseline_context_v10

MITDB_CANDIDATE_DIRS = [
    os.path.join("..", "data", "physionet", "mitdb"),
    "mitdb",
    os.path.join("..", "mitdb"),
    os.path.join("..", "..", "data", "physionet", "mitdb"),
]

SMALLPACK_RECORDS = [
    ("100", "NSR limpio"),
    ("105", "NSR + ruido"),
    ("108", "Ritmo rápido"),
    ("207", "Arritmia ventricular"),
    ("209", "Arritmia supraventricular"),
    ("213", "Mixto"),
    ("231", "Ritmo raro 1"),
    ("232", "Ritmo raro 2"),
]

CHANNEL = 0
WINDOW_SEC = 4.0
STEP_SEC = 4.0
OUT_CSV = "smallpack_baseline_v10.csv"

def _sanity_row(row):
    def bad(x, lim):
        try:
            x = float(x)
            return (not np.isfinite(x)) or (abs(x) > lim)
        except Exception:
            return True

    if bad(row["baseline_level_mv"], 5.0) or bad(row["baseline_drift_mv_s"], 2.0) or bad(row["baseline_wander_mv"], 2.0):
        row["is_valid"] = 0
        # fuerza valores neutros para no contaminar
        row["baseline_level_mv"] = np.nan
        row["baseline_drift_mv_s"] = np.nan
        row["baseline_wander_mv"] = np.nan
        flags = row.get("flags", "")
        row["flags"] = (flags + "|BASELINE_ROW_INSANE").strip("|")
    return row


def find_mitdb_dir():
    for d in MITDB_CANDIDATE_DIRS:
        if os.path.isdir(d):
            return d
    return None


def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default


def normalize_flags(flags):
    if isinstance(flags, str):
        return [f for f in flags.split("|") if f]
    if isinstance(flags, (list, tuple)):
        return [str(f) for f in flags if str(f)]
    return []


def main():
    DB_DIR = find_mitdb_dir()
    if DB_DIR is None:
        raise FileNotFoundError(
            "❌ No se encontró MITDB en ninguna ruta candidata.\n"
            "   Descárgala con wfdb.dl_database('mitdb', dl_dir='mitdb')"
        )

    print("\n" + "=" * 90)
    print("RUN SMALLPACK – BASELINE CONTEXT V10")
    print(f"DB_DIR={DB_DIR}")
    print(f"window={WINDOW_SEC}s | step={STEP_SEC}s | out={OUT_CSV}")
    print("=" * 90)

    rows = []

    for rec_name, desc in SMALLPACK_RECORDS:
        rec_path = os.path.join(DB_DIR, rec_name)

        try:
            rec = wfdb.rdrecord(rec_path)
        except Exception as e:
            print(f"[SKIP] {rec_name}: error lectura ({e})")
            continue

        fs = safe_float(rec.fs)
        if fs <= 0:
            print(f"[SKIP] {rec_name}: fs inválido")
            continue

        x = rec.p_signal[:, CHANNEL].astype(np.float32)
        n = x.size

        win = int(WINDOW_SEC * fs)
        step = int(STEP_SEC * fs)

        if n < win:
            print(f"[SKIP] {rec_name}: señal corta")
            continue

        tag_counts = {}
        flag_counts = {}
        valid = 0
        total = 0

        for start in range(0, n - win + 1, step):
            w = x[start:start + win]
            t0 = start / fs

            res = compute_baseline_context_v10(w, fs)

            tag = str(res.get("baseline_tag", "unknown"))
            flags_list = normalize_flags(res.get("flags", []))
            is_valid = bool(res.get("is_valid", False))
            used_fallback = bool(res.get("used_fallback", False))

            tag_counts[tag] = tag_counts.get(tag, 0) + 1
            for f in flags_list:
                flag_counts[f] = flag_counts.get(f, 0) + 1

            valid += int(is_valid)
            total += 1

            rows.append({
                "record": rec_name,
                "description": desc,
                "t0_s": round(t0, 2),
                "baseline_level_mv": res.get("baseline_level_mv", float("nan")),
                "baseline_drift_mv_s": res.get("baseline_drift_mv_s", float("nan")),
                "baseline_wander_mv": res.get("baseline_wander_mv", float("nan")),
                "baseline_tag": tag,
                "is_valid": int(is_valid),
                "used_fallback": int(used_fallback),
                "flags": "|".join(flags_list),
            })

        print("\n" + "-" * 90)
        print(f"{rec_name} – {desc}")
        print(f"fs={fs:.1f}Hz | windows={total} | valid={100*valid/max(1,total):.1f}%")
        print("Tags:", ", ".join(f"{k}:{v}" for k, v in tag_counts.items()))
        if flag_counts:
            print("Flags:", ", ".join(f"{k}:{v}" for k, v in flag_counts.items()))
        else:
            print("Flags: -")

    if rows:
        with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        print("\n" + "=" * 90)
        print(f"✅ CSV generado: {OUT_CSV} ({len(rows)} filas)")
        print("=" * 90)
    else:
        print("\n⚠️ No se generaron datos.")


if __name__ == "__main__":
    main()