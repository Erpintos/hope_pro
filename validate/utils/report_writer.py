import json
import csv
from pathlib import Path
from datetime import datetime

def save_json(report: dict, path: str | Path):
    path = Path(path)
    with open(path, "w") as f:
        json.dump(report, f, indent=4)

def save_csv(report: dict, path: str | Path):
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for k, v in report.items():
            writer.writerow([k, v])

def new_report(base, record):
    return {
        "timestamp": datetime.now().isoformat(),
        "base": base,
        "record": record,
        "windows_total": None,
        "windows_shock": None,
        "shock_ratio": None,
        "decision": None,
        "reason": None,
        "qrs_detected": None,
        "notes": "",
    }