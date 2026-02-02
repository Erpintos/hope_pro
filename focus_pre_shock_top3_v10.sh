#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Uso:"
  echo "  $0 <ruta_csv> --record <substring_record> --shocks \"368,370.7,846-852\" [--pre 5] [--only-ties]"
  echo ""
  echo "Ejemplo:"
  echo "  $0 tools/exports/e2e_v10/qtdb_7sel101_full.csv --record sel100 --shocks \"368,370.7,846-852\" --pre 5"
  exit 1
}

if [[ $# -lt 1 ]]; then usage; fi

CSV_PATH="$1"; shift

RECORD_SUB=""
SHOCKS_SPEC=""
PRE=5
ONLY_TIES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --record) RECORD_SUB="${2:-}"; shift 2;;
    --shocks) SHOCKS_SPEC="${2:-}"; shift 2;;
    --pre) PRE="${2:-5}"; shift 2;;
    --only-ties) ONLY_TIES=1; shift 1;;
    -h|--help) usage;;
    *) echo "ERROR: argumento desconocido: $1"; usage;;
  esac
done

if [[ ! -f "$CSV_PATH" ]]; then
  echo "ERROR: No existe el fichero: $CSV_PATH"
  exit 2
fi
if [[ -z "$SHOCKS_SPEC" ]]; then
  echo "ERROR: falta --shocks \"368,370.7,846-852\""
  exit 2
fi

# root del repo para importar dea_core
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR" && pwd)"
export PYTHONPATH="${PYTHONPATH:-$PROJECT_ROOT}"

export CSV_PATH
export RECORD_SUB
export SHOCKS_SPEC
export PRE
export ONLY_TIES

python <<'PY'
import os, csv, inspect, importlib, pkgutil

CSV_PATH = os.environ["CSV_PATH"]
RECORD_SUB = os.environ.get("RECORD_SUB","").strip()
SHOCKS_SPEC = os.environ["SHOCKS_SPEC"].strip()
PRE = int(os.environ.get("PRE","5"))
ONLY_TIES = int(os.environ.get("ONLY_TIES","0"))

# -----------------------------
# Detect delimiter by first line
# -----------------------------
with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
    header = f.readline()
delim = "\t" if ("\t" in header and header.count("\t") >= header.count(",")) else ","

def ffloat(x):
    try:
        if x is None: return None
        s = str(x).strip()
        if s == "": return None
        return float(s)
    except Exception:
        return None

def _coalesce(*vals):
    for v in vals:
        if v is not None:
            return v
    return None

def _safe_get(d, path, default=None):
    if not isinstance(d, dict): return default
    if path in d: return d[path]
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur

def _set_both(d, key, val):
    if val is None: return
    d[key] = val
    cur = d
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = val

def _to_float(x):
    try:
        if x is None: return None
        if isinstance(x, bool): return 1.0 if x else 0.0
        return float(x)
    except Exception:
        return None

# -----------------------------
# Translator mínimo (episodios)
# -----------------------------
def apply_survival_translator(raw, bridged):
    raw = raw or {}
    bridged = bridged or {}
    raw.setdefault("_base_metrics", {}).setdefault("sqi", {})
    raw["_base_metrics"].setdefault("df_hz", {})

    mapping = [
        ("blocks_bridged.sqi.score01", "sqi.score01"),
        ("blocks_raw._base_metrics.sqi.p_ecg_ratio", "sqi.p_ecg_ratio"),
        ("blocks_raw._base_metrics.sqi.n_qrs", "sqi.n_qrs"),
        ("blocks_raw._base_metrics.df_hz.spectral_flatness", "df_hz.spectral_flatness"),
        ("blocks_raw._base_metrics.sqi.clipping_pct", "sqi.clipping_pct"),
        ("blocks_bridged.ritmo.lpm", "ritmo.lpm"),
        ("blocks_bridged.df_hz.val", "df_hz.val"),
        ("blocks_bridged.organizacion.details.org01", "organizacion.details.org01"),
        ("blocks_bridged.organizacion.details.morph_consistency_01", "organizacion.details.morph_consistency_01"),
        ("blocks_bridged.morfologia.details.qrs_confidence_adj", "morfologia.details.qrs_confidence_adj"),
        ("blocks_bridged.morfologia.details.qrs_width_ms", "morfologia.details.qrs_width_ms"),
        ("blocks_bridged.energia.ene_pct", "energia.ene_pct"),
        ("blocks_bridged.amplitud.val", "amplitud.val"),
    ]

    for src, dest in mapping:
        val = _coalesce(
            bridged.get(src), raw.get(src),
            _safe_get(bridged, src), _safe_get(raw, src),
            _safe_get(bridged, dest), _safe_get(raw, dest),
        )
        if val is None:
            continue

        if dest in ("morfologia.details.qrs_confidence_adj", "energia.ene_pct"):
            v = _to_float(val)
            if v is not None and v > 1.0:
                val = v / 100.0

        if dest == "amplitud.val":
            v = _to_float(val)
            if v is not None:
                val = (v / 1000.0) if v > 10.0 else v

        _set_both(bridged, dest, val)
        _set_both(bridged, dest.split(".")[-1], val)

        if dest.startswith(("sqi.", "df_hz.")):
            _set_both(raw, f"_base_metrics.{dest}", val)

        if dest == "amplitud.val":
            raw["_base_metrics"]["amp_ptp_mv"] = val

    return raw, bridged

# -----------------------------
# Episodios
# -----------------------------
def discover_episode_evaluators():
    pkg = importlib.import_module("dea_core.engine_v10.episodes")
    ev = []
    for m in pkgutil.iter_modules(pkg.__path__):
        if m.name.startswith(("episode_", "episodio_")):
            mod = importlib.import_module(f"{pkg.__name__}.{m.name}")
            for n, o in vars(mod).items():
                if inspect.isfunction(o) and n.startswith("evaluate_"):
                    ev.append(o)
    return ev

ALLS = {"CENTRAL","TOL_OK","OUT","MISSING"}

def get_status(x):
    if hasattr(x, "status"):
        return str(getattr(x, "status")).upper()
    if isinstance(x, dict):
        return str(x.get("status","")).upper()
    if isinstance(x, (list, tuple)):
        for i in x:
            if isinstance(i, str) and i.upper() in ALLS:
                return i.upper()
        if len(x) >= 3:
            return str(x[2]).upper()
    return ""

def score_episode(res):
    counts = {"CENTRAL":0,"TOL_OK":0,"OUT":0,"MISSING":0}
    var_evals = getattr(res, "var_evals", []) or []
    for e in var_evals:
        st = get_status(e)
        if st in counts:
            counts[st] += 1
    score = counts["CENTRAL"] + counts["TOL_OK"]  # ENTERO (como quieres)
    return score, counts

def parse_shocks(spec: str):
    out = []
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    for p in parts:
        if "-" in p:
            a,b = p.split("-",1)
            out.append(("range", float(a), float(b)))
        else:
            out.append(("time", float(p), float(p)))
    return out

def overlaps(win_start, win_stop, a, b):
    # ventana [start, stop) intersecta con [a, b]
    if win_start is None or win_stop is None:
        return False
    return not (win_stop < a or win_start > b)

def pick_window_index(wins, a, b):
    # primera ventana que intersecta
    for idx, w in enumerate(wins):
        if overlaps(w["start_s"], w["stop_s"], a, b):
            return idx
    return None

def row_record(row):
    return (row.get("record_path") or row.get("record") or "").strip()

def get_start_stop(row):
    # usa start_s/stop_s; si no están, intenta start/stop
    s = ffloat(row.get("start_s") or row.get("start"))
    e = ffloat(row.get("stop_s") or row.get("stop"))
    return s, e

evals = discover_episode_evaluators()
shocks = parse_shocks(SHOCKS_SPEC)

# -----------------------------
# Cargar y agrupar por record
# -----------------------------
by_rec = {}

with open(CSV_PATH, newline="", encoding="utf-8", errors="replace") as f:
    reader = csv.DictReader(f, delimiter=delim)
    for row in reader:
        rec = row_record(row)
        if RECORD_SUB and (RECORD_SUB not in rec):
            continue
        s,e = get_start_stop(row)
        if rec == "" or s is None or e is None:
            continue
        by_rec.setdefault(rec, []).append({"row": row, "start_s": s, "stop_s": e})

# Ordenar por tiempo por si acaso
for rec in by_rec:
    by_rec[rec].sort(key=lambda w: w["start_s"])

if not by_rec:
    print("ERROR: no se encontraron filas para ese record/subset o faltan start_s/stop_s en el CSV.")
    raise SystemExit(2)

# -----------------------------
# Procesar cada shock spec por record
# -----------------------------
for rec, wins in by_rec.items():
    print(f"\n=== RECORD: {rec} (windows={len(wins)}) ===")

    for kind, a, b in shocks:
        idx = pick_window_index(wins, a, b)
        if idx is None:
            tag = f"{a}-{b}" if kind=="range" else f"{a}"
            print(f"\n[SHOCK_TARGET {tag}] -> NO ENCONTRADO (ninguna ventana intersecta)")
            continue

        tag = f"{a}-{b}" if kind=="range" else f"{a}"
        lo = max(0, idx - PRE)
        hi = idx  # inclusive en print
        print(f"\n[SHOCK_TARGET {tag}] ventana_match_index={idx} mostrando [{lo}..{hi}] (PRE={PRE})")

        for j in range(lo, hi+1):
            base = wins[j]["row"]
            raw = dict(base)
            bridged = dict(base)
            raw, bridged = apply_survival_translator(raw, bridged)

            scored = []
            for fn in evals:
                try:
                    sig = inspect.signature(fn)
                    kwargs = {"blocks_raw": raw, "blocks_bridged": bridged}
                    if "time_since_last_shock" in sig.parameters:
                        kwargs["time_since_last_shock"] = 999.0
                    res = fn(**kwargs)
                    if res:
                        s, c = score_episode(res)
                        scored.append((s, c, getattr(res, "name", "UNKNOWN"), getattr(res, "policy", "NONE")))
                except Exception:
                    pass

            if not scored:
                continue

            scored.sort(key=lambda x: x[0], reverse=True)
            tie = (len(scored) >= 2 and scored[0][0] == scored[1][0])
            if ONLY_TIES and not tie:
                continue

            marker = " <== MATCH" if j == idx else ""
            print(f"\n[WIN] idx={j} tie={int(tie)} start_s={wins[j]['start_s']:.3f} stop_s={wins[j]['stop_s']:.3f}{marker}")
            for k,(s,c,nm,pol) in enumerate(scored[:3], 1):
                print(f"  TOP{k}: score={int(s)} C={c['CENTRAL']} T={c['TOL_OK']} O={c['OUT']} M={c['MISSING']} {nm} [{pol}]")
PY
