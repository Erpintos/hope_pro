#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Uso:"
  echo "  $0 <ruta_universo.tsv|.csv> [--only-ties]"
  echo ""
  echo "Ejemplos:"
  echo "  $0 ./outputs/universo_v10.tsv --only-ties"
  echo "  $0 ./outputs/universo_v10.tsv"
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

CSV_PATH="$1"
ONLY_TIES=0
if [[ "${2:-}" == "--only-ties" ]]; then
  ONLY_TIES=1
fi

if [[ ! -f "$CSV_PATH" ]]; then
  echo "ERROR: No existe el fichero: $CSV_PATH"
  exit 2
fi

# Asegurar import del repo (dea_core.*) desde la raíz del proyecto
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR" && pwd)"   # asumiendo que el .sh está en hope_pro/
export PYTHONPATH="${PYTHONPATH:-$PROJECT_ROOT}"

export CSV_PATH
export ONLY_TIES

python <<'PY'
import os
import csv
import inspect
import importlib
import pkgutil

CSV_PATH = os.environ["CSV_PATH"]
ONLY_TIES = int(os.environ.get("ONLY_TIES", "0"))

# -----------------------------
# Delimitador auto: .csv => ',' ; si no => '\t'
# -----------------------------
delim = "\t"
if CSV_PATH.lower().endswith(".csv"):
    delim = ","

# -----------------------------
# Utils
# -----------------------------
def _coalesce(*vals):
    for v in vals:
        if v is not None:
            return v
    return None

def _safe_get(d, path, default=None):
    if not isinstance(d, dict):
        return default
    if path in d:
        return d[path]
    cur = d
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur

def _set_both(d, key, val):
    if val is None:
        return
    d[key] = val
    cur = d
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = val

def _to_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, bool):
            return 1.0 if x else 0.0
        return float(x)
    except Exception:
        return None

# -----------------------------
# Translator mínimo (solo lo que usan episodios)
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
            bridged.get(src),
            raw.get(src),
            _safe_get(bridged, src),
            _safe_get(raw, src),
            _safe_get(bridged, dest),
            _safe_get(raw, dest),
        )
        if val is None:
            continue

        # Normalizaciones puntuales (si viene 0..100 => 0..1)
        if dest in ("morfologia.details.qrs_confidence_adj", "energia.ene_pct"):
            v = _to_float(val)
            if v is not None and v > 1.0:
                val = v / 100.0

        if dest == "amplitud.val":
            v = _to_float(val)
            if v is not None:
                # uV->mV si viene enorme
                val = (v / 1000.0) if v > 10.0 else v

        # Inyectar donde miran episodios
        _set_both(bridged, dest, val)
        _set_both(bridged, dest.split(".")[-1], val)

        # Inyectar a raw._base_metrics para SQI/DF
        if dest.startswith(("sqi.", "df_hz.")):
            _set_both(raw, f"_base_metrics.{dest}", val)

        # Extra: amp_ptp_mv legacy
        if dest == "amplitud.val":
            raw["_base_metrics"]["amp_ptp_mv"] = val

    return raw, bridged

# -----------------------------
# Descubrir episodios (evaluate_*)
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

# -----------------------------
# Scoring ENTERO: score = CENTRAL + TOL_OK
# -----------------------------
ALLS = {"CENTRAL", "TOL_OK", "OUT", "MISSING"}

def get_status(x):
    if hasattr(x, "status"):
        return str(getattr(x, "status")).upper()
    if isinstance(x, dict):
        return str(x.get("status", "")).upper()
    if isinstance(x, (list, tuple)):
        # intenta pillar un string status
        for i in x:
            if isinstance(i, str) and i.upper() in ALLS:
                return i.upper()
        if len(x) >= 3:
            return str(x[2]).upper()
    return ""

def score_episode(res):
    counts = {"CENTRAL": 0, "TOL_OK": 0, "OUT": 0, "MISSING": 0}
    var_evals = getattr(res, "var_evals", []) or []
    for e in var_evals:
        st = get_status(e)
        if st in counts:
            counts[st] += 1
    score = counts["CENTRAL"] + counts["TOL_OK"]
    return score, counts

# -----------------------------
# MAIN LOOP
# -----------------------------
evals = discover_episode_evaluators()

def _get_row_val(row, key, default="NA"):
    v = row.get(key, default)
    return v if v not in (None, "") else default

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter=delim)

    n = 0
    ties = 0
    evaluated = 0

    for row in reader:
        n += 1

        raw = dict(row)
        bridged = dict(row)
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
                # silencio total: no ensucia terminal
                pass

        if not scored:
            continue

        evaluated += 1
        scored.sort(key=lambda x: x[0], reverse=True)

        tie = (len(scored) >= 2 and scored[0][0] == scored[1][0])
        if ONLY_TIES and not tie:
            continue
        if tie:
            ties += 1

        rec = _get_row_val(row, "record_path", "NA")
        st = _get_row_val(row, "start_s", "NA")
        sp = _get_row_val(row, "stop_s", "NA")

        print(f"\n[WIN] win={n} tie={int(tie)} record={rec} start_s={st} stop_s={sp}")
        for i, (s, c, nm, pol) in enumerate(scored[:3], 1):
            print(
                f"  TOP{i}: score={int(s)} "
                f"C={int(c['CENTRAL'])} T={int(c['TOL_OK'])} O={int(c['OUT'])} M={int(c['MISSING'])} "
                f"{nm} [{pol}]"
            )

    print(f"\nDONE windows_total={n} windows_evaluated={evaluated} ties={ties}")
PY
