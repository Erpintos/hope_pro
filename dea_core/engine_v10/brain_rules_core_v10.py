# --- NUEVO BRAIN (APARIENCIA) V10 ---

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import importlib
import pkgutil

MIN_EVIDENCE_HITS = 7
ALLOW_STREAK_TO_SHOCK = 5

_EP_EVALUATORS_CACHE: Optional[List[Tuple[str, str, Any]]] = None
# cada item: (ep_name, ep_policy, evaluate_fn)


def _discover_episode_evaluators_v10() -> List[Tuple[str, str, Any]]:
    evaluators: List[Tuple[str, str, Any]] = []
    pkg_name = "dea_core.engine_v10.episodes"
    try:
        pkg = importlib.import_module(pkg_name)
        for m in pkgutil.iter_modules(pkg.__path__):
            if m.name.startswith(("episode_", "episodio_")):
                mod = importlib.import_module(f"{pkg_name}.{m.name}")

                ep_name = getattr(mod, "EP_NAME", m.name)
                cfg = getattr(mod, "CFG", {}) or {}
                ep_policy = cfg.get("policy", "NEUTRAL")

                for name, obj in vars(mod).items():
                    if callable(obj) and name.startswith("evaluate_"):
                        evaluators.append((ep_name, ep_policy, obj))
    except Exception:
        pass

    return evaluators


def _extract_status(x: Any) -> str:
    if hasattr(x, "status"):
        return str(getattr(x, "status")).upper()
    if isinstance(x, dict):
        return str(x.get("status", "")).upper()
    if isinstance(x, (list, tuple)) and len(x) >= 3:
        return str(x[2]).upper()
    return ""


def episode_similarity_score(res: Any) -> Tuple[int, int, int, int]:
    """
    Score PONDERADO ENTERO por igualdad:
      - CENTRAL suma 1
      - TOL_OK suma 1
      - OUT/MISSING suman 0 (pero se contabilizan)
    Devuelve: (score, central, tol, out)
    """
    var_evals = getattr(res, "var_evals", []) or []
    central = 0
    tol = 0
    out = 0

    for e in var_evals:
        st = _extract_status(e)
        if st == "CENTRAL":
            central += 1
        elif st == "TOL_OK":
            tol += 1
        elif st in ("OUT", "MISSING"):
            out += 1

    score = central + tol
    return score, central, tol, out


def pick_winner_episode(results: List[Any]) -> Tuple[Optional[Any], int, int, int, int]:
    """
    Winner = episodio con mayor (central+tol) si >= MIN_EVIDENCE_HITS
    Devuelve: winner, score, central, tol, out
    """
    best = None
    best_score = 0
    best_central = 0
    best_tol = 0
    best_out = 0

    for r in results:
        score, central, tol, out = episode_similarity_score(r)
        if score < MIN_EVIDENCE_HITS:
            continue

        if score > best_score:
            best = r
            best_score = score
            best_central = central
            best_tol = tol
            best_out = out

    if best is None:
        return None, 0, 0, 0, 0

    return best, best_score, best_central, best_tol, best_out


def brain_rules_core_v10(
    ecg_window: Any,
    fs: float,
    brain_raw: Optional[Dict[str, Any]] = None,
    blocks_raw: Optional[Dict[str, Any]] = None,
    blocks_bridged: Optional[Dict[str, Any]] = None,
    time_since_last_shock: float = 999.0,
    **kwargs,
) -> Dict[str, Any]:
    """
    Cerebro por apariencia:
      - evalúa episodios
      - winner por score = central+tol (>=7)
      - streak ALLOW 5 => SHOCK
    """
    global _EP_EVALUATORS_CACHE

    brain_raw = brain_raw or {}
    state = brain_raw.setdefault("state", {})
    allow_streak = int(state.get("allow_streak", 0))

    # Si no hay bloques, intenta auto-ensamblado (best-effort)
    if blocks_raw is None or blocks_bridged is None:
        try:
            from dea_core.engine_v10.pintos_runner_v10 import run_all_blocks_v10
            from dea_core.engine_v10.pintos_bridge_v10 import normalize_results_for_core_v10

            raw = run_all_blocks_v10(ecg_window, fs)
            brid = normalize_results_for_core_v10(raw)
            blocks_raw = blocks_raw or raw
            blocks_bridged = blocks_bridged or brid
        except Exception:
            blocks_raw = blocks_raw or {}
            blocks_bridged = blocks_bridged or {}

    # Cache evaluadores
    if _EP_EVALUATORS_CACHE is None:
        _EP_EVALUATORS_CACHE = _discover_episode_evaluators_v10()

    # Eval episodios
    episode_results: List[Any] = []
    for (ep_name, ep_policy, fn) in _EP_EVALUATORS_CACHE:
        try:
            res = fn(blocks_raw=blocks_raw, blocks_bridged=blocks_bridged)

            # por si el episodio no rellena policy bien
            if getattr(res, "policy", None) in (None, "", "NEUTRAL"):
                try:
                    res.policy = ep_policy
                except Exception:
                    pass

            # por si el episodio no rellena name bien
            if getattr(res, "name", None) in (None, "", "UNKNOWN"):
                try:
                    res.name = ep_name
                except Exception:
                    pass

            episode_results.append(res)
        except Exception:
            continue

    winner, score, central, tol, out = pick_winner_episode(episode_results)

    if winner is None:
        allow_streak = 0
        final_decision = "NO_MATCH"
        winner_episode = None
        winner_policy = "NEUTRAL"
    else:
        winner_episode = getattr(winner, "name", None)
        winner_policy = getattr(winner, "policy", "NEUTRAL")

        if winner_policy == "ALLOW_SHOCK":
            allow_streak += 1
        else:
            allow_streak = 0

        final_decision = "SHOCK" if allow_streak >= ALLOW_STREAK_TO_SHOCK else "NO_SHOCK"

    state["allow_streak"] = allow_streak

    return {
        "final_decision": final_decision,
        "winner_episode": winner_episode,
        "winner_policy": winner_policy,
        "winner_score": int(score),      # ENTERO
        "central_hits": int(central),
        "tol_hits": int(tol),
        "out_hits": int(out),
        "allow_streak": int(allow_streak),
    }
