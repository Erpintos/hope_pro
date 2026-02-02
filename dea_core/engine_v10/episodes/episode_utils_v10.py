from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import math

def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}

def get_path(d: Dict[str, Any], path: str) -> Optional[float]:
    """
    path estilo:
      - "blocks_bridged.sqi.score01"
      - "blocks_raw._base_metrics.sqi.p_ecg_ratio"
    """
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    try:
        v = float(cur)
    except Exception:
        return None
    if not math.isfinite(v):
        return None
    return v

def in_range(v: float, lo: float, hi: float) -> bool:
    return (v >= lo) and (v <= hi)

def clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))

def explain_line(var: str, v: Optional[float], msg: str) -> str:
    if v is None:
        return f"{var}: MISSING ({msg})"
    return f"{var}: {v:.4g} ({msg})"