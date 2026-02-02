from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

Policy = Literal["VETO_SHOCK", "ALLOW_SHOCK", "NEUTRAL"]

@dataclass
class VarEval:
    name: str
    value: Optional[float]
    status: Literal["CENTRAL", "TOL_OK", "OUT", "RUPTURE", "MISSING"]
    weight: float
    why: str = ""

@dataclass
class EpisodeResult:
    name: str
    match_score: float                  # 0..1
    policy: Policy
    required_metrics_ok: bool
    rupture_flags: List[str] = field(default_factory=list)
    rupture_rate: float = 0.0
    explain: List[str] = field(default_factory=list)   # top-3 strings
    var_evals: List[VarEval] = field(default_factory=list)