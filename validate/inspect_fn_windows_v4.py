# dea_core/engine_sincnn_v4.py
# -*- coding: utf-8 -*-

"""
PINTOS-DEA ENGINE V4 (sin CNN pesada)
-------------------------------------

Motor de decisión de choque simplificado y clínicamente defendible basado en:
- Probabilidades de SHOCK de modelos RF/XGB/CNN (normalmente solo RF activo).
- Reglas a nivel de ventana + episodio.
- Lógica de "deuda de shock" acumulada (coste simple y coste ponderado).

Reglas principales (V1):
- Ensemble de modelos:
    p_ensemble = w_rf * p_rf + w_xgb * p_xgb + w_cnn * p_cnn
  (por ahora típicamente w_rf=1.0, w_xgb=0.0, w_cnn=0.0)

- Nivel VENTANA:
    window_shock = (p_ensemble >= p_th)
    Se requiere un mínimo de `min_consecutive_shock` ventanas consecutivas
    "window_shock" para que esa ventana se marque como "SHOCK" a nivel ventana.

- Nivel EPISODIO (paciente):
    shock_ratio = n_shock_windows / n_windows_totales

    Regla principal:
        si n_windows >= min_windows_for_decision
           y shock_ratio >= shock_ratio_th
        => decision = "SHOCK_ADVISED"

    Regla de deuda (opcional):
        Para capturar episodios con muchas ventanas de alta probabilidad
        pero ratio global justo por debajo del umbral:

        deuda_sum     = sum( max(0, p_ensemble_i - debt_p_base) * peso_i )
        deuda_weight  = sum( peso_i )
        deuda_mean    = deuda_sum / deuda_weight

        si:
           use_debt_rule = True
           y n_windows >= min_windows_for_debt
           y shock_ratio >= min_shock_ratio_for_debt
           y deuda_mean >= min_debt_mean_for_debt
        => decision = "SHOCK_ADVISED"

Valores razonables (basados en análisis multibase v4):
    p_th = 0.40
    min_consecutive_shock = 3
    min_windows_for_decision = 3
    shock_ratio_th = 0.35

    debt_p_base = 0.40
    min_shock_ratio_for_debt = 0.25
    min_windows_for_debt = 5
    min_debt_mean_for_debt = 0.20
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict


@dataclass
class PintosDEAEngineV4Config:
    fs: float
    # Pesos de modelos
    w_rf: float = 1.0
    w_xgb: float = 0.0
    w_cnn: float = 0.0

    # Thresholds a nivel de ventana / episodio
    p_th: float = 0.40               # umbral prob. ensemble por ventana
    min_consecutive_shock: int = 3   # nº mín. de ventanas SHOCK seguidas
    min_windows_for_decision: int = 3
    shock_ratio_th: float = 0.35     # ratio mín. global de ventanas SHOCK

    # Parámetros de la regla de deuda
    use_debt_rule: bool = True
    debt_p_base: float = 0.40              # base a partir de la cual "crece deuda"
    min_shock_ratio_for_debt: float = 0.25 # ratio mínimo para considerar deuda
    min_windows_for_debt: int = 5          # nº mín. de ventanas para aplicar deuda
    min_debt_mean_for_debt: float = 0.20   # deuda media mínima para disparar shock


@dataclass
class PintosDEAEngineV4State:
    # Contadores
    n_windows: int = 0
    n_shock_windows: int = 0
    consecutive_shock_windows: int = 0

    # Últimos valores
    last_p_rf: float = 0.0
    last_p_xgb: float = 0.0
    last_p_cnn: float = 0.0
    last_p_ensemble: float = 0.0

    # Decisiones
    window_shock: bool = False
    window_decision: str = "NO_SHOCK"   # "SHOCK" / "NO_SHOCK"
    decision: str = "NO_SHOCK"          # "SHOCK_ADVISED" / "NO_SHOCK"

    # Métrica global
    shock_ratio: float = 0.0

    # Deuda de shock
    debt_sum: float = 0.0
    debt_weight_sum: float = 0.0
    debt_mean: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "n_windows": int(self.n_windows),
            "n_shock_windows": int(self.n_shock_windows),
            "consecutive_shock_windows": int(self.consecutive_shock_windows),
            "shock_ratio": float(self.shock_ratio),
            "p_rf": float(self.last_p_rf),
            "p_xgb": float(self.last_p_xgb),
            "p_cnn": float(self.last_p_cnn),
            "p_ensemble": float(self.last_p_ensemble),
            "window_shock": bool(self.window_shock),
            "window_decision": self.window_decision,
            "decision": self.decision,
            "debt_sum": float(self.debt_sum),
            "debt_weight_sum": float(self.debt_weight_sum),
            "debt_mean": float(self.debt_mean),
        }


class PintosDEAEngineV4:
    """
    Motor PINTOS-DEA V4 (simplificado, sin CNN pesada).

    Uso típico:
        engine = PintosDEAEngineV4(
            fs=250,
            w_rf=1.0,
            w_xgb=0.0,
            w_cnn=0.0,
            p_th=0.40,
            min_consecutive_shock=3,
            min_windows_for_decision=3,
            shock_ratio_th=0.35,
        )

        state = engine.update(
            segment=segment,   # np.ndarray (no se usa aquí, solo por API)
            p_rf=p_rf,
            p_xgb=0.0,
            p_cnn=0.0,
            impedance_ohms=None,
            impedance_trace=None,
            cpr_active=False,
            cpr_rate_cpm=None,
            phase="ANALYSIS",
        )

        # state (dict) contiene:
        #   - window_decision: "SHOCK"/"NO_SHOCK"
        #   - decision: "SHOCK_ADVISED"/"NO_SHOCK"
        #   - shock_ratio, deuda, etc.
    """

    def __init__(
        self,
        fs: float,
        w_rf: float = 1.0,
        w_xgb: float = 0.0,
        w_cnn: float = 0.0,
        p_th: float = 0.40,
        min_consecutive_shock: int = 3,
        min_windows_for_decision: int = 3,
        shock_ratio_th: float = 0.35,
        # Parámetros de deuda (se pueden sobreescribir si quieres afinar)
        use_debt_rule: bool = True,
        debt_p_base: float = 0.40,
        min_shock_ratio_for_debt: float = 0.25,
        min_windows_for_debt: int = 5,
        min_debt_mean_for_debt: float = 0.20,
    ):
        self.config = PintosDEAEngineV4Config(
            fs=fs,
            w_rf=w_rf,
            w_xgb=w_xgb,
            w_cnn=w_cnn,
            p_th=p_th,
            min_consecutive_shock=min_consecutive_shock,
            min_windows_for_decision=min_windows_for_decision,
            shock_ratio_th=shock_ratio_th,
            use_debt_rule=use_debt_rule,
            debt_p_base=debt_p_base,
            min_shock_ratio_for_debt=min_shock_ratio_for_debt,
            min_windows_for_debt=min_windows_for_debt,
            min_debt_mean_for_debt=min_debt_mean_for_debt,
        )
        self.state = PintosDEAEngineV4State()

    # ------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------

    def reset(self) -> None:
        """Resetea todo el estado interno del episodio."""
        self.state = PintosDEAEngineV4State()

    def update(
        self,
        segment,                      # np.ndarray, no lo usamos directamente aquí pero se deja por API
        p_rf: float,
        p_xgb: float = 0.0,
        p_cnn: float = 0.0,
        impedance_ohms: Optional[float] = None,
        impedance_trace = None,
        cpr_active: bool = False,
        cpr_rate_cpm: Optional[float] = None,
        phase: str = "ANALYSIS",
    ) -> Dict:
        """
        Actualiza el motor con una nueva ventana.

        phase:
            - "ANALYSIS": fase de análisis normal (ritmo, decisión de choque).
            - En otras fases (por ahora) se devuelve el estado tal cual.
        """
        cfg = self.config
        st = self.state

        # Si no estamos en fase de análisis, no cambiamos lógica de decisión
        if phase != "ANALYSIS":
            return st.to_dict()

        # Guardar últimas probabilidades
        st.last_p_rf = float(p_rf)
        st.last_p_xgb = float(p_xgb)
        st.last_p_cnn = float(p_cnn)

        # Ensemble lineal (aunque ahora mismo solo usemos RF)
        p_ens = (
            cfg.w_rf * st.last_p_rf +
            cfg.w_xgb * st.last_p_xgb +
            cfg.w_cnn * st.last_p_cnn
        )
        # Clip por seguridad numérica
        if p_ens < 0.0:
            p_ens = 0.0
        elif p_ens > 1.0:
            p_ens = 1.0

        st.last_p_ensemble = float(p_ens)

        # --- Deuda de shock (coste acumulado y ponderado) ---
        # tasa_i = max(0, p_ens - debt_p_base)
        # monto_i = 1.0 (todas las ventanas pesan igual, por ahora)
        tasa = max(0.0, p_ens - cfg.debt_p_base)
        monto = 1.0

        st.debt_sum += tasa * monto
        st.debt_weight_sum += monto
        if st.debt_weight_sum > 0.0:
            st.debt_mean = st.debt_sum / st.debt_weight_sum
        else:
            st.debt_mean = 0.0

        # --- Nivel ventana: ¿esta ventana es "desfibrilable"? ---
        is_shock_window = p_ens >= cfg.p_th
        st.window_shock = bool(is_shock_window)

        st.n_windows += 1
        if is_shock_window:
            st.n_shock_windows += 1
            st.consecutive_shock_windows += 1
        else:
            st.consecutive_shock_windows = 0

        # Decisión a nivel ventana (más estricta: requiere mínimo N consecutivas)
        if is_shock_window and st.consecutive_shock_windows >= cfg.min_consecutive_shock:
            st.window_decision = "SHOCK"
        else:
            st.window_decision = "NO_SHOCK"

        # --- Nivel episodio ---
        if st.n_windows > 0:
            st.shock_ratio = st.n_shock_windows / float(st.n_windows)
        else:
            st.shock_ratio = 0.0

        # Regla principal de decisión
        if (
            st.n_windows >= cfg.min_windows_for_decision
            and st.shock_ratio >= cfg.shock_ratio_th
        ):
            st.decision = "SHOCK_ADVISED"

        # Regla de deuda (solo si la principal no ha disparado shock)
        elif cfg.use_debt_rule and (
            st.n_windows >= cfg.min_windows_for_debt
            and st.shock_ratio >= cfg.min_shock_ratio_for_debt
            and st.debt_mean >= cfg.min_debt_mean_for_debt
        ):
            st.decision = "SHOCK_ADVISED"

        else:
            st.decision = "NO_SHOCK"

        return st.to_dict()