from collections import deque
import numpy as np
from scipy.signal import welch
from scipy.integrate import trapezoid


class PintosDEAEngine:
    """
    Motor PINTOS-DEA v3.1 (Rhythm + Safety Layer Física)

    - Threshold RF/XGB: thr_shock.
    - Ruido: varianza alta -> NO_SHOCK (si el modelo no está muy seguro).
    - Asistolia: solo amplitud pico-pico (< asystole_amp_thr).
    - Espectro: chequeo VF/VT por bandas de potencia.
    - Persistencia: X de Y ventanas positivas.
    - Latch: una vez SHOCK_ADVISED, no se vuelve atrás.
    - Canal físico:
        * Impedancia (pads on/off / poor contact / low impedance).
        * Hook para CPR (RCP en curso) a través de parámetros opcionales.
    """

    def __init__(
        self,
        fs: float,
        # Umbral del modelo de shock (RF/XGB/híbrido)
        thr_shock: float = 0.50,
        # Guardias espectrales
        spectral_min_ratio_vf: float = 0.22,
        spectral_min_ratio_vt: float = 0.18,
        min_total_power: float = 1e-6,
        # Ruido (en mV^2)
        noisy_var_thr: float = 25.0,
        # Asistolia por amplitud (mV pico-pico)
        asystole_amp_thr: float = 0.10,
        # Persistencia X de Y
        x_persist: int = 4,
        y_persist: int = 5,
        # Rangos de impedancia considerados "seguros" (Ohmios)
        imp_min_ok: float = 40.0,
        imp_max_ok: float = 300.0,
    ):
        self.fs = float(fs)
        self.thr_shock = float(thr_shock)

        # Espectro
        self.spectral_min_ratio_vf = float(spectral_min_ratio_vf)
        self.spectral_min_ratio_vt = float(spectral_min_ratio_vt)
        self.min_total_power = float(min_total_power)

        # Física ECG
        self.noisy_var_thr = float(noisy_var_thr)
        self.asystole_amp_thr = float(asystole_amp_thr)

        # Persistencia X/Y
        self.x_persist = int(x_persist)
        self.y_persist = int(y_persist)
        self.flags = deque(maxlen=self.y_persist)

        # Impedancia
        self.imp_min_ok = float(imp_min_ok)
        self.imp_max_ok = float(imp_max_ok)

        # Estado de enclavamiento (una vez confirma shock, no vuelve atrás)
        self.shock_confirmed = False

        # Estado global
        self.state = {
            "decision": "NO_SHOCK",       # NO_SHOCK / SHOCK_ADVISED / ANALYZING / PADS_OFF / CPR_IN_PROGRESS / ...
            "window_decision": "NO_SHOCK",# SHOCK / NO_SHOCK / NO_ANALYSIS / LOCKED
            "reason": "INIT",
            "p_shock": 0.0,
            # Canal físico
            "impedance_ohms": None,
            "pads_state": "UNKNOWN",      # PADS_OK / PADS_OFF / PADS_POOR / IMPEDANCE_LOW / UNKNOWN
            "cpr_active": False,
            "cpr_rate_cpm": None,
        }

    # ---------------------------------------------------------
    # Filtros internos (ruido, espectro, asistolia)
    # ---------------------------------------------------------

    def _is_noisy(self, segment: np.ndarray) -> bool:
        seg = np.asarray(segment, dtype=float)
        if seg.size == 0:
            return False
        return np.var(seg) > self.noisy_var_thr

    def _spectral_guard(self, segment: np.ndarray) -> bool:
        sig = np.asarray(segment, dtype=float)
        if sig.size == 0:
            return False

        m = np.max(np.abs(sig))
        if (m == 0) or (not np.isfinite(m)):
            return False
        sig = sig / m

        f, Pxx = welch(sig, fs=self.fs, nperseg=min(1024, len(sig)))

        def band_power(bmin, bmax):
            msk = (f >= bmin) & (f <= bmax)
            if not np.any(msk):
                return 0.0
            return float(trapezoid(Pxx[msk], f[msk]))

        total = band_power(1.0, 30.0)
        if total < self.min_total_power:
            return False

        vf_ratio = band_power(3.0, 9.0) / total
        vt_ratio = band_power(2.0, 4.0) / total

        if vf_ratio >= self.spectral_min_ratio_vf:
            return True
        if vt_ratio >= self.spectral_min_ratio_vt:
            return True
        return False

    def _is_asystole(self, segment: np.ndarray) -> bool:
        seg = np.asarray(segment, dtype=float)
        if seg.size == 0:
            return True
        amp_pp = float(np.ptp(seg))
        return amp_pp < self.asystole_amp_thr

    # ---------------------------------------------------------
    # Impedancia y estado de parches
    # ---------------------------------------------------------

    def _classify_pads_state(self, impedance_ohms: float | None) -> str:
        """
        Clasifica la impedancia en estados de parches:
        - PADS_OFF: sin contacto (muy alta impedancia).
        - PADS_POOR: contacto pobre (algo alta).
        - IMPEDANCE_LOW: posible corto (>riesgo hardware).
        - PADS_OK: rango normal.
        - UNKNOWN: sin medida.
        """
        if impedance_ohms is None or not np.isfinite(impedance_ohms):
            return "UNKNOWN"

        z = float(impedance_ohms)

        # Muy alta → parches abiertos
        if z >= 500.0:
            return "PADS_OFF"

        # Contacto pobre pero no totalmente abierto
        if z > self.imp_max_ok:
            return "PADS_POOR"

        # Demasiado baja → posible corto o gel excesivo / puente
        if z < self.imp_min_ok:
            return "IMPEDANCE_LOW"

        return "PADS_OK"

    # ---------------------------------------------------------
    # Clasificación de ventana ECG (sin física)
    # ---------------------------------------------------------

    def _classify_window(self, p_shock: float, segment: np.ndarray) -> int:
        """
        Lógica puramente ECG.
        Devuelve:
            1 -> ventana shockeable
            0 -> no-shock
        """

        # 1. Ruido fuerte
        if self._is_noisy(segment) and p_shock < (self.thr_shock + 0.3):
            self.state["reason"] = "NOISY_SIGNAL"
            return 0

        # 2. Asistolia
        if self._is_asystole(segment):
            self.state["reason"] = "ASYSTOLE"
            return 0

        # 3. Modelo (RF / XGB / híbrido)
        if p_shock < self.thr_shock:
            self.state["reason"] = "LOW_PROBA"
            return 0

        # 4. Espectro
        if not self._spectral_guard(segment):
            self.state["reason"] = "SPECTRAL_REJECT"
            return 0

        self.state["reason"] = "OK_WINDOW_SHOCK"
        return 1

    # ---------------------------------------------------------
    # Persistencia X de Y
    # ---------------------------------------------------------

    def _x_of_y(self) -> bool:
        if len(self.flags) < self.y_persist:
            if sum(self.flags) >= self.x_persist:
                return True
            return False
        return sum(self.flags) >= self.x_persist

    # ---------------------------------------------------------
    # UPDATE PRINCIPAL
    # ---------------------------------------------------------

    def update(
        self,
        p_shock: float,
        segment: np.ndarray | None = None,
        rpeaks: np.ndarray | None = None,
        duration_sec: float = 8.0,
        impedance_ohms: float | None = None,
        cpr_active: bool = False,
        cpr_rate_cpm: float | None = None,
    ):
        """
        Parámetros:
          - p_shock: probabilidad del modelo (RF/XGB/CNN/híbrido).
          - segment: ventana ECG en mV.
          - impedance_ohms: impedancia torácica medida o simulada.
          - cpr_active: True si un detector externo ha identificado RCP.
          - cpr_rate_cpm: compresiones por minuto (si se conoce).

        Devuelve self.state con:
          - decision
          - window_decision
          - reason
          - p_shock
          - impedance_ohms, pads_state
          - cpr_active, cpr_rate_cpm
        """

        # Si ya hemos confirmado SHOCK, no cambiamos de opinión
        if self.shock_confirmed:
            self.state["p_shock"] = float(p_shock)
            self.state["window_decision"] = "LOCKED"
            self.state["decision"] = "SHOCK_ADVISED"
            self.state["reason"] = "SHOCK_LATCHED"
            self.state["impedance_ohms"] = impedance_ohms
            self.state["pads_state"] = self._classify_pads_state(impedance_ohms)
            self.state["cpr_active"] = bool(cpr_active)
            self.state["cpr_rate_cpm"] = cpr_rate_cpm
            return self.state

        # Normalizamos entrada
        if segment is None:
            segment = np.array([], dtype=float)
        segment = np.asarray(segment, dtype=float)

        self.state["p_shock"] = float(p_shock)
        self.state["impedance_ohms"] = impedance_ohms
        self.state["pads_state"] = self._classify_pads_state(impedance_ohms)
        self.state["cpr_active"] = bool(cpr_active)
        self.state["cpr_rate_cpm"] = cpr_rate_cpm

        # 1) Capa física: parches
        pads_state = self.state["pads_state"]
        if pads_state in ("PADS_OFF", "PADS_POOR", "IMPEDANCE_LOW"):
            # No analizamos ECG si la física está mal
            self.state["decision"] = pads_state
            self.state["window_decision"] = "NO_ANALYSIS"
            self.state["reason"] = pads_state
            return self.state

        # 2) Capa física: RCP en curso
        if self.state["cpr_active"]:
            # En DEAs reales se pide detener RCP para analizar
            self.state["decision"] = "CPR_IN_PROGRESS"
            self.state["window_decision"] = "NO_ANALYSIS"
            self.state["reason"] = "CPR_ACTIVE"
            return self.state

        # 3) Lógica ECG por ventana
        win_flag = self._classify_window(p_shock, segment)
        self.state["window_decision"] = "SHOCK" if win_flag == 1 else "NO_SHOCK"
        local_reason = self.state["reason"]

        # 4) Persistencia X/Y
        self.flags.append(win_flag)

        if self._x_of_y():
            self.state["decision"] = "SHOCK_ADVISED"
            self.state["reason"] = f"SHOCK_CONFIRMED ({sum(self.flags)}/{len(self.flags)})"
            self.shock_confirmed = True
        else:
            if len(self.flags) < self.y_persist:
                self.state["decision"] = "ANALYZING"
                self.state["reason"] = "BUFFER_FILLING"
            else:
                self.state["decision"] = "NO_SHOCK"
                self.state["reason"] = local_reason

        return self.state