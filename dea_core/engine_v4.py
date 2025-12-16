from collections import deque
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Literal

import numpy as np
from scipy.signal import welch
from scipy.integrate import trapezoid
from scipy.stats import entropy


DecisionType = Literal[
    "NO_SHOCK",
    "SHOCK_ADVISED",
    "ANALYZING",
    "PADS_OFF",
    "PADS_POOR",
    "IMPEDANCE_LOW",
    "IMPEDANCE_CRITICAL",
    "CPR_IN_PROGRESS",
    "HUMIDITY_LOCK",
    "POST_RECOVERY",
    "SHOCK_ABORTED",
]

WindowDecisionType = Literal[
    "NO_SHOCK",
    "SHOCK",
    "NO_ANALYSIS",
    "LOCKED",
]

RhythmClass = Literal[
    "FV_COARSE",
    "FV_FINE",
    "VT_MONO",
    "VT_POLY",
    "ORG_NARROW",
    "ORG_WIDE",
    "ASYSTOLE",
    "ARTEFACT",
    "UNKNOWN",
]


@dataclass
class PintosDEAStateV4:
    # Decisiones globales
    decision: DecisionType = "NO_SHOCK"
    window_decision: WindowDecisionType = "NO_SHOCK"
    reason: str = "INIT"

    # Probabilidades de modelo
    p_rf: float = 0.0
    p_xgb: float = 0.0
    p_cnn: float = 0.0
    p_fused: float = 0.0

    # Clasificación de ritmo (Dim 1 + 2)
    rhythm_class: RhythmClass = "UNKNOWN"

    # Métricas matemáticas (Dim 3)
    total_power: float = 0.0
    vf_ratio: float = 0.0
    vt_ratio: float = 0.0
    spec_entropy: float = 0.0
    amp_pp: float = 0.0

    # Canal físico / impedancia (Dim 4)
    impedance_ohms: Optional[float] = None
    pads_state: str = "UNKNOWN"  # PADS_OK / PADS_OFF / PADS_POOR / IMPEDANCE_LOW / IMPEDANCE_CRITICAL
    respiration_detected: bool = False
    respiration_confidence: float = 0.0
    cpr_active: bool = False
    cpr_rate_cpm: Optional[float] = None
    humidity_risk: bool = False
    barrier_skin: bool = False  # cremas/tatuajes

    # Fusión visual/espectral (Dim 5–6) – hooks
    cnn_ready: bool = False
    spectrogram_used: bool = False

    # Estados internos
    persist_flags: int = 0
    persist_total: int = 0
    shock_latched: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


class PintosDEAEngineV4:
    """
    Motor PINTOS-DEA v4.0

    Integra 6 dimensiones:
      1) Dominio tiempo / visual (taxonomía de ritmos).
      2) Morfología cuantitativa (pendiente, regularidad, amplitud).
      3) Núcleo matemático (espectro, entropía, persistencia X/Y).
      4) Contexto físico por impedancia (respiración, RCP, humedad, barreras).
      5) Fusión visual + espectral (hooks CNN + espectrograma).
      6) Correlación multimodal (consistencia entre todas las capas).

    Notas:
      - CNN aún no entrenada → p_cnn puede ir a 0.0 sin romper nada.
      - XGB opcional → peso 0.0 si no se quiere usar.
      - El Safety Interlock (aborto de carga) se hace vía parámetro `phase`.
    """

    def __init__(
        self,
        fs: float,
        # Fusión de modelos
        w_rf: float = 1.0,
        w_xgb: float = 0.0,
        w_cnn: float = 0.0,
        thr_fused: float = 0.50,
        # Espectro
        spectral_min_ratio_vf: float = 0.22,
        spectral_min_ratio_vt: float = 0.18,
        min_total_power: float = 1e-6,
        # Ruido / asistolia
        noisy_var_thr: float = 25.0,
        asystole_amp_thr: float = 0.10,
        # Persistencia X de Y
        x_persist: int = 4,
        y_persist: int = 5,
        # Impedancia
        imp_min_ok: float = 40.0,
        imp_max_ok: float = 300.0,
        imp_humidity_thr: float = 50.0,
        imp_pads_off_thr: float = 500.0,
        imp_barrier_thr: float = 500.0,
        # Respiración por impedancia
        resp_min_amp: float = 0.15,
        resp_min_periodicity: float = 0.6,
        resp_freq_range=(0.1, 0.5),
        # CPR
        cpr_freq_range=(1.5, 2.2),  # 90–132 cpm
        cpr_corr_thr: float = 0.7,
    ):
        self.fs = float(fs)

        # Pesos de modelos
        self.w_rf = float(w_rf)
        self.w_xgb = float(w_xgb)
        self.w_cnn = float(w_cnn)
        self.thr_fused = float(thr_fused)

        # Normalizar pesos
        w_sum = self.w_rf + self.w_xgb + self.w_cnn
        if w_sum <= 0:
            self.w_rf, self.w_xgb, self.w_cnn = 1.0, 0.0, 0.0
            w_sum = 1.0
        self.w_rf /= w_sum
        self.w_xgb /= w_sum
        self.w_cnn /= w_sum

        # Espectro
        self.spectral_min_ratio_vf = float(spectral_min_ratio_vf)
        self.spectral_min_ratio_vt = float(spectral_min_ratio_vt)
        self.min_total_power = float(min_total_power)

        # Física ECG
        self.noisy_var_thr = float(noisy_var_thr)
        self.asystole_amp_thr = float(asystole_amp_thr)

        # Persistencia
        self.x_persist = int(x_persist)
        self.y_persist = int(y_persist)
        self.flags = deque(maxlen=self.y_persist)

        # Impedancia
        self.imp_min_ok = float(imp_min_ok)
        self.imp_max_ok = float(imp_max_ok)
        self.imp_humidity_thr = float(imp_humidity_thr)
        self.imp_pads_off_thr = float(imp_pads_off_thr)
        self.imp_barrier_thr = float(imp_barrier_thr)

        # Respiración
        self.resp_min_amp = float(resp_min_amp)
        self.resp_min_periodicity = float(resp_min_periodicity)
        self.resp_freq_range = resp_freq_range

        # CPR
        self.cpr_freq_range = cpr_freq_range
        self.cpr_corr_thr = float(cpr_corr_thr)

        # Estado
        self.state = PintosDEAStateV4()

    # ---------------------------------------------------------
    #  DIM 1 + 2: morfología / visual
    # ---------------------------------------------------------

    def _compute_basic_features(self, segment: np.ndarray) -> Dict[str, float]:
        seg = np.asarray(segment, dtype=float)
        if seg.size == 0:
            return dict(
                amp_pp=0.0,
                slope_max=0.0,
                slope_mean=0.0,
            )

        amp_pp = float(np.ptp(seg))

        # Derivada primera simple
        diff = np.diff(seg)
        slope_max = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
        slope_mean = float(np.mean(np.abs(diff))) if diff.size > 0 else 0.0

        return dict(
            amp_pp=amp_pp,
            slope_max=slope_max,
            slope_mean=slope_mean,
        )

    def _classify_rhythm_morphology(
        self,
        segment: np.ndarray,
        vf_ratio: float,
        vt_ratio: float,
        amp_pp: float,
    ) -> RhythmClass:
        """
        Heurísticos de taxonomía visual (coinciden con el PDF de Dim 1):
          - FV gruesa / fina
          - VT mono / poli
          - Ritmo organizado
          - Asistolia
          - Artefacto
        """
        # Asistolia visual
        if amp_pp < self.asystole_amp_thr * 0.5:
            return "ASYSTOLE"

        # FV gruesa/fina
        if vf_ratio >= self.spectral_min_ratio_vf:
            if amp_pp >= 0.8:  # mV, heurístico
                return "FV_COARSE"
            else:
                return "FV_FINE"

        # VT
        if vt_ratio >= self.spectral_min_ratio_vt:
            # Sin r-peaks ni análisis detallado de regularidad
            # pero podríamos refinar con rpeaks más adelante
            if amp_pp >= 0.7:
                return "VT_MONO"
            else:
                return "VT_POLY"

        # Si no hay caos espectral, ni asistolia → ritmo organizado / artefacto
        # Aquí no distinguimos fino, solo dejamos en ORG o ARTEFACT
        # Esto se refina con otras dimensiones (ruido, CPR, etc.).
        return "ORG_NARROW"

    # ---------------------------------------------------------
    #  DIM 3: análisis espectral / matemático
    # ---------------------------------------------------------

    def _spectral_analysis(self, segment: np.ndarray) -> Dict[str, float]:
        sig = np.asarray(segment, dtype=float)
        if sig.size == 0:
            return dict(
                total_power=0.0,
                vf_ratio=0.0,
                vt_ratio=0.0,
                spec_entropy=0.0,
            )

        m = np.max(np.abs(sig))
        if (m == 0) or (not np.isfinite(m)):
            return dict(
                total_power=0.0,
                vf_ratio=0.0,
                vt_ratio=0.0,
                spec_entropy=0.0,
            )
        sig = sig / m

        f, Pxx = welch(sig, fs=self.fs, nperseg=min(1024, len(sig)))
        Pxx = np.maximum(Pxx, 1e-12)

        def band_power(bmin, bmax):
            msk = (f >= bmin) & (f <= bmax)
            if not np.any(msk):
                return 0.0
            return float(trapezoid(Pxx[msk], f[msk]))

        total = band_power(1.0, 30.0)
        if total < self.min_total_power:
            return dict(
                total_power=total,
                vf_ratio=0.0,
                vt_ratio=0.0,
                spec_entropy=0.0,
            )

        vf_band = band_power(3.0, 9.0)
        vt_band = band_power(2.0, 4.0)

        vf_ratio = vf_band / total
        vt_ratio = vt_band / total

        # Entropía espectral (normalizada)
        p_norm = Pxx / np.sum(Pxx)
        spec_ent = float(entropy(p_norm) / np.log(len(p_norm)))

        return dict(
            total_power=total,
            vf_ratio=vf_ratio,
            vt_ratio=vt_ratio,
            spec_entropy=spec_ent,
        )

    # ---------------------------------------------------------
    #  DIM 4: impedancia / contexto físico
    # ---------------------------------------------------------

    def _classify_pads_state(self, z: Optional[float]) -> str:
        if z is None or not np.isfinite(z):
            return "UNKNOWN"

        z = float(z)

        # Humedad / corto crítico
        if z < self.imp_humidity_thr:
            return "IMPEDANCE_CRITICAL"

        # Demasiado baja → riesgo eléctrico, pero no necesariamente corto máximo
        if z < self.imp_min_ok:
            return "IMPEDANCE_LOW"

        # Muy alta → parches off
        if z >= self.imp_pads_off_thr:
            return "PADS_OFF"

        # Contacto pobre
        if z > self.imp_max_ok:
            return "PADS_POOR"

        return "PADS_OK"

    def _detect_barrier_skin(self, z: Optional[float]) -> bool:
        if z is None or not np.isfinite(z):
            return False
        return float(z) >= self.imp_barrier_thr

    def _detect_respiration_from_impedance(
        self,
        impedance_trace: Optional[np.ndarray],
    ) -> (bool, float):
        """
        Usa una traza de impedancia a lo largo de la ventana (si se proporciona).
        Si no se proporciona, devolvemos (False, 0.0).
        """
        if impedance_trace is None:
            return False, 0.0

        z = np.asarray(impedance_trace, dtype=float)
        if z.size < 10:
            return False, 0.0

        # Quitamos media
        z = z - np.mean(z)

        # Amplitud respiratoria
        amp = float(np.ptp(z))
        if amp < self.resp_min_amp:
            return False, 0.0

        # FFT simple en impedancia
        f, Pxx = welch(z, fs=self.fs, nperseg=min(256, len(z)))

        msk = (f >= self.resp_freq_range[0]) & (f <= self.resp_freq_range[1])
        if not np.any(msk):
            return False, 0.0

        band_power = np.sum(Pxx[msk])
        total_power = np.sum(Pxx)
        if total_power <= 0:
            return False, 0.0

        periodicity = band_power / total_power  # 0–1

        if periodicity >= self.resp_min_periodicity:
            # Confianza basada en periodicidad
            conf = max(0.0, min(1.0, periodicity))
            return True, conf

        return False, periodicity

    # ---------------------------------------------------------
    #  DIM 5–6: fusión CNN / espectrograma (hooks)
    # ---------------------------------------------------------

    def _fuse_models(
        self,
        p_rf: float,
        p_xgb: float,
        p_cnn: float,
    ) -> float:
        """
        Fusión lineal simple. XGB y CNN pueden ir con peso 0.0
        hasta que existan modelos reales.
        """
        return (
            self.w_rf * float(p_rf)
            + self.w_xgb * float(p_xgb)
            + self.w_cnn * float(p_cnn)
        )

    # ---------------------------------------------------------
    #  DIM 1–6: ventana ECG → SHOCK/NO_SHOCK (sin FSM aún)
    # ---------------------------------------------------------

    def _classify_window_multidim(
        self,
        segment: np.ndarray,
        p_rf: float,
        p_xgb: float,
        p_cnn: float,
        impedance_ohms: Optional[float],
        impedance_trace: Optional[np.ndarray],
        cpr_active: bool,
    ) -> (int, str, Dict):
        """
        Devuelve:
          flag  -> 1 = SHOCK, 0 = NO_SHOCK
          reason
          metrics -> dict con info (para state)
        """
        seg = np.asarray(segment, dtype=float)
        metrics = {}

        # 0) Fusión de modelos (aunque CNN/XGB sean 0)
        p_fused = self._fuse_models(p_rf, p_xgb, p_cnn)
        metrics["p_fused"] = p_fused

        # 1) Ruido extremo → NO_SHOCK salvo alta confianza
        var_seg = float(np.var(seg)) if seg.size > 0 else 0.0
        if var_seg > self.noisy_var_thr and p_fused < (self.thr_fused + 0.3):
            return 0, "NOISY_SIGNAL", metrics

        # 2) Asistolia por amplitud → NO_SHOCK
        basic = self._compute_basic_features(seg)
        metrics.update(basic)
        if basic["amp_pp"] < self.asystole_amp_thr:
            return 0, "ASYSTOLE", metrics

        # 3) Análisis espectral (Dim 3)
        spec = self._spectral_analysis(seg)
        metrics.update(spec)
        if spec["total_power"] < self.min_total_power:
            return 0, "LOW_POWER", metrics

        # 4) Morfología visual/taxonomía (Dim 1–2)
        rhythm_class = self._classify_rhythm_morphology(
            seg,
            vf_ratio=spec["vf_ratio"],
            vt_ratio=spec["vt_ratio"],
            amp_pp=basic["amp_pp"],
        )
        metrics["rhythm_class"] = rhythm_class

        # 5) Impedancia: respiración / CPR / humedad / barreras (Dim 4)
        pads_state = self._classify_pads_state(impedance_ohms)
        barrier = self._detect_barrier_skin(impedance_ohms)
        metrics["pads_state"] = pads_state
        metrics["barrier_skin"] = barrier

        # Respiración (si hay traza)
        resp_detected, resp_conf = self._detect_respiration_from_impedance(
            impedance_trace
        )
        metrics["respiration_detected"] = resp_detected
        metrics["respiration_confidence"] = resp_conf

        # 6) Reglas de seguridad HARD

        # 6.1 Parches / humedad
        if pads_state == "IMPEDANCE_CRITICAL":
            return 0, "HUMIDITY_LOCK", metrics
        if pads_state in ("PADS_OFF", "PADS_POOR", "IMPEDANCE_LOW"):
            return 0, pads_state, metrics
        if barrier:
            return 0, "BARRIER_SKIN", metrics

        # 6.2 CPR en curso → NO ANALIZAR
        if cpr_active:
            return 0, "CPR_ACTIVE", metrics

        # 6.3 Respiración detectada con alta confianza → NO_SHOCK
        if resp_detected and resp_conf >= 0.8:
            return 0, "RESPIRATION_PRESENT", metrics

        # 7) Reglas de shock: fusión modelo + espectro + taxonomía

        # 7.1 Modelo no alcanza umbral
        if p_fused < self.thr_fused:
            return 0, "LOW_PROBA", metrics

        # 7.2 Espectro no compatible con FV/VT
        is_vf_like = spec["vf_ratio"] >= self.spectral_min_ratio_vf
        is_vt_like = spec["vt_ratio"] >= self.spectral_min_ratio_vt
        if not (is_vf_like or is_vt_like):
            return 0, "SPECTRAL_REJECT", metrics

        # 7.3 Taxonomía: solo FV/VT shockeables
        if rhythm_class not in ("FV_COARSE", "FV_FINE", "VT_MONO", "VT_POLY"):
            return 0, "RHYTHM_NOT_SHOCKABLE", metrics

        # 7.4 Persistencia se controla fuera, aquí marcamos venta shockeable
        return 1, "OK_WINDOW_SHOCK", metrics

    # ---------------------------------------------------------
    #  Persistencia X de Y
    # ---------------------------------------------------------

    def _x_of_y(self) -> bool:
        if len(self.flags) < self.y_persist:
            return sum(self.flags) >= self.x_persist
        return sum(self.flags) >= self.x_persist

    # ---------------------------------------------------------
    #  UPDATE PRINCIPAL
    # ---------------------------------------------------------

    def update(
        self,
        segment: np.ndarray,
        # Probabilidades de modelos (RF/XGB/CNN)
        p_rf: float,
        p_xgb: float = 0.0,
        p_cnn: float = 0.0,
        # Señales de contexto
        impedance_ohms: Optional[float] = None,
        impedance_trace: Optional[np.ndarray] = None,
        cpr_active: bool = False,
        cpr_rate_cpm: Optional[float] = None,
        # Fase del ciclo de DEA
        phase: Literal["ANALYSIS", "CHARGING", "WAITING_SHOCK", "POST_RECOVERY"] = "ANALYSIS",
    ) -> Dict:
        """
        Parámetros:
          - segment: ventana de ECG (mV).
          - p_rf / p_xgb / p_cnn: probabilidades de shock de cada modelo.
          - impedance_ohms: impedancia media en la ventana.
          - impedance_trace: traza de impedancia para respiración (opcional).
          - cpr_active / cpr_rate_cpm: RCP en curso.
          - phase:
              * ANALYSIS: análisis previo a decisión.
              * CHARGING: condensador cargando (Safety Interlock activo).
              * WAITING_SHOCK: esperando botón (Safety Interlock activo).
              * POST_RECOVERY: monitorización tras ritmo estable.

        Devuelve: dict con todo el estado (para logs / GUI / validación).
        """

        # Si estamos en POST_RECOVERY, monitorizamos pero no aconsejamos shock
        if phase == "POST_RECOVERY":
            self.state.decision = "POST_RECOVERY"
            self.state.window_decision = "NO_SHOCK"
            self.state.reason = "POST_RECOVERY_MONITOR"
            self.state.cpr_active = bool(cpr_active)
            self.state.cpr_rate_cpm = cpr_rate_cpm
            self.state.impedance_ohms = impedance_ohms
            self.state.pads_state = self._classify_pads_state(impedance_ohms)
            return self.state.to_dict()

        # Fase normal de análisis / charging / waiting_shock
        seg = np.asarray(segment, dtype=float)

        # Fusionamos y clasificamos ventana
        flag, reason, metrics = self._classify_window_multidim(
            seg,
            p_rf=p_rf,
            p_xgb=p_xgb,
            p_cnn=p_cnn,
            impedance_ohms=impedance_ohms,
            impedance_trace=impedance_trace,
            cpr_active=cpr_active,
        )

        # Actualizar estado base
        self.state.p_rf = float(p_rf)
        self.state.p_xgb = float(p_xgb)
        self.state.p_cnn = float(p_cnn)
        self.state.p_fused = float(metrics.get("p_fused", 0.0))

        self.state.impedance_ohms = impedance_ohms
        self.state.pads_state = metrics.get("pads_state", self._classify_pads_state(impedance_ohms))
        self.state.barrier_skin = metrics.get("barrier_skin", False)
        self.state.respiration_detected = metrics.get("respiration_detected", False)
        self.state.respiration_confidence = metrics.get("respiration_confidence", 0.0)

        self.state.cpr_active = bool(cpr_active)
        self.state.cpr_rate_cpm = cpr_rate_cpm

        self.state.total_power = metrics.get("total_power", 0.0)
        self.state.vf_ratio = metrics.get("vf_ratio", 0.0)
        self.state.vt_ratio = metrics.get("vt_ratio", 0.0)
        self.state.spec_entropy = metrics.get("spec_entropy", 0.0)
        self.state.amp_pp = metrics.get("amp_pp", 0.0)

        self.state.rhythm_class = metrics.get("rhythm_class", "UNKNOWN")  # type: ignore

        # Caso: contexto bloquea análisis (pads, humedad, CPR, barreras)
        if reason in (
            "HUMIDITY_LOCK",
            "PADS_OFF",
            "PADS_POOR",
            "IMPEDANCE_LOW",
            "BARRIER_SKIN",
            "CPR_ACTIVE",
        ):
            self.state.decision = (
                "HUMIDITY_LOCK"
                if reason == "HUMIDITY_LOCK"
                else self.state.pads_state
                if reason in ("PADS_OFF", "PADS_POOR", "IMPEDANCE_LOW")
                else "CPR_IN_PROGRESS"
            )
            self.state.window_decision = "NO_ANALYSIS"
            self.state.reason = reason
            return self.state.to_dict()

        # En fase ANALYSIS acumulamos persistencia
        if phase == "ANALYSIS":
            self.flags.append(flag)
            self.state.persist_flags = int(sum(self.flags))
            self.state.persist_total = int(len(self.flags))
            self.state.window_decision = "SHOCK" if flag == 1 else "NO_SHOCK"

            if self._x_of_y():
                self.state.decision = "SHOCK_ADVISED"
                self.state.reason = f"SHOCK_CONFIRMED ({sum(self.flags)}/{len(self.flags)})"
                self.state.shock_latched = True
            else:
                if len(self.flags) < self.y_persist:
                    self.state.decision = "ANALYZING"
                    self.state.reason = "BUFFER_FILLING"
                else:
                    self.state.decision = "NO_SHOCK"
                    self.state.reason = reason

            return self.state.to_dict()

        # En fase CHARGING o WAITING_SHOCK aplicamos Safety Interlock
        if phase in ("CHARGING", "WAITING_SHOCK"):
            # Si antes habíamos latcheado SHOCK y ahora la ventana ya no es shockeable,
            # o hay respiración → abortar carga.
            if self.state.shock_latched:
                if (flag == 0) or (
                    self.state.respiration_detected and self.state.respiration_confidence >= 0.8
                ):
                    self.state.decision = "SHOCK_ABORTED"
                    self.state.window_decision = "LOCKED"
                    self.state.reason = "SAFETY_INTERLOCK_ABORT"
                    self.state.shock_latched = False
                else:
                    # Mantenemos recomendación de shock
                    self.state.decision = "SHOCK_ADVISED"
                    self.state.window_decision = "LOCKED"
                    self.state.reason = "SHOCK_LATCHED"
            else:
                # No estaba latcheado; en charging no queremos empezar shock nuevo,
                # solo mantener/abortar uno ya decidido.
                self.state.decision = "NO_SHOCK"
                self.state.window_decision = "NO_SHOCK"
                self.state.reason = "NO_LATCH_IN_CHARGING"

            return self.state.to_dict()