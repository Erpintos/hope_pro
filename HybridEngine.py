from collections import deque
import statistics

class HybridEngine:
    def __init__(self,
                 alpha=0.15,
                 beta=0.05,
                 neutral_decay=0.02,
                 shock_debt_threshold=2.0,
                 history_len=10):
        # deuda acumulada
        self.debt = 0.0

        # histórico de probabilidades fusionadas
        self.p_history = deque(maxlen=history_len)

        # parámetros
        self.alpha = alpha
        self.beta = beta
        self.neutral_decay = neutral_decay
        self.shock_debt_threshold = shock_debt_threshold

        # estado auxiliar (por si quieres loguear)
        self.last_p_rf_corr = None
        self.last_p_cnn_corr = None
        self.last_p_ens = None
        self.last_zone = None
        self.last_stale = False

    def _apply_discrepancy_brake(self, p_rf: float, p_cnn: float):
        """
        Frenazo asimétrico:
        - RF bajo, CNN alta → castigamos fuerte a CNN (bigeminismo).
        - RF alto, CNN baja → frenazo suave a RF (ruido/artefactos).
        - Si no hay discrepancia fuerte → no tocamos nada.
        """
        p_rf_corr = p_rf
        p_cnn_corr = p_cnn

        p_hi = max(p_rf, p_cnn)
        p_lo = min(p_rf, p_cnn)
        diff = p_hi - p_lo

        # condición de discrepancia fuerte
        if diff >= 0.60 and p_hi >= 0.60:
            # caso CNN flipada (bigeminismo, AF "fea", etc.)
            if p_cnn > p_rf:
                gamma_cnn = 0.5  # frenazo FUERTE a la CNN
                p_cnn_corr = p_rf + gamma_cnn * (p_cnn - p_rf)
                p_rf_corr = p_rf  # RF queda como está

            # caso RF nervioso por ruido / energía absurda
            elif p_rf > p_cnn:
                gamma_rf = 0.7   # frenazo SUAVE a RF (casco, no apagón)
                p_rf_corr = p_cnn + gamma_rf * (p_rf - p_cnn)
                p_cnn_corr = p_cnn

        # clamp por seguridad
        p_rf_corr = max(0.0, min(1.0, p_rf_corr))
        p_cnn_corr = max(0.0, min(1.0, p_cnn_corr))

        return p_rf_corr, p_cnn_corr

    def _detect_stale(self):
        """
        Detecta 'stale data':
        - var muy baja en últimas N ventanas
        - mean en zona neutra 0.45–0.55
        → posible modelo muerto / entrada congelada.
        """
        if len(self.p_history) < self.p_history.maxlen:
            return False

        var_hist = statistics.pvariance(self.p_history)
        mean_hist = statistics.mean(self.p_history)

        if var_hist < 0.001 and 0.45 <= mean_hist <= 0.55:
            return True
        return False

    def update(self, p_rf: float, p_cnn: float):
        """
        Entrada:
            p_rf, p_cnn ∈ [0,1]

        Salida:
            p_ens, debt, shock, stale
        """

        # 1) Frenazo por discrepancia asimétrico
        p_rf_corr, p_cnn_corr = self._apply_discrepancy_brake(p_rf, p_cnn)

        # 2) Fusión base 70/30
        p_ens = 0.7 * p_rf_corr + 0.3 * p_cnn_corr

        # 3) Registrar histórico para stale data
        self.p_history.append(p_ens)
        stale = self._detect_stale()

        # 4) Zonas (altos / neutros / bajos)
        if p_ens >= 0.60:
            zone = +1   # pro-shock
        elif p_ens <= 0.40:
            zone = -1   # anti-shock
        else:
            zone = 0    # neutra

        # 5) Cambio de deuda (simétrico)
        #    Δd = α*(p_ens - 0.5) + β*zone
        delta_d = self.alpha * (p_ens - 0.50) + self.beta * zone

        # 6) Ajuste en zona neutra (0.40–0.60) si sostenido y estable
        if zone == 0 and not stale:
            # si está muy cerca de 0.5 y el histórico es estable → decaimiento suave
            if len(self.p_history) == self.p_history.maxlen:
                var_hist = statistics.pvariance(self.p_history)
                if var_hist < 0.002 and abs(p_ens - 0.50) <= 0.10:
                    delta_d -= self.neutral_decay  # ej. 0.02

        # 7) Si stale=True → decaimos deuda y NUNCA shock
        if stale:
            self.debt = max(0.0, self.debt - 0.05)
        else:
            self.debt = max(0.0, self.debt + delta_d)

        # 8) Decisión final de shock (solo con deuda y sin stale)
        shock = (self.debt >= self.shock_debt_threshold) and (not stale)

        # 9) Guardar para debug/log
        self.last_p_rf_corr = p_rf_corr
        self.last_p_cnn_corr = p_cnn_corr
        self.last_p_ens = p_ens
        self.last_zone = zone
        self.last_stale = stale

        return p_ens, self.debt, shock, stale
