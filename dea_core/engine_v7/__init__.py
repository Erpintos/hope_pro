#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
from pathlib import Path

from .config import PintosConfig
from .brain import PintosBrain
from .core import Pintos_V7 as PintosCore


class PintosSDK:
    """
    Pintos Engine V7 (SDK).
    Interfaz unificada para integración OEM.
    """

    def __init__(self, models_dir: str | None = None, fs: float = 250.0, debug: bool = False):
        self.fs = fs

        # Resolver ruta a train/models por defecto
        if models_dir is None:
            root = Path(__file__).resolve().parents[2]
            models_dir = root / "train" / "models"

        md = Path(models_dir)
        print("🚀 Pintos_V7 SDK inicializando...")
        print(f"   RF : {md / 'pintos_shock_v7_rf_master.joblib'}")
        print(f"   CNN: {md / 'pintos_shock_v6_cnn_raw.keras'}")

        # 1) Cerebro (IA)
        self.brain = PintosBrain(
            rf_path=md / "pintos_shock_v7_rf_master.joblib",
            cnn_path=md / "pintos_shock_v6_cnn_raw.keras",
            fs=fs,
        )

        # 2) Motor lógico
        cfg = PintosConfig(fs=fs, debug=debug)
        self.core = PintosCore(cfg)

        print("✅ Pintos_V7 SDK Listo.")

    def analyze(self, signal, t_now: float = 0.0):
        """
        Procesa una ventana de ECG (array numpy).
        Devuelve dict con decisión + métricas.
        """
        # IA: RF + CNN
        brain_out = self.brain.infer_window(signal, self.fs)
        p_rf = float(brain_out["p_rf"])
        p_cnn = float(brain_out["p_cnn"])
        # brain_out["p_ens"] ya no manda; la fusión definitiva está en el motor.

        # Motor lógico (incluye frenazo de emergencia)
        core_out = self.core.step(t_now, p_rf, p_cnn)

        # Enriquecer salida con RF/CNN crudos
        core_out["p_rf"] = round(p_rf, 3)
        core_out["p_cnn"] = round(p_cnn, 3)

        return core_out

    def reset(self):
        """Reinicio duro (tras descarga o nuevo paciente)."""
        self.core.reset()
        print("🔄 Engine Reset.")


__all__ = ["PintosSDK", "PintosConfig"]