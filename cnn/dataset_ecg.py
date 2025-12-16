# cnn/dataset_ecg.py

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from cnn.nstdb_noise import sample_nstdb_noise


class ECGNPZDataset(Dataset):
    """
    Dataset para ventanas de ECG almacenadas en un .npz con:
      - signals: (N, L)
      - labels:  (N,)

    augment=True:
      - jitter de escala + ruido gaussiano
      - opcionalmente ruido NSTDB (ma/em/bw) on-the-fly si se pasa nstdb_bank
    """

    def __init__(
        self,
        npz_path: Path | str,
        augment: bool = False,
        noise_std: float = 0.01,
        scale_jitter: float = 0.10,
        nstdb_bank: Optional[dict] = None,
        nstdb_prob: float = 0.5,
        nstdb_snr_choices = (24.0, 12.0, 6.0, 0.0),
    ):
        npz_path = Path(npz_path)

        if not npz_path.exists():
            raise FileNotFoundError(f"No se encontró el fichero NPZ: {npz_path}")

        print(f"📂 Cargando NPZ: {npz_path}")
        data = np.load(npz_path)

        if "signals" not in data or "labels" not in data:
            raise ValueError(
                "El .npz debe contener arrays 'signals' (N,L) y 'labels' (N,)."
            )

        self.signals = np.asarray(data["signals"], dtype=np.float32)  # (N, L)
        self.labels = np.asarray(data["labels"], dtype=np.int64)      # (N,)

        if self.signals.ndim != 2:
            raise ValueError(
                f"'signals' debe tener forma (N, L), pero tiene {self.signals.shape}"
            )
        if self.labels.ndim != 1 or self.labels.shape[0] != self.signals.shape[0]:
            raise ValueError(
                f"'labels' debe tener forma (N,), misma N que signals. "
                f"signals: {self.signals.shape}, labels: {self.labels.shape}"
            )

        self.augment = augment
        self.noise_std = float(noise_std)
        self.scale_jitter = float(scale_jitter)

        # NSTDB
        self.nstdb_bank = nstdb_bank
        self.nstdb_prob = float(nstdb_prob)
        self.nstdb_snr_choices = tuple(nstdb_snr_choices)

        print(
            f"✅ Dataset NPZ cargado: N={len(self.signals)}, L={self.signals.shape[1]}, "
            f"augment={self.augment}, nstdb={'ON' if self.nstdb_bank is not None else 'OFF'}"
        )

    def __len__(self) -> int:
        return self.signals.shape[0]

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        m = np.max(np.abs(x))
        if m > 0 and np.isfinite(m):
            x = x / m
        return x

    def _apply_basic_augment(self, x: np.ndarray) -> np.ndarray:
        # Escala
        if self.scale_jitter > 0.0:
            factor = 1.0 + np.random.uniform(
                low=-self.scale_jitter,
                high=self.scale_jitter,
            )
            x = x * factor

        # Ruido gaussiano
        if self.noise_std > 0.0:
            noise = np.random.normal(loc=0.0, scale=self.noise_std, size=x.shape)
            x = x + noise.astype(np.float32)

        return x

    def _apply_nstdb(self, x: np.ndarray) -> np.ndarray:
        if (self.nstdb_bank is None) or (not self.nstdb_snr_choices):
            return x

        if np.random.rand() > self.nstdb_prob:
            return x

        length = x.shape[0]
        snr_db = float(np.random.choice(self.nstdb_snr_choices))
        noise = sample_nstdb_noise(self.nstdb_bank, length, snr_db)
        return x + noise

    def __getitem__(self, idx: int):
        x = self.signals[idx].copy()  # (L,)
        y = self.labels[idx]

        x = self._normalize(x)

        if self.augment:
            x = self._apply_basic_augment(x)
            x = self._apply_nstdb(x)
            x = self._normalize(x)

        x_tensor = torch.from_numpy(x).unsqueeze(0)        # (1, L)
        y_tensor = torch.tensor(y, dtype=torch.float32)    # escalar

        return x_tensor, y_tensor