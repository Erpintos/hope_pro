# cnn/cnn_dataset.py
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset


class ShockCNNDataset(Dataset):
    """
    Dataset para ventanas de ECG almacenadas en un .npz con:
      - signals: (N, L) float32
      - labels:  (N,)   int (0/1)

    augment=True puede usar nstdb_bank para inyectar ruido on-the-fly.
    """

    def __init__(
        self,
        npz_path: str | Path,
        augment: bool = False,
        nstdb_bank: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"No se encuentra {self.npz_path}")

        data = np.load(self.npz_path, allow_pickle=True)

        if "signals" not in data or "labels" not in data:
            raise ValueError("El .npz debe contener 'signals' y 'labels'.")

        self.signals = data["signals"].astype(np.float32)  # (N, L)
        self.labels = data["labels"].astype(np.int64)      # (N,)

        if self.signals.shape[0] != self.labels.shape[0]:
            raise ValueError("signals y labels deben tener el mismo N.")

        self.augment = augment
        self.nstdb_bank = nstdb_bank  # dict con ruido, o None

    def __len__(self):
        return self.labels.shape[0]

    def _add_noise(self, sig: np.ndarray) -> np.ndarray:
        """
        Gancho para añadir ruido NSTDB on-the-fly.
        De momento: si no hay banco, devolvemos sig tal cual.
        """
        if (not self.augment) or (self.nstdb_bank is None):
            return sig

        # TODO (cuando quieras): sumar em/ma/bw a distintos SNR.
        
        return sig

    def __getitem__(self, idx: int):
        sig = self.signals[idx]  # (L,)
        y = self.labels[idx]

        # normalización simple por max |x|
        sig = self._add_noise(sig)
        m = np.max(np.abs(sig))
        if not np.isfinite(m) or m == 0.0:
            m = 1.0
        sig = sig / m

        # -> (1, L) para Conv1d
        sig_tensor = torch.from_numpy(sig).unsqueeze(0)  # (1, L)
        label_tensor = torch.tensor(y, dtype=torch.float32)  # escalar

        return sig_tensor, label_tensor