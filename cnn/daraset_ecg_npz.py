# cnn/dataset_ecg_npz.py
import numpy as np
import torch
from torch.utils.data import Dataset


def add_noise_at_snr(signal, noise, snr_db):
    """
    Ajusta el ruido para conseguir una SNR deseada (en dB) y lo suma a la señal.
    signal: np.ndarray, shape (L,)
    noise:  np.ndarray, shape (>= L,) -> se recorta
    """
    sig = np.asarray(signal, dtype=float)
    noi = np.asarray(noise, dtype=float)

    if noi.size < sig.size:
        reps = int(np.ceil(sig.size / noi.size))
        noi = np.tile(noi, reps)
    noi = noi[:sig.size]

    power_sig = np.mean(sig ** 2) + 1e-12
    power_noi = np.mean(noi ** 2) + 1e-12

    target_ratio = 10.0 ** (-snr_db / 10.0)  # P_noise / P_signal
    scale = np.sqrt((power_sig * target_ratio) / power_noi)

    noi_scaled = noi * scale
    return sig + noi_scaled


class ECGNPZDataset(Dataset):
    """
    Dataset para ficheros .npz con:
      - signals: (N, L) o (N, 1, L)
      - labels:  (N,)  con 0/1

    augment:
      - False: devuelve la señal normalizada (div máx abs).
      - True: si hay nstdb_bank, puede inyectar ruido en shocks.
    """

    def __init__(
        self,
        npz_path,
        augment=False,
        nstdb_bank=None,
        snr_levels=(24, 12, 6, 0),
        shock_only_noise=True,
    ):
        data = np.load(npz_path)

        if "signals" not in data or "labels" not in data:
            raise ValueError(
                "El .npz debe contener arrays 'signals' y 'labels'."
            )

        signals = data["signals"]
        labels = data["labels"]

        # Normalizamos forma: (N, L)
        if signals.ndim == 3 and signals.shape[1] == 1:
            signals = signals[:, 0, :]
        elif signals.ndim != 2:
            raise ValueError(f"signals debe ser (N, L) o (N,1,L), recibido {signals.shape}")

        if labels.shape[0] != signals.shape[0]:
            raise ValueError("signals y labels deben tener el mismo N.")

        self.signals = signals.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.augment = augment
        self.nstdb_bank = nstdb_bank
        self.snr_levels = snr_levels
        self.shock_only_noise = shock_only_noise

        # Preparamos lista de claves de ruido si se ha pasado banco
        if self.nstdb_bank is not None:
            self.noise_keys = list(self.nstdb_bank.keys())
        else:
            self.noise_keys = []

    def __len__(self):
        return self.signals.shape[0]

    def _maybe_add_noise(self, sig, label):
        """
        Opción de inyectar ruido NSTDB.
        - Si shock_only_noise=True -> solo a ventanas shock (label=1).
        - Si False, puede meter ruido también en no-shock.
        """
        if not self.augment:
            return sig

        if self.nstdb_bank is None or not self.noise_keys:
            return sig

        if self.shock_only_noise and label < 0.5:
            return sig

        # Elegir un tipo de ruido y un nivel de SNR
        key = np.random.choice(self.noise_keys)
        noise = self.nstdb_bank[key]
        snr = float(np.random.choice(self.snr_levels))

        noisy = add_noise_at_snr(sig, noise, snr)
        return noisy

    def __getitem__(self, idx):
        sig = self.signals[idx].copy()
        label = self.labels[idx]

        # Normalización básica por amplitud
        max_abs = np.max(np.abs(sig)) + 1e-9
        sig = sig / max_abs

        # Augment opcional
        sig = self._maybe_add_noise(sig, label)

        # A Tensor (1,L) para Conv1d
        x = torch.from_numpy(sig).unsqueeze(0)  # (1, L)
        y = torch.tensor(label, dtype=torch.float32)

        return x, y