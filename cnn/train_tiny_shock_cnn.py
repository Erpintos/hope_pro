#!/usr/bin/env python3
import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from cnn.cnn_dataset import ShockCNNDataset
from cnn.tiny_shock_cnn import TinyShockCNN
from cnn.nstdb_noise import load_nstdb_bank


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "cnn" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--npz",
        type=str,
        required=True,
        help="Ruta a cnn_windows_global.npz",
    )
    p.add_argument(
        "--nstdb_path",
        type=str,
        default="/Users/santiagopintospeleteiro/ecg_bases/physionet.org/files/nstdb/1.0.0",
        help="Ruta base de NSTDB (em, ma, bw)",
    )
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    n = 0

    for x, y in loader:
        x = x.to(device)            # (B, 1, L)
        y = y.to(device).view(-1, 1)  # (B, 1)

        optimizer.zero_grad()
        logits = model(x)           # IMPORTANT: TinyShockCNN debe devolver LOGITS
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        running_loss += loss.item() * bs
        n += bs

    return running_loss / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    n = 0
    all_probs = []
    all_labels = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device).view(-1, 1)

        logits = model(x)
        loss = criterion(logits, y)

        bs = x.size(0)
        running_loss += loss.item() * bs
        n += bs

        probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    if n == 0:
        return 0.0, 0.0, 0.0

    from sklearn.metrics import roc_auc_score, f1_score

    all_probs = np.vstack(all_probs).ravel()
    all_labels = np.vstack(all_labels).ravel()

    # umbral 0.5 por defecto
    preds = (all_probs >= 0.5).astype(int)

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0
    try:
        f1 = f1_score(all_labels, preds)
    except Exception:
        f1 = 0.0

    return running_loss / n, auc, f1


def main():
    args = parse_args()
    set_seed(args.seed)

    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(f"NPZ no encontrado: {npz_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥  Device: {device}")

    # 1) Cargar banco de ruido NSTDB
    try:
        nstdb_bank = load_nstdb_bank(args.nstdb_path)
    except Exception as e:
        print(f"⚠️ No se pudo cargar NSTDB, entreno SIN ruido: {e}")
        nstdb_bank = None

    # 2) Dataset completo (con ruido on-the-fly si hay NSTDB)
    full_ds = ShockCNNDataset(
        str(npz_path),
        augment=True,
        nstdb_bank=nstdb_bank,
    )

    N = len(full_ds)
    val_size = int(N * args.val_frac)
    train_size = N - val_size
    train_ds, val_ds = random_split(
        full_ds,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    print(f"📦 Total muestras CNN: {N} (train={train_size}, val={val_size})")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    # 3) Modelo
    # OJO: TinyShockCNN debe devolver LOGITS (sin sigmoid final).
    model = TinyShockCNN(input_channels=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_auc = -1.0
    best_state = None

    history = []

    print("🚀 Empezando entrenamiento TinyShockCNN...")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_auc, val_f1 = eval_epoch(model, val_loader, criterion, device)
        dt = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_auc": float(val_auc),
                "val_f1": float(val_f1),
                "time_sec": float(dt),
            }
        )

        print(
            f"[Epoch {epoch:02d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_auc={val_auc:.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"{dt:.1f}s"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = model.state_dict().copy()

    if best_state is not None:
        model.load_state_dict(best_state)

    # 4) Guardar modelo y métricas
    model_name = f"tiny_shock_cnn.pt"
    model_path = OUT_DIR / model_name
    torch.save(model.state_dict(), model_path)

    metrics_path = OUT_DIR / "tiny_shock_cnn_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_val_auc": float(best_val_auc),
                "history": history,
                "npz_used": str(npz_path),
                "nstdb_path": args.nstdb_path,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "val_frac": args.val_frac,
                "seed": args.seed,
            },
            f,
            indent=2,
        )

    print(f"\n💾 Modelo CNN guardado en: {model_path}")
    print(f"💾 Métricas CNN guardadas en: {metrics_path}")


if __name__ == "__main__":
    main()