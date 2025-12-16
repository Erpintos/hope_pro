# cnn/train_tiny_cnn.py
import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split

from cnn.dataset_ecg_npz import ECGNPZDataset
from cnn.tiny_shock_cnn import TinyShockCNN


def train_one_epoch(model, loader, device, criterion, optimizer):
    model.train()
    running_loss = 0.0

    for x, y in loader:
        x = x.to(device)              # (B, 1, L)
        y = y.to(device).unsqueeze(1) # (B, 1)

        optimizer.zero_grad()
        logits = model(x)             # (B, 1) -> LOGITS, sin sigmoid
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)

    return running_loss / max(len(loader.dataset), 1)


def eval_one_epoch(model, loader, device, criterion, thr=0.5):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)

            logits = model(x)
            loss = criterion(logits, y)
            running_loss += loss.item() * x.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= thr).float()
            correct += (preds == y).sum().item()
            total += y.numel()

    avg_loss = running_loss / max(len(loader.dataset), 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Ruta al .npz con 'signals' y 'labels'",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Proporción para validación",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Activar data augmentation (si hay NSTDB)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="pintos_shock_cnn.pt",
        help="Ruta para guardar el mejor modelo",
    )
    args = parser.parse_args()

    npz_path = Path(args.data)
    if not npz_path.exists():
        raise FileNotFoundError(f"No se encontró el .npz: {npz_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥  Usando dispositivo: {device}")

    # ⚠ De momento nstdb_bank=None (ya lo añadiremos luego si quieres)
    print(f"📂 Cargando dataset desde {npz_path} (augment={args.augment})...")
    full_ds = ECGNPZDataset(
        str(npz_path),
        augment=args.augment,
        nstdb_bank=None,
    )

    n_total = len(full_ds)
    n_val = int(args.val_split * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(
        full_ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = TinyShockCNN(input_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    out_path = Path(args.out)

    print("🧠 Entrenando TinyShockCNN sobre ventanas del .npz...")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            device,
            criterion,
            optimizer,
        )
        val_loss, val_acc = eval_one_epoch(
            model,
            val_loader,
            device,
            criterion,
            thr=0.5,
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"TrainLoss={train_loss:.4f}  "
            f"ValLoss={val_loss:.4f}  "
            f"ValAcc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), out_path)
            print(f"💾 Mejor modelo actualizado → {out_path}")

    print("✅ Entrenamiento CNN finalizado.")


if __name__ == "__main__":
    main()