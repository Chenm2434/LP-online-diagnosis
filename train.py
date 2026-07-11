import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from model import LPDiagnosisMLP


SEED = 42
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.2
EARLY_STOP_PATIENCE = 6


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_class_weights(labels):
    counts = np.bincount(labels.astype(int), minlength=3).astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def split_train_val(train_idx):
    idx = np.asarray(train_idx).copy()
    np.random.default_rng(SEED).shuffle(idx)
    n_val = int(round(len(idx) * VAL_FRACTION))
    n_val = min(max(n_val, 1), len(idx) - 1)
    return idx[n_val:], idx[:n_val]


def standardize(x, fit_idx):
    mean = x[fit_idx].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = x[fit_idx].std(axis=(0, 1), keepdims=True).astype(np.float32) + 1e-6
    return ((x - mean) / std).astype(np.float32), mean, std


def predict(model, x, device):
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(x), BATCH_SIZE):
            batch = torch.from_numpy(x[start : start + BATCH_SIZE]).to(device)
            result.append(F.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(result, axis=0)


def train_one_fold(x, y, train_idx, test_idx, fold, output_dir, device):
    set_seed(SEED)
    fit_idx, val_idx = split_train_val(train_idx)
    x, norm_mean, norm_std = standardize(x, fit_idx)

    model = LPDiagnosisMLP(n_grid=x.shape[1], n_channels=x.shape[2]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    loss_fn = nn.CrossEntropyLoss(weight=get_class_weights(y[fit_idx]).to(device))

    train_set = TensorDataset(
        torch.from_numpy(x[fit_idx]),
        torch.from_numpy(y[fit_idx].astype(np.int64)),
    )
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    x_val = torch.from_numpy(x[val_idx])
    y_val = torch.from_numpy(y[val_idx].astype(np.int64))

    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(x_val), BATCH_SIZE):
                batch_x = x_val[start : start + BATCH_SIZE].to(device)
                batch_y = y_val[start : start + BATCH_SIZE].to(device)
                total_loss += float(loss_fn(model(batch_x), batch_y).cpu()) * len(batch_x)
        val_loss = total_loss / len(x_val)

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1
            if wait >= EARLY_STOP_PATIENCE:
                break

    model.load_state_dict(best_state)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "n_grid": x.shape[1],
            "n_channels": x.shape[2],
            "seed": SEED,
            "fold": fold,
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
        },
        output_dir / f"seed{SEED}_fold{fold}.pt",
    )
    return predict(model, x[test_idx], device)


def load_data(path):
    data = np.load(path, allow_pickle=False)
    x = data["x"].astype(np.float32)
    y = data["label"].astype(np.int64)
    fold_id = data["fold_id"].astype(np.int64)
    if x.shape[1:] != (240, 2):
        raise ValueError("Input shape should be [samples, 240, 2]")
    return x, y, fold_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    x, y, fold_id = load_data(args.input)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    oof = np.full((len(y), 3), np.nan)
    for fold in sorted(np.unique(fold_id)):
        train_idx = np.where(fold_id != fold)[0]
        test_idx = np.where(fold_id == fold)[0]
        oof[test_idx] = train_one_fold(
            x,
            y,
            train_idx,
            test_idx,
            int(fold),
            args.output,
            device,
        )

    np.savez_compressed(args.output / "oof_predictions.npz", probabilities=oof)


if __name__ == "__main__":
    main()
