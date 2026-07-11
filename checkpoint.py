import numpy as np
import torch
import torch.nn.functional as F

from model import LPDiagnosisMLP


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    model = LPDiagnosisMLP(
        n_grid=checkpoint["n_grid"],
        n_channels=checkpoint["n_channels"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def predict_proba(model, checkpoint, x, batch_size=256):
    x = np.asarray(x, dtype=np.float32)
    x = (x - checkpoint["norm_mean"]) / checkpoint["norm_std"]
    device = next(model.parameters()).device
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).to(device)
            outputs.append(F.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)
