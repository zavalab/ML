"""Convolutional autoencoder (CAE) baseline for TTCF windows (requires PyTorch).

The architecture follows the CAE used previously for the simulated ECM TTCFs (three convolutional
stages with 16, 32 and 64 channels, a 64-dimensional latent space, and a mirrored decoder),
adapted to windows of 8 x 100 pixels (8x100 -> 4x50 -> 2x25).
"""
import time
import numpy as np


def build_cae(latent_dim=64, height=8, width=100):
    import torch.nn as nn
    h, w = height // 4, width // 4

    class CAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * h * w, latent_dim))
            self.dec = nn.Sequential(
                nn.Linear(latent_dim, 64 * h * w), nn.ReLU(), nn.Unflatten(1, (64, h, w)),
                nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
                nn.ConvTranspose2d(32, 16, 2, stride=2), nn.ReLU(),
                nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid())

        def forward(self, x):
            z = self.enc(x)
            return self.dec(z), z

    return CAE()


def scale_windows(windows):
    """Min-max scaling of all windows to [0, 1] (as in the original CAE workflow)."""
    return (windows - windows.min()) / (windows.max() - windows.min())


def train_cae(windows, epochs=50, batch_size=64, lr=1e-3, weight_decay=1e-5, step=15, gamma=0.5,
              val_frac=0.1, seed=2025, threads=1, checkpoint="results/ECM_MD/cae_8x100_best.pth", verbose=5):
    """Train the CAE with Adam, a step learning-rate schedule and a 90/10 train/validation split.
    The weights with the lowest validation loss are saved to `checkpoint`.

    returns trained model (best weights), training log [(epoch, train MSE, val MSE, elapsed s)], training time (s)
    """
    import random
    import torch, torch.nn as nn, torch.optim as optim
    from torch.utils.data import TensorDataset, DataLoader, random_split
    torch.set_num_threads(threads)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    X = torch.tensor(scale_windows(windows)[:, None], dtype=torch.float32)
    ds = TensorDataset(X, X); n_tr = int((1 - val_frac) * len(ds))
    tr, va = random_split(ds, [n_tr, len(ds) - n_tr], generator=torch.Generator().manual_seed(seed))
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True); vl = DataLoader(va, batch_size=256)
    m = build_cae(height=windows.shape[1], width=windows.shape[2])
    opt = optim.Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
    sch = optim.lr_scheduler.StepLR(opt, step, gamma); crit = nn.MSELoss()
    log, best, t0 = [], np.inf, time.time()
    for ep in range(1, epochs + 1):
        m.train(); trl = 0.0
        for xb, yb in tl:
            r, _ = m(xb); loss = crit(r, yb); opt.zero_grad(); loss.backward(); opt.step(); trl += loss.item() * len(xb)
        m.eval(); vll = 0.0
        with torch.no_grad():
            for xb, yb in vl:
                vll += crit(m(xb)[0], yb).item() * len(xb)
        sch.step(); log.append((ep, trl / n_tr, vll / (len(ds) - n_tr), time.time() - t0))
        if log[-1][2] < best:
            best = log[-1][2]; torch.save(m.state_dict(), checkpoint)
        if verbose and ep % verbose == 0:
            print("epoch %d  train %.2e  val %.2e  %.0f s" % log[-1])
    t_train = time.time() - t0
    m.load_state_dict(torch.load(checkpoint)); m.eval()
    return m, np.array(log), t_train


def load_cae(checkpoint, height=8, width=100):
    import torch
    m = build_cae(height=height, width=width); m.load_state_dict(torch.load(checkpoint, map_location="cpu")); m.eval()
    return m


def encode(model, windows, batch=2048):
    """64-dimensional latent vectors of all windows."""
    import torch
    X = torch.tensor(scale_windows(windows)[:, None], dtype=torch.float32)
    with torch.no_grad():
        return np.vstack([model.enc(X[i:i + batch]).numpy() for i in range(0, len(X), batch)])
