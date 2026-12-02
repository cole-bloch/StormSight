"""Step 2: the GRU model, the asymmetric loss, and one training run (used by run_models.py).

Kept apart from XGBoost on purpose: on macOS, training XGBoost in a process that has already imported torch
segfaults (the two ship clashing OpenMP runtimes), so run_models.py imports this module only after XGBoost is done.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.nn.utils.rnn import pack_padded_sequence

import data

MAX_EPOCHS, BATCH = 300, 128
# early-stopping rules: what is monitored on validation, patience, and the minimum number of epochs before stopping
STOPPING = {"loss": dict(patience=20, min_epochs=0),     # validation asymmetric loss (first round)
            "rho": dict(patience=40, min_epochs=50)}     # validation Spearman rho


def asym_loss(yhat, y, alpha):
    """mean( alpha^{1[yhat < y]} * (yhat - y)^2 ): under-predictions cost alpha times more."""
    w = torch.where(yhat < y, torch.full_like(y, float(alpha)), torch.ones_like(y))
    return (w * (yhat - y) ** 2).mean()


class GRUModel(nn.Module):
    """h_i = GRU(x_i1..x_iT); yhat_i = sigmoid(MLP([h_i, s_c]))."""

    def __init__(self, n_seq, n_static, hidden=32):
        super().__init__()
        self.gru = nn.GRU(n_seq, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_static, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x, lengths, s):
        # packing makes the GRU stop at each sequence's true length, so padding never enters h_i
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)                          # h: (1, batch, hidden) = final hidden state
        return torch.sigmoid(self.head(torch.cat([h[-1], s], dim=1))).squeeze(1)


def to_tensors(d):
    """Zero-pad the variable-length sequences into one (N, T_max, 29) tensor, plus lengths."""
    lengths = torch.tensor([len(s) for s in d["seqs"]])
    x = torch.zeros(len(d["seqs"]), int(lengths.max()), d["seqs"][0].shape[1])
    for i, s in enumerate(d["seqs"]):
        x[i, :len(s)] = torch.from_numpy(s)
    return x, lengths, torch.from_numpy(d["static"]), torch.tensor(d["pairs"].y.to_numpy(), dtype=torch.float32)


def run_gru(job):
    """Train one GRU and predict every pair. job = (lead, alpha, seed, stopping, last_only):
    stopping is a key of STOPPING; last_only=True feeds only the latest advisory (sequence length 1)."""
    lead, alpha, seed, stopping, last_only = job
    patience, min_epochs = STOPPING[stopping]["patience"], STOPPING[stopping]["min_epochs"]
    torch.set_num_threads(1)                             # runs are parallelized across processes instead
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = data.build(lead)
    if last_only:
        d["seqs"] = [q[-1:] for q in d["seqs"]]          # ablation: drop all but the latest advisory
    x, lengths, s, y = to_tensors(d)
    split = d["pairs"].split.to_numpy()
    tr = np.flatnonzero(split == "train")
    va = torch.from_numpy(np.flatnonzero(split == "val"))

    model = GRUModel(x.shape[2], s.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, best_epoch, bad, epoch = -np.inf, None, 0, 0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for b in np.array_split(np.random.permutation(tr), max(1, len(tr) // BATCH)):
            b = torch.from_numpy(b)
            opt.zero_grad()
            asym_loss(model(x[b], lengths[b], s[b]), y[b], alpha).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(x[va], lengths[va], s[va])
        # validation score, higher is better: minus the loss, or Spearman rho
        if stopping == "loss":
            val_score = -asym_loss(pv, y[va], alpha).item()
        else:
            val_score = np.nan_to_num(spearmanr(y[va].numpy(), pv.numpy()).statistic, nan=-1.0)
        if val_score > best + 1e-6:
            best, best_epoch, bad = val_score, epoch + 1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and epoch + 1 >= min_epochs:
                break
    model.load_state_dict(best_state)                    # keep the best epoch's weights
    model.eval()
    with torch.no_grad():
        yhat = model(x, lengths, s).numpy()
    return job, epoch + 1, best_epoch, yhat
