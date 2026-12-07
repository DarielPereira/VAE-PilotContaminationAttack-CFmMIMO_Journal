import os

import numpy as np
import torch
import torch.nn as nn


class SupervisedDNN(nn.Module):
    def __init__(self, input_dim, hidden=(64, 64, 32)):
        super().__init__()
        self.hparams = dict(input_dim=input_dim, hidden=tuple(hidden))
        layers, d = [], input_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        self.register_buffer('x_mean', torch.zeros(input_dim)); self.register_buffer('x_std', torch.ones(input_dim))

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_std).squeeze(-1)

    @torch.no_grad()
    def predict(self, x, device='cpu'):
        self.eval()
        return torch.sigmoid(self(torch.as_tensor(x, dtype=torch.float32, device=device))).cpu().numpy()

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'hparams': self.hparams, 'state': self.state_dict()}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location=device)
        m = cls(**ck['hparams']); m.load_state_dict(ck['state'])
        return m.to(device).eval()


def train_supervised(model, x, y, epochs=40, batch_size=512, lr=1e-3, val_fraction=0.1, patience=5, device='cpu',
                     log=print):
    x = torch.as_tensor(x, dtype=torch.float32); y = torch.as_tensor(y, dtype=torch.float32)
    perm = torch.randperm(len(x)); n_val = max(1, int(val_fraction * len(x)))
    i_val, i_tr = perm[:n_val], perm[n_val:]
    model.x_mean.copy_(x[i_tr].mean(0)); model.x_std.copy_(x[i_tr].std(0) + 1e-6)
    model.to(device); x, y = x.to(device), y.to(device); i_val, i_tr = i_val.to(device), i_tr.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    pos = y[i_tr].mean().clamp(1e-3, 1 - 1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for b in torch.split(i_tr[torch.randperm(len(i_tr), device=device)], batch_size):
            loss = lossf(model(x[b]), y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[i_val]); vl = lossf(logits, y[i_val]).item()
            acc = ((logits > 0).float() == y[i_val]).float().mean().item()
        log(f'[DNN Choudhury] epoch {ep + 1}/{epochs}  val BCE {vl:.4f}  acc {acc:.3f}')
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log('[DNN Choudhury] early stopping'); break
    model.load_state_dict(best_state)
    return model
