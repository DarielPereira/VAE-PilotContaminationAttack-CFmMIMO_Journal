import os
import pickle

import numpy as np
import torch
import torch.nn as nn


class _Coupling(nn.Module):
    def __init__(self, dim, mask, cond_dim, hidden):
        super().__init__()
        self.register_buffer('mask', mask)
        self.net = nn.Sequential(nn.Linear(dim + cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, c):
        st = self.net(torch.cat([x * self.mask, c], 1))
        s, t = st.chunk(2, 1)
        s = torch.tanh(s) * (1 - self.mask)
        t = t * (1 - self.mask)
        return x * torch.exp(s) + t, s.sum(1)


class ConditionalFlow(nn.Module):
    def __init__(self, input_dim=3, cond_dim=1, num_layers=8, hidden=64):
        super().__init__()
        self.hparams = dict(input_dim=input_dim, cond_dim=cond_dim, num_layers=num_layers, hidden=hidden)
        layers = []
        for i in range(num_layers):
            m = torch.zeros(input_dim)
            idx = torch.randperm(input_dim, generator=torch.Generator().manual_seed(i))[: input_dim // 2] \
                if i % 2 == 0 else None
            if idx is None:
                m = 1 - layers[-1].mask.clone()
            else:
                m[idx] = 1
            layers.append(_Coupling(input_dim, m, cond_dim, hidden))
        self.layers = nn.ModuleList(layers)
        for name in ('x_mean', 'x_std', 'c_mean', 'c_std'):
            self.register_buffer(name, torch.zeros(input_dim if name[0] == 'x' else cond_dim))

    def set_standardization(self, x, c):
        self.x_mean.copy_(x.mean(0)); self.x_std.copy_(x.std(0) + 1e-6)
        self.c_mean.copy_(c.mean(0)); self.c_std.copy_(c.std(0) + 1e-6)

    def log_prob(self, x, c):
        z = (x - self.x_mean) / self.x_std
        c = (c - self.c_mean) / self.c_std
        logdet = -torch.log(self.x_std).sum().expand(len(x))
        for layer in self.layers:
            z, ld = layer(z, c)
            logdet = logdet + ld
        return -0.5 * (z ** 2).sum(1) - 0.5 * z.shape[1] * np.log(2 * np.pi) + logdet

    @torch.no_grad()
    def anomaly(self, x, c, device='cpu'):
        self.eval()
        x = torch.as_tensor(x, dtype=torch.float32, device=device)
        c = torch.as_tensor(c, dtype=torch.float32, device=device)
        return torch.cat([-self.log_prob(xb, cb) for xb, cb in zip(torch.split(x, 200_000), torch.split(c, 200_000))]
                         ).cpu().numpy()

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'hparams': self.hparams, 'state': self.state_dict()}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location=device)
        m = cls(**ck['hparams']); m.load_state_dict(ck['state'])
        return m.to(device).eval()


def train_flow(model, x, c, epochs=50, batch_size=1024, lr=1e-3, val_fraction=0.05, patience=5, device='cpu',
               log=print):
    x = torch.as_tensor(x, dtype=torch.float32); c = torch.as_tensor(c, dtype=torch.float32)
    perm = torch.randperm(len(x)); n_val = max(1, int(val_fraction * len(x)))
    i_val, i_tr = perm[:n_val].to(device), perm[n_val:].to(device)
    model.set_standardization(x[i_tr.cpu()], c[i_tr.cpu()]); model.to(device)
    x, c = x.to(device), c.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for b in torch.split(i_tr[torch.randperm(len(i_tr), device=device)], batch_size):
            loss = -model.log_prob(x[b], c[b]).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = -model.log_prob(x[i_val], c[i_val]).mean().item()
        log(f'[Flow] epoch {ep + 1}/{epochs}  val NLL {vl:.4f}')
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log('[Flow] early stopping'); break
    model.load_state_dict(best_state)
    return model


class ConditionalGMM:

    def __init__(self, num_components=16, seed=0):
        self.num_components, self.seed = num_components, seed

    def fit(self, x, c, max_samples=300_000, log=print):
        from sklearn.mixture import GaussianMixture
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(x), min(len(x), max_samples), replace=False)
        xc = np.concatenate([x[idx], c[idx]], 1)
        self.joint = GaussianMixture(self.num_components, covariance_type='full', random_state=self.seed,
                                     reg_covar=1e-5).fit(xc)
        self.marg = GaussianMixture(max(2, self.num_components // 4), random_state=self.seed).fit(c[idx])
        log(f'[GMM] {self.num_components} components, mean train log-lik {self.joint.score(xc):.3f}')
        return self

    def anomaly(self, x, c):
        return -(self.joint.score_samples(np.concatenate([x, c], 1)) - self.marg.score_samples(c))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, 'rb') as fh:
            return pickle.load(fh)
