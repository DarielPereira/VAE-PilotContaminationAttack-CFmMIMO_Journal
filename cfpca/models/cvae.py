import os

import numpy as np
import torch
import torch.nn as nn


def _mlp(d_in, dims):
    layers = []
    for h in dims:
        layers += [nn.Linear(d_in, h), nn.SiLU()]
        d_in = h
    return nn.Sequential(*layers), d_in


class ConditionalVAE(nn.Module):

    def __init__(self, input_dim=3, cond_dim=1, latent_dim=3, hidden_dims=(32, 16), beta=0.2, free_bits=0.2):
        super().__init__()
        self.hparams = dict(input_dim=input_dim, cond_dim=cond_dim, latent_dim=latent_dim,
                            hidden_dims=list(hidden_dims), beta=beta, free_bits=free_bits)
        self.beta, self.free_bits, self.cond_dim = beta, free_bits, cond_dim
        self.encoder, d = _mlp(input_dim + cond_dim, hidden_dims)
        self.fc_mu = nn.Linear(d, latent_dim)
        self.fc_logvar = nn.Linear(d, latent_dim)
        self.decoder, d = _mlp(latent_dim + cond_dim, list(reversed(hidden_dims)))
        self.fc_out = nn.Linear(d, input_dim)
        self.register_buffer('x_mean', torch.zeros(input_dim))
        self.register_buffer('x_std', torch.ones(input_dim))
        self.register_buffer('c_mean', torch.zeros(max(cond_dim, 1)))
        self.register_buffer('c_std', torch.ones(max(cond_dim, 1)))

    def set_standardization(self, x, c):
        self.x_mean.copy_(x.mean(0)); self.x_std.copy_(x.std(0) + 1e-6)
        if self.cond_dim:
            self.c_mean.copy_(c.mean(0)); self.c_std.copy_(c.std(0) + 1e-6)

    def _standardize(self, x, c):
        x = (x - self.x_mean) / self.x_std
        c = (c - self.c_mean) / self.c_std if self.cond_dim else None
        return x, c

    def _cat(self, a, c):
        return torch.cat([a, c], 1) if c is not None else a

    def forward(self, x, c=None, sample=True):
        x, c = self._standardize(x, c)
        h = self.encoder(self._cat(x, c))
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample else mu
        return self.fc_out(self.decoder(self._cat(z, c))), x, mu, logvar

    def loss(self, x, c):
        x_rec, x_std, mu, logvar = self.forward(x, c)
        recon = ((x_rec - x_std) ** 2).sum(1).mean()
        kl_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl = torch.clamp(kl_dim, min=self.free_bits).sum(1).mean()
        return recon + self.beta * kl, recon, kl

    @torch.no_grad()
    def link_statistics(self, x, c=None):
        self.eval()
        x_rec, x_std, mu, logvar = self.forward(x, c, sample=False)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return kl, ((x_rec - x_std) ** 2).sum(1), mu, logvar

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'hparams': self.hparams, 'state': self.state_dict()}, path)

    @classmethod
    def load(cls, path, device='cpu'):
        ck = torch.load(path, map_location=device)
        m = cls(**ck['hparams']); m.load_state_dict(ck['state'])
        return m.to(device).eval()


def train_vae(model, x, c, epochs=50, batch_size=1024, lr=1e-3, val_fraction=0.05, patience=5,
              device='cpu', log=print):
    x = torch.as_tensor(x, dtype=torch.float32); c = torch.as_tensor(c, dtype=torch.float32)
    perm = torch.randperm(len(x)); n_val = max(1, int(val_fraction * len(x)))
    i_val, i_tr = perm[:n_val], perm[n_val:]
    model.set_standardization(x[i_tr], c[i_tr]); model.to(device)
    x, c = x.to(device), c.to(device)
    i_val, i_tr = i_val.to(device), i_tr.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for b in torch.split(i_tr[torch.randperm(len(i_tr), device=device)], batch_size):
            loss, _, _ = model.loss(x[b], c[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl, vr, vk = model.loss(x[i_val], c[i_val])
        log(f'[VAE] epoch {ep + 1}/{epochs}  val loss {vl.item():.4f}  recon {vr.item():.4f}  KL {vk.item():.4f}')
        if vl.item() < best - 1e-5:
            best, bad = vl.item(), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log('[VAE] early stopping'); break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def ap_tokens(vae, feats, snr, device='cpu'):
    L, T, Fd = feats.shape
    x = torch.as_tensor(feats.reshape(L * T, Fd), device=device)
    c = torch.as_tensor(snr.reshape(L * T, 1), device=device)
    kl, rec, mu, logvar = vae.link_statistics(x, c)
    tok = torch.cat([kl[:, None], rec[:, None], mu, logvar, c], 1).cpu().numpy()
    return tok.reshape(L, T, -1).transpose(1, 0, 2).astype(np.float32), kl.cpu().numpy().reshape(L, T).T
