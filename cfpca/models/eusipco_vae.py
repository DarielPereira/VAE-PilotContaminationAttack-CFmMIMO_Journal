import os

import torch
import torch.nn as nn
from tqdm import tqdm


class EusipcoVAE(nn.Module):
    def __init__(self, input_dim=16, latent_dim=6, hidden_dims=(16, 8), beta=0.2, free_bits=0.2):
        super().__init__()
        self.beta, self.free_bits = beta, free_bits
        enc, d = [], input_dim
        for h in hidden_dims:
            enc += [nn.Linear(d, h), nn.ReLU()]; d = h
        self.encoder = nn.Sequential(*enc)
        self.fc_mu = nn.Linear(d, latent_dim)
        self.fc_logvar = nn.Linear(d, latent_dim)
        dec, d = [], latent_dim
        for h in reversed(hidden_dims):
            dec += [nn.Linear(d, h), nn.ReLU()]; d = h
        dec.append(nn.Linear(d, input_dim))
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar

    def loss(self, x):
        x_rec, mu, logvar = self.forward(x)
        recon = ((x_rec - x) ** 2).sum() / x.size(0)
        kl = torch.clamp(-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()), min=self.free_bits).sum(1).mean()
        return recon + self.beta * kl

    @torch.no_grad()
    def kl(self, x):
        self.eval()
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device='cpu'):
        sd = torch.load(path, map_location=device)
        enc = sorted(k for k in sd if k.startswith('encoder.') and k.endswith('.weight'))
        hidden = tuple(sd[k].shape[0] for k in enc)
        m = cls(input_dim=sd[enc[0]].shape[1], latent_dim=sd['fc_mu.weight'].shape[0], hidden_dims=hidden)
        m.load_state_dict(sd)
        return m.to(device).eval()


def train_eusipco_vae(model, x, epochs=20, batch_size=32, lr=1e-4, device='cpu', log=print):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train(); total = torch.zeros((), device=device)
        batches = torch.split(torch.randperm(len(x), device=device), batch_size)
        for b in tqdm(batches, desc=f'epoch {ep + 1}/{epochs}', leave=False, mininterval=1.0):
            loss = model.loss(x[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            total += loss.detach() * len(b)
        log(f'[EUSIPCO-VAE] epoch {ep + 1}/{epochs}  loss {total.item() / len(x):.4f}')
    return model
