from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..adversary import generate_adversaries
from ..config import SystemConfig, TrainingConfig
from ..features import covariance_features, block_real, trace, supervised_features, whitened_features
from ..models import (ConditionalVAE, train_vae, EusipcoVAE, train_eusipco_vae, ConditionalFlow, train_flow,
                      ConditionalGMM, SupervisedDNN, train_supervised, GMMChannelEstimator)
from ..network import random_network
from ..pilot_signals import observe_pilots, draw_channels


def _device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _seed_all(seed):
    np.random.seed(seed); torch.manual_seed(seed)


def generate_training_data(num_antennas, out_dir, scale=1.0, seed=None, channel='local'):
    sys_cfg, cfg = replace(SystemConfig(), channel=channel), TrainingConfig()
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    M, p = sys_cfg.num_observations, sys_cfg.ue_power_mw
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    X, C = [], []
    for _ in tqdm(range(max(2, int(cfg.vae_setups * scale))), desc=f'[N={num_antennas}] stage-1 data (clean links)'):
        net = random_network(sys_cfg, rng, num_antennas)
        f, snr = covariance_features(observe_pilots(net, p, M, rng).psi_emp)
        X.append(f.reshape(-1, f.shape[-1])); C.append(snr.reshape(-1, 1))
    np.savez_compressed(out / 'stage1_links.npz', X=np.concatenate(X), C=np.concatenate(C))


def generate_supervised_data(num_antennas, out_dir, scale=1.0, seed=None, channel='local'):
    sys_cfg, cfg = replace(SystemConfig(), channel=channel), TrainingConfig()
    rng = np.random.default_rng((cfg.seed if seed is None else seed) + 7)
    X, Y = [], []
    for _ in tqdm(range(max(4, int(cfg.supervised_setups * scale))), desc=f'[N={num_antennas}] supervised data'):
        net = random_network(sys_cfg, rng, num_antennas)
        adv = None
        if rng.random() < 0.5:
            adv = generate_adversaries(net, int(rng.integers(1, 61)), 10 ** rng.uniform(0, np.log10(200)),
                                       sys_cfg.cell_side_m, sys_cfg.asd_for(channel), rng,
                                       strategy=str(rng.choice(['random_subset', 'sniff'])),
                                       power_spread=float(rng.choice([1, 3, 10])), ue_power_mw=sys_cfg.ue_power_mw)
        o = observe_pilots(net, sys_cfg.ue_power_mw, sys_cfg.num_observations, rng, adv)
        X.append(supervised_features(o.psi_emp, o.psi_th))
        Y.append(adv.labels(net.num_pilots) if adv is not None else np.zeros(net.num_pilots))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / 'stage3_supervised.npz', X=np.concatenate(X), y=np.concatenate(Y))


def train_supervised_dnn(num_antennas, data_dir, ckpt_dir, epochs=None, seed=42):
    _seed_all(seed)
    d = np.load(Path(data_dir) / 'stage3_supervised.npz')
    model = SupervisedDNN(d['X'].shape[1])
    model = train_supervised(model, d['X'], d['y'], epochs=epochs or 40, device=_device())
    model.to('cpu').save(str(Path(ckpt_dir) / 'dnn_choudhury.pt'))


def generate_whitened_data(num_antennas, out_dir, scale=1.0, seed=None, channel='local'):
    sys_cfg, cfg = replace(SystemConfig(), channel=channel), TrainingConfig()
    rng = np.random.default_rng((cfg.seed if seed is None else seed) + 3)
    X, C = [], []
    for _ in tqdm(range(max(2, int(cfg.vae_setups * scale))), desc=f'[N={num_antennas}] whitened clean links'):
        net = random_network(sys_cfg, rng, num_antennas)
        o = observe_pilots(net, sys_cfg.ue_power_mw, sys_cfg.num_observations, rng)
        f, c, _ = whitened_features(o.psi_emp, o.psi_th)
        X.append(f.reshape(-1, f.shape[-1])); C.append(c.reshape(-1, 1))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out_dir) / 'stage1_whitened.npz', X=np.concatenate(X), C=np.concatenate(C))


def train_whitened_models(num_antennas, data_dir, ckpt_dir, epochs=None, seed=42):
    cfg = TrainingConfig(); _seed_all(seed)
    d = np.load(Path(data_dir) / 'stage1_whitened.npz')
    vae = ConditionalVAE(input_dim=d['X'].shape[1], cond_dim=1, latent_dim=num_antennas ** 2 - 1,
                         hidden_dims=cfg.vae_hidden(num_antennas), beta=cfg.vae_beta, free_bits=cfg.vae_free_bits)
    vae = train_vae(vae, d['X'], d['C'], epochs=epochs or cfg.vae_epochs, batch_size=cfg.vae_batch,
                    lr=cfg.vae_lr, patience=cfg.patience, device=_device())
    vae.to('cpu').save(str(Path(ckpt_dir) / 'cvae_w.pt'))
    flow = train_flow(ConditionalFlow(input_dim=d['X'].shape[1], cond_dim=1), d['X'], d['C'],
                      epochs=epochs or cfg.vae_epochs, batch_size=cfg.vae_batch, lr=cfg.vae_lr,
                      patience=cfg.patience, device=_device())
    flow.to('cpu').save(str(Path(ckpt_dir) / 'flow_w.pt'))
    ConditionalGMM(seed=seed).fit(d['X'], d['C']).save(str(Path(ckpt_dir) / 'gmm_w.pkl'))


def train_gmm_channel_estimator(num_antennas, ckpt_dir, scale=1.0, seed=42, channel='local'):
    sys_cfg = replace(SystemConfig(), channel=channel)
    rng = np.random.default_rng(seed + 11)
    H = []
    for _ in tqdm(range(max(2, int(300 * scale))), desc=f'[N={num_antennas}] GMM-CME channel samples'):
        net = random_network(sys_cfg, rng, num_antennas)
        h = draw_channels(net.R, 4, rng, net.R_nlos, net.h_los)
        beta = np.real(np.einsum('iilk->lk', net.R)) / num_antennas
        H.append(np.transpose(h / np.sqrt(beta)[..., None, None], (0, 1, 3, 2)).reshape(-1, num_antennas))
    GMMChannelEstimator(seed=seed).fit(np.concatenate(H)).save(str(Path(ckpt_dir) / 'gmm_cme.pkl'))


def train_cvae(num_antennas, data_dir, ckpt_dir, epochs=None, seed=42):
    cfg = TrainingConfig(); _seed_all(seed)
    d1 = np.load(Path(data_dir) / 'stage1_links.npz')
    vae = ConditionalVAE(input_dim=d1['X'].shape[1], cond_dim=1, latent_dim=num_antennas ** 2 - 1,
                         hidden_dims=cfg.vae_hidden(num_antennas), beta=cfg.vae_beta, free_bits=cfg.vae_free_bits)
    vae = train_vae(vae, d1['X'], d1['C'], epochs=epochs or cfg.vae_epochs, batch_size=cfg.vae_batch,
                    lr=cfg.vae_lr, patience=cfg.patience, device=_device())
    vae.to('cpu').save(str(Path(ckpt_dir) / 'cvae.pt'))
    return vae


def train_density_models(num_antennas, data_dir, ckpt_dir, epochs=None, seed=42):
    cfg = TrainingConfig(); _seed_all(seed)
    d1 = np.load(Path(data_dir) / 'stage1_links.npz')
    flow = ConditionalFlow(input_dim=d1['X'].shape[1], cond_dim=1)
    flow = train_flow(flow, d1['X'], d1['C'], epochs=epochs or cfg.vae_epochs, batch_size=cfg.vae_batch,
                      lr=cfg.vae_lr, patience=cfg.patience, device=_device())
    flow.to('cpu').save(str(Path(ckpt_dir) / 'flow.pt'))
    ConditionalGMM(seed=seed).fit(d1['X'], d1['C']).save(str(Path(ckpt_dir) / 'gmm.pkl'))


def train_eusipco(num_antennas, ckpt_dir, scale=1.0, epochs=None, seed=42, channel='local'):
    sys_cfg, cfg = replace(SystemConfig(), channel=channel), TrainingConfig()
    rng = np.random.default_rng(seed); _seed_all(seed)
    X = []
    for _ in tqdm(range(max(2, int(cfg.eusipco_setups * scale))), desc=f'[N={num_antennas}] EUSIPCO data (Psi_th)'):
        net = random_network(sys_cfg, rng, num_antennas, cell_side=cfg.eusipco_cell_side_m)
        psi = observe_pilots(net, sys_cfg.ue_power_mw, 1, rng).psi_th
        X.append(block_real(psi / trace(psi)))
    X = np.concatenate(X)
    model = EusipcoVAE(input_dim=X.shape[1], latent_dim=3 * num_antennas, hidden_dims=cfg.eusipco_hidden(num_antennas))
    model = train_eusipco_vae(model, X, epochs=epochs or cfg.eusipco_epochs, batch_size=cfg.eusipco_batch,
                              lr=cfg.eusipco_lr, device=_device())
    model.to('cpu').save(str(Path(ckpt_dir) / 'eusipco_vae.pth'))
