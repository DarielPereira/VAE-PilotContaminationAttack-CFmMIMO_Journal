from dataclasses import dataclass

import numpy as np

from .network import (transmitter_statistics, db2pow, channel_gain_db, los_probability_umi, pathloss_umi_db,
                      NOISE_POWER_DBM, SHADOW_STD_DB)


@dataclass
class Adversaries:
    num: int
    positions: np.ndarray
    R: np.ndarray
    power: np.ndarray
    R_nlos: np.ndarray = None
    h_los: np.ndarray = None

    @property
    def attacked_pilots(self):
        return np.flatnonzero(self.power.sum(axis=0) > 0)

    def labels(self, num_pilots):
        y = np.zeros(num_pilots)
        y[self.attacked_pilots] = 1
        return y


def _budgets(num_adversaries, power_mw, power_spread, rng):
    if power_spread <= 1:
        return np.full(num_adversaries, float(power_mw))
    u = 10 ** rng.uniform(-np.log10(power_spread), np.log10(power_spread), num_adversaries)
    return power_mw * num_adversaries * u / u.sum()


def d2d_gain(net, positions, rng):
    d = np.maximum(np.abs(net.ue_positions[:, None] - positions[None, :]), 1.0)
    if net.channel == '3gpp':
        los = (rng.random(d.shape) < los_probability_umi(d)) & net.los_enabled
        sf = rng.standard_normal(d.shape) * np.where(los, SHADOW_STD_DB['los'], SHADOW_STD_DB['nlos'])
        return db2pow(-pathloss_umi_db(d, los, h_bs=1.5, h_ut=1.5) + sf - NOISE_POWER_DBM)
    return db2pow(channel_gain_db(d))


def generate_adversaries(net, num_adversaries, power_mw, cell_side, asd, rng,
                         strategy='random_subset', placement='uniform', radius=None,
                         power_spread=1.0, nearest_k=3, stealth_eps=None, ue_power_mw=100.0, sniff_samples=50,
                         whiten_eps=None):
    tau_p = net.num_pilots
    power = np.zeros((num_adversaries, tau_p))
    budget = _budgets(num_adversaries, power_mw, power_spread, rng)

    if placement == 'uniform':
        positions = (rng.random(num_adversaries) + 1j * rng.random(num_adversaries)) * cell_side
    elif placement == 'colocated':
        if radius is None:
            raise ValueError('placement="colocated" requires radius')
        targets = rng.choice(tau_p, size=min(num_adversaries, tau_p), replace=False)
        positions = np.zeros(num_adversaries, dtype=complex)
        for a in range(num_adversaries):
            t = targets[a % len(targets)]
            victim = rng.choice(np.flatnonzero(net.pilot_index == t))
            pos = net.ue_positions[victim] + radius * np.exp(2j * np.pi * rng.random())
            positions[a] = complex(np.clip(pos.real, 0, cell_side), np.clip(pos.imag, 0, cell_side))
            power[a, t] = budget[a]
    else:
        raise ValueError(f'unknown placement {placement!r}')

    R, R_nlos, h_los = transmitter_statistics(net, positions, rng, asd)

    if placement == 'uniform':
        if strategy == 'random_subset':
            n_att = int(rng.integers(1, tau_p)) if tau_p > 1 else 1
            subset = rng.choice(tau_p, n_att, replace=False)
            power[:, subset] = budget[:, None] / n_att
        elif strategy == 'all':
            power[:] = budget[:, None] / tau_p
        elif strategy == 'single':
            power[:, rng.integers(tau_p)] = budget[:, None]
        elif strategy == 'sniff':
            g = d2d_gain(net, positions, rng)
            P = np.zeros((net.num_ues, tau_p)); P[np.arange(net.num_ues), net.pilot_index] = 1
            p_rx = ue_power_mw * P.T @ g
            p_hat = (p_rx + 1) * rng.gamma(sniff_samples, 1 / sniff_samples, p_rx.shape) - 1
            for a in range(num_adversaries):
                top = np.argsort(p_hat[:, a])[-nearest_k:]
                w = np.zeros(tau_p); w[top] = np.clip(p_hat[top, a], 1e-12, None)
                power[a] = budget[a] * w / w.sum()
        elif strategy == 'nearest':
            gain_adv = np.real(np.einsum('iila->la', R))
            master = np.argmax(net.gain_db, axis=0)
            for a in range(num_adversaries):
                victims = np.argsort(np.abs(net.ue_positions - positions[a]))[:nearest_k]
                w = np.zeros(tau_p)
                for k in victims:
                    w[net.pilot_index[k]] += gain_adv[master[k], a]
                power[a] = budget[a] * w / w.sum()
        else:
            raise ValueError(f'unknown strategy {strategy!r}')

    if stealth_eps is not None:
        P = np.zeros((net.num_ues, tau_p)); P[np.arange(net.num_ues), net.pilot_index] = 1
        tr_th = ue_power_mw * tau_p * np.real(np.einsum('iilk,kt->lt', net.R, P)) + net.num_antennas
        tr_adv = np.real(np.einsum('iila->la', R))
        n_on = np.maximum((power > 0).sum(0), 1)
        cap = stealth_eps / n_on[None, :] * np.min(tr_th[:, None, :] / (tau_p * tr_adv[:, :, None]), axis=0)
        power = np.minimum(power, cap) * (power > 0)

    if whiten_eps is not None:
        P = np.zeros((net.num_ues, tau_p)); P[np.arange(net.num_ues), net.pilot_index] = 1
        psi_th = ue_power_mw * tau_p * np.einsum('ijlk,kt->ltij', net.R, P) + np.eye(net.num_antennas)
        w, V = np.linalg.eigh(psi_th)
        isq = V @ (w[..., None] ** -0.5 * np.conj(np.swapaxes(V, -1, -2)))
        excess = tau_p * np.einsum('at,ijla->ltij', power, R)
        lam = np.linalg.eigvalsh(isq @ excess @ isq)[..., -1].max(0)
        power = power * np.minimum(1.0, whiten_eps / np.maximum(lam, 1e-12))[None, :]

    return Adversaries(num_adversaries, positions, R, power, R_nlos, h_los)
