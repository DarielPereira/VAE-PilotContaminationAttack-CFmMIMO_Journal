from dataclasses import dataclass

import numpy as np


@dataclass
class PilotObservation:
    H: np.ndarray
    y: np.ndarray
    psi_th: np.ndarray
    psi_emp: np.ndarray
    psi_true: np.ndarray
    num_obs: int
    H_adv: np.ndarray = None


def hermitian_sqrt(R):
    w, V = np.linalg.eigh(R)
    return (V * np.sqrt(np.clip(w, 0, None))[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


def correlated_rayleigh(R, num_obs, rng):
    N, _, L, X = R.shape
    R_sqrt = hermitian_sqrt(np.transpose(R, (2, 3, 0, 1)))
    w = np.sqrt(0.5) * (rng.standard_normal((L, X, N, num_obs)) + 1j * rng.standard_normal((L, X, N, num_obs)))
    return R_sqrt @ w


def draw_channels(R, num_obs, rng, R_nlos=None, h_los=None):
    if h_los is None:
        return correlated_rayleigh(R, num_obs, rng)
    N, L, X = h_los.shape
    phase = np.exp(2j * np.pi * rng.random((L, X, 1, num_obs)))
    return correlated_rayleigh(R_nlos, num_obs, rng) + np.transpose(h_los, (1, 2, 0))[..., None] * phase


def observe_pilots(net, ue_power, num_obs, rng, adversaries=None, R_assumed=None):
    L, K, N, tau_p = net.num_aps, net.num_ues, net.num_antennas, net.num_pilots
    P = np.zeros((K, tau_p)); P[np.arange(K), net.pilot_index] = 1.0

    h = draw_channels(net.R, num_obs, rng, net.R_nlos, net.h_los)
    noise = np.sqrt(0.5) * (rng.standard_normal((L, N, num_obs, tau_p)) + 1j * rng.standard_normal((L, N, num_obs, tau_p)))
    y = np.sqrt(ue_power) * tau_p * np.einsum('lknm,kt->lnmt', h, P) + np.sqrt(tau_p) * noise

    eye = np.eye(N)[:, :, None, None]
    psi_true = ue_power * tau_p * np.einsum('ijlk,kt->ijlt', net.R, P) + eye
    psi_th = psi_true.copy() if R_assumed is None else ue_power * tau_p * np.einsum('ijlk,kt->ijlt', R_assumed, P) + eye
    H_adv = None
    if adversaries is not None:
        h_adv = draw_channels(adversaries.R, num_obs, rng, adversaries.R_nlos, adversaries.h_los)
        y = y + tau_p * np.einsum('lanm,at->lnmt', h_adv, np.sqrt(adversaries.power))
        psi_true = psi_true + tau_p * np.einsum('ijla,at->ijlt', adversaries.R, adversaries.power)
        H_adv = np.transpose(h_adv, (0, 2, 3, 1)).reshape(L * N, num_obs, -1)

    psi_emp = np.einsum('lnmt,lqmt->nqlt', y, y.conj()) / (num_obs * tau_p)
    H = np.transpose(h, (0, 2, 3, 1)).reshape(L * N, num_obs, K)
    return PilotObservation(H, y, psi_th, psi_emp, psi_true, num_obs, H_adv)


def observe_given_channels(net, H, ue_power, rng, adversaries=None, H_adv=None, R_assumed=None):
    L, K, N, tau_p, M = net.num_aps, net.num_ues, net.num_antennas, net.num_pilots, H.shape[1]
    P = np.zeros((K, tau_p)); P[np.arange(K), net.pilot_index] = 1.0
    h = H.reshape(L, N, M, K)
    noise = np.sqrt(0.5) * (rng.standard_normal((L, N, M, tau_p)) + 1j * rng.standard_normal((L, N, M, tau_p)))
    y = np.sqrt(ue_power) * tau_p * np.einsum('lnmk,kt->lnmt', h, P) + np.sqrt(tau_p) * noise
    eye = np.eye(N)[:, :, None, None]
    psi_true = ue_power * tau_p * np.einsum('ijlk,kt->ijlt', net.R, P) + eye
    psi_th = psi_true.copy() if R_assumed is None else ue_power * tau_p * np.einsum('ijlk,kt->ijlt', R_assumed, P) + eye
    if adversaries is not None:
        if H_adv is None:
            h_adv = draw_channels(adversaries.R, M, rng, adversaries.R_nlos, adversaries.h_los)
            H_adv = np.transpose(h_adv, (0, 2, 3, 1)).reshape(L * N, M, -1)
        else:
            h_adv = np.transpose(H_adv.reshape(L, N, M, -1), (0, 3, 1, 2))
        y = y + tau_p * np.einsum('lanm,at->lnmt', h_adv, np.sqrt(adversaries.power))
        psi_true = psi_true + tau_p * np.einsum('ijla,at->ijlt', adversaries.R, adversaries.power)
    psi_emp = np.einsum('lnmt,lqmt->nqlt', y, y.conj()) / (M * tau_p)
    return PilotObservation(H, y, psi_th, psi_emp, psi_true, M, H_adv)


def retransmit_pilots(net, obs, ue_power, rng, flagged_pilots, adversaries=None, R_assumed=None):
    from dataclasses import replace
    from .network import cluster_aps_dcc
    tau_p = net.num_pilots
    flagged = np.flatnonzero(flagged_pilots)
    clean = rng.permutation(np.setdiff1d(np.arange(tau_p), flagged))
    perm = np.arange(tau_p)
    for f, c in zip(flagged, clean):
        perm[f], perm[c] = c, f
    new_index = perm[net.pilot_index]
    net2 = replace(net, pilot_index=new_index, serving=cluster_aps_dcc(net.gain_db, new_index, tau_p))
    return net2, observe_given_channels(net2, obs.H, ue_power, rng, adversaries, obs.H_adv, R_assumed)
