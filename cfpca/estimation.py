import numpy as np

ESTIMATORS = ['agnostic', 'oas', 'mp', 'mp_emp', 'mp_fflow', 'oracle']


def _to_batch(X):
    return np.transpose(X, (2, 3, 0, 1))


def _from_batch(X):
    return np.transpose(X, (2, 3, 0, 1))


def _herm(X):
    return 0.5 * (X + np.swapaxes(X.conj(), -1, -2))


def _eig_fn(X, f):
    w, V = np.linalg.eigh(_herm(X))
    return (V * f(w)[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)


def psd_part(X):
    return _from_batch(_eig_fn(_to_batch(X), lambda w: np.clip(w, 0, None)))


def mp_correction(psi_th, psi_emp, p_attack, num_obs, edge=None):
    N = psi_th.shape[0]
    edge = (1 + np.sqrt(N / num_obs)) ** 2 if edge is None else edge
    Pt, Pe = _to_batch(psi_th), _to_batch(psi_emp)
    S = _eig_fn(Pt, np.sqrt)
    S_inv = _eig_fn(Pt, lambda w: 1 / np.sqrt(w))
    W = _herm(S_inv @ Pe @ S_inv)
    lw, U = np.linalg.eigh(W)
    lf = 1.0 + p_attack[None, :, None] * (np.where(lw > edge, lw, 1.0) - 1.0)
    return _from_batch(S @ ((U * lf[..., None, :]) @ np.swapaxes(U.conj(), -1, -2)) @ S)


def oas_covariance(psi_th, psi_emp, num_obs):
    N, n = psi_th.shape[0], num_obs
    Pt, Pe = _to_batch(psi_th), _to_batch(psi_emp)
    S, S_inv = _eig_fn(Pt, np.sqrt), _eig_fn(Pt, lambda w: 1 / np.sqrt(w))
    W = _herm(S_inv @ Pe @ S_inv)
    tr = np.real(np.trace(W, axis1=-2, axis2=-1))
    tr2 = np.real(np.trace(W @ W, axis1=-2, axis2=-1))
    rho = ((1 - 2 / N) * tr2 + tr ** 2) / np.maximum((n + 1 - 2 / N) * (tr2 - tr ** 2 / N), 1e-12)
    rho = np.clip(rho, 0, 1)[..., None, None]
    W_oas = (1 - rho) * W + rho * (tr / N)[..., None, None] * np.eye(N)
    return _from_batch(S @ W_oas @ S)


def pilot_covariance(method, obs, p_attack=None, edge=None):
    if method == 'agnostic':
        return obs.psi_th
    if method == 'oracle':
        return obs.psi_true
    if method == 'oas':
        return oas_covariance(obs.psi_th, obs.psi_emp, obs.num_obs)
    if method in ('mp', 'mp_fflow'):
        return mp_correction(obs.psi_th, obs.psi_emp, p_attack, obs.num_obs)
    if method == 'mp_emp':
        return mp_correction(obs.psi_th, obs.psi_emp, p_attack, obs.num_obs, edge=edge)
    raise ValueError(method)


def lmmse_estimate(net, obs, psi, ue_power):
    L, K, N, tau_p = net.num_aps, net.num_ues, net.num_antennas, net.num_pilots
    Rk = _to_batch(net.R)
    A = Rk @ np.linalg.inv(_to_batch(psi)[:, net.pilot_index])
    Y = np.transpose(obs.y, (0, 3, 1, 2))[:, net.pilot_index]
    H_hat = np.sqrt(ue_power) * A @ Y
    C = psd_part(_from_batch(Rk - ue_power * tau_p * A @ Rk))
    return np.transpose(H_hat, (0, 2, 3, 1)).reshape(L * N, obs.num_obs, K), C


def true_error_covariance(net, psi, psi_true, ue_power):
    tau_p = net.num_pilots
    Rk = _to_batch(net.R)
    Si = np.linalg.inv(_to_batch(psi)[:, net.pilot_index])
    Pt = _to_batch(psi_true)[:, net.pilot_index]
    C = Rk - 2 * ue_power * tau_p * Rk @ Si @ Rk + ue_power * tau_p * Rk @ Si @ Pt @ Si @ Rk
    return psd_part(_from_batch(_herm(C)))


def nmse_per_ue(H, H_hat, serving, num_antennas):
    mask = np.repeat(serving, num_antennas, axis=0)[:, None, :]
    num = (np.abs(H - H_hat) ** 2 * mask).sum(axis=(0, 1))
    den = (np.abs(H) ** 2 * mask).sum(axis=(0, 1))
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
