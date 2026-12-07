import numpy as np


def trace(Psi):
    return np.real(np.einsum('ii...->...', Psi))


def covariance_features(Psi):
    N = Psi.shape[0]
    tr = trace(Psi)
    Pn = Psi / (tr + 1e-12)
    diag = np.stack([np.real(Pn[i, i]) for i in range(N - 1)], axis=-1)
    iu = np.triu_indices(N, 1)
    off = np.moveaxis(Pn[iu[0], iu[1]], 0, -1)
    feats = np.concatenate([diag, off.real, off.imag], axis=-1).astype(np.float32)
    return feats, np.log10(tr + 1e-12).astype(np.float32)


def block_real(Psi):
    X = np.transpose(Psi, (2, 3, 0, 1))
    B = np.concatenate([np.concatenate([X.real, X.imag], -1), np.concatenate([-X.imag, X.real], -1)], -2)
    return B.reshape(X.shape[0] * X.shape[1], -1).astype(np.float32)


def supervised_features(psi_emp, psi_th, num_aps=5):
    N, _, L, T = psi_emp.shape
    tr_th = np.real(np.einsum('iilt->lt', psi_th))
    ratio = np.real(np.einsum('iilt->lt', psi_emp)) / tr_th
    eig = np.linalg.eigvalsh(np.transpose(psi_emp, (2, 3, 0, 1)))[..., ::-1] / tr_th[..., None]
    order = np.argsort(-ratio, axis=0)[:min(num_aps, L)]
    t = np.arange(T)[None, :]
    f = np.concatenate([np.log10(eig[order, t] + 1e-9), np.log10(ratio[order, t] + 1e-9)[..., None]], -1)
    if f.shape[0] < num_aps:
        f = np.concatenate([f, np.repeat(f[-1:], num_aps - f.shape[0], 0)], 0)
    return np.transpose(f, (1, 0, 2)).reshape(T, -1).astype(np.float32)


def whitened_features(psi_emp, psi_th):
    N = psi_emp.shape[0]
    Pt, Pe = np.transpose(psi_th, (2, 3, 0, 1)), np.transpose(psi_emp, (2, 3, 0, 1))
    w, V = np.linalg.eigh(0.5 * (Pt + np.swapaxes(Pt.conj(), -1, -2)))
    S_inv = (V / np.sqrt(np.clip(w, 1e-12, None))[..., None, :]) @ np.swapaxes(V.conj(), -1, -2)
    W = S_inv @ Pe @ S_inv
    lw, U = np.linalg.eigh(0.5 * (W + np.swapaxes(W.conj(), -1, -2)))
    logW = (U * np.log(np.clip(lw, 1e-6, None))[..., None, :]) @ np.swapaxes(U.conj(), -1, -2)
    diag = np.real(np.diagonal(logW, axis1=-2, axis2=-1))
    iu = np.triu_indices(N, 1)
    off = logW[..., iu[0], iu[1]]
    feats = np.concatenate([diag, off.real, off.imag], -1).astype(np.float32)
    return feats, np.log10(np.real(np.trace(Pt, axis1=-2, axis2=-1))).astype(np.float32), lw


def whitened_eigenvalues(psi_emp, psi_th):
    return whitened_features(psi_emp, psi_th)[2]
