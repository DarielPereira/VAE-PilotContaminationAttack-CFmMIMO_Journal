import os
import pickle

import numpy as np


def _c2r_vec(h):
    return np.concatenate([h.real, h.imag], -1)


def _c2r_cov(C):
    A, B = C.real, C.imag
    return 0.5 * np.concatenate([np.concatenate([A, -B], -1), np.concatenate([B, A], -1)], -2)


def _r2c_cov(Cr):
    N = Cr.shape[-1] // 2
    A = Cr[..., :N, :N] + Cr[..., N:, N:]
    B = Cr[..., N:, :N] - Cr[..., :N, N:]
    return A + 1j * B


class GMMChannelEstimator:
    def __init__(self, num_components=16, seed=0):
        self.num_components, self.seed = num_components, seed

    def fit(self, h_norm, max_samples=300_000, log=print):
        from sklearn.mixture import GaussianMixture
        rng = np.random.default_rng(self.seed)
        x = _c2r_vec(h_norm[rng.choice(len(h_norm), min(len(h_norm), max_samples), replace=False)])
        g = GaussianMixture(self.num_components, covariance_type='full', reg_covar=1e-6,
                            random_state=self.seed).fit(x)
        self.pi, self.mu, self.C = g.weights_, g.means_, g.covariances_
        log(f'[GMM-CME] {self.num_components} components on {len(x)} normalized channels')
        return self

    def estimate(self, net, obs, ue_power):
        L, K, N, tau_p = net.num_aps, net.num_ues, net.num_antennas, net.num_pilots
        M = obs.y.shape[2]
        R = np.transpose(net.R, (2, 3, 0, 1))
        beta = np.real(np.trace(R, axis1=-2, axis2=-1)) / N
        t = net.pilot_index
        P = np.zeros((K, tau_p)); P[np.arange(K), t] = 1
        R_pilot = np.einsum('lkij,kt->ltij', R, P)
        others = ue_power * tau_p ** 2 * (R_pilot[:, t] - R) + tau_p * np.eye(N)
        scale = np.sqrt(ue_power) * tau_p * np.sqrt(beta)
        Sz = others / (scale ** 2)[..., None, None]
        z = np.transpose(obs.y, (0, 3, 2, 1))[:, t] / scale[..., None, None]
        zr, Szr = _c2r_vec(z), _c2r_cov(Sz)
        mu, C = self.mu, self.C
        Cy = C[None, None] + Szr[:, :, None]
        Cy_inv = np.linalg.inv(Cy)
        _, logdet = np.linalg.slogdet(Cy)
        d = zr[:, :, None] - mu[None, None, :, None]
        maha = np.einsum('lkgmi,lkgij,lkgmj->lkgm', d, Cy_inv, d)
        logw = np.log(self.pi)[None, None, :, None] - 0.5 * (logdet[..., None] + maha)
        w = np.exp(logw - logw.max(2, keepdims=True)); w /= w.sum(2, keepdims=True)
        G_gain = np.einsum('gij,lkgjn->lkgin', C, Cy_inv)
        est_c = mu[None, None, :, None] + np.einsum('lkgij,lkgmj->lkgmi', G_gain, d)
        h_r = np.einsum('lkgm,lkgmi->lkmi', w, est_c)
        post = C[None, None] - np.einsum('lkgij,gjn->lkgin', G_gain, C)
        spread = est_c - h_r[:, :, None]
        Ce = (np.einsum('lkgm,lkgij->lkij', w, post) + np.einsum('lkgm,lkgmi,lkgmj->lkij', w, spread, spread)) / M
        Ce = _r2c_cov(Ce) * beta[..., None, None]
        h = (h_r[..., :N] + 1j * h_r[..., N:]) * np.sqrt(beta)[..., None, None]
        H_hat = np.transpose(h, (0, 3, 2, 1)).reshape(L * N, M, K)
        return H_hat, np.transpose(Ce, (2, 3, 0, 1))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'wb') as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path):
        with open(path, 'rb') as fh:
            return pickle.load(fh)
