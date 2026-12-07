import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def detection_metrics(labels, probs, target_fpr=0.02):
    y = np.asarray(labels, dtype=float); p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1 - 1e-12)
    fpr, tpr, _ = roc_curve(y, p)
    return {'auc': float(roc_auc_score(y, p)),
            'tpr_at_fpr': float(np.interp(target_fpr, fpr, tpr)),
            'bce': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            'fpr_at_0.5': float(np.mean(p[y == 0] > 0.5)),
            'tpr_at_0.5': float(np.mean(p[y == 1] > 0.5))}


def uplink_se_mmse(H_hat, H, serving, C, tau_c, tau_p, ue_power):
    LN, M, K = H.shape
    N = C.shape[0]
    se = np.zeros(K)
    C_ap = C.sum(axis=3)
    groups = {}
    for k in range(K):
        groups.setdefault(serving[:, k].tobytes(), []).append(k)
    for key, ks in groups.items():
        aps = np.flatnonzero(serving[:, ks[0]])
        if len(aps) == 0:
            continue
        rows = (aps[:, None] * N + np.arange(N)).ravel()
        n = len(rows)
        C_tot = np.zeros((n, n), dtype=complex)
        for i, l in enumerate(aps):
            C_tot[i * N:(i + 1) * N, i * N:(i + 1) * N] = C_ap[:, :, l]
        Hh = np.transpose(H_hat[rows], (1, 0, 2))
        Ht = np.transpose(H[rows], (1, 0, 2))
        A = ue_power * (Hh @ np.swapaxes(Hh.conj(), 1, 2) + C_tot) + np.eye(n)
        V = np.linalg.solve(A, ue_power * Hh[:, :, ks])
        G = np.abs(np.swapaxes(V.conj(), 1, 2) @ Ht) ** 2
        sig = G[:, np.arange(len(ks)), ks]
        interf = G.sum(axis=2) - sig
        noise = (np.abs(V) ** 2).sum(axis=1)
        se[ks] = np.log2(1 + ue_power * sig / (ue_power * interf + noise)).mean(axis=0)
    return (tau_c - tau_p) / tau_c * se


def _combiners(H_hat, serving, C, ue_power):
    LN, M, K = H_hat.shape
    N = C.shape[0]
    V = np.zeros((M, LN, K), dtype=complex)
    C_ap = C.sum(axis=3)
    groups = {}
    for k in range(K):
        groups.setdefault(serving[:, k].tobytes(), []).append(k)
    for key, ks in groups.items():
        aps = np.flatnonzero(serving[:, ks[0]])
        if len(aps) == 0:
            continue
        rows = (aps[:, None] * N + np.arange(N)).ravel()
        n = len(rows)
        C_tot = np.zeros((n, n), dtype=complex)
        for i, l in enumerate(aps):
            C_tot[i * N:(i + 1) * N, i * N:(i + 1) * N] = C_ap[:, :, l]
        Hh = np.transpose(H_hat[rows], (1, 0, 2))
        A = ue_power * (Hh @ np.swapaxes(Hh.conj(), 1, 2) + C_tot) + np.eye(n)
        V[:, rows[:, None], np.asarray(ks)[None, :]] = np.linalg.solve(A, ue_power * Hh[:, :, ks])
    return V


def downlink_secrecy(H_hat, H, serving, C, tau_c, tau_p, ue_power, dl_power, H_adv=None, adv_power=None,
                     pilot_index=None, return_all=False):
    LN, M, K = H.shape
    W = _combiners(H_hat, serving, C, ue_power)
    W = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-30)
    Ht = np.transpose(H, (1, 0, 2))
    G = np.abs(np.swapaxes(Ht.conj(), 1, 2) @ W) ** 2
    sig = G[:, np.arange(K), np.arange(K)]
    rate = np.log2(1 + dl_power * sig / (dl_power * (G.sum(2) - sig) + 1))
    pre = (tau_c - tau_p) / tau_c
    eve = np.zeros((M, K)); eve_all = np.zeros((M, K))
    if H_adv is not None and adv_power is not None:
        Ga = np.abs(np.swapaxes(np.transpose(H_adv, (1, 0, 2)).conj(), 1, 2) @ W) ** 2
        tot = Ga.sum(2, keepdims=True)
        r_a = np.log2(1 + dl_power * Ga / (dl_power * (tot - Ga) + 1))
        targets = adv_power[:, pilot_index] > 0
        eve = np.where(targets[None], r_a, 0.0).max(1)
        eve_all = r_a.max(1)
    secrecy = np.clip(rate - eve, 0, None)
    out = (pre * rate.mean(0), pre * eve.mean(0), pre * secrecy.mean(0))
    if return_all:
        out += (pre * eve_all.mean(0), pre * np.clip(rate - eve_all, 0, None).mean(0))
    return out
