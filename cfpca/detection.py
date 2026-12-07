import numpy as np
import torch
from scipy.stats import norm as gaussian

FUSION_WIDTH = 0.25
FUSIONS = {'fused': (('wvae', 'cvae_u'), 'max'),
           'fused_flow': (('wvae', 'flow_topk'), 'max'),
           'fused_stouffer': (('wvae', 'cvae_u'), 'stouffer')}

from .features import covariance_features, block_real, supervised_features, whitened_features
from .models import ConditionalVAE, EusipcoVAE, ConditionalFlow, ConditionalGMM, SupervisedDNN, ap_tokens

TAIL = {'tp_hoang': 'right', 'vote_atiya': 'right', 'cvae_u': 'right', 'eusipco': 'left',
        'flow_topk': 'right', 'gmm_topk': 'right', 'wvae': 'right', 'wflow_topk': 'right', 'wgmm_topk': 'right',
        'rmt_lmax': 'right', 'rmt_raw': 'right', **{f: 'right' for f in FUSIONS}}
TOP_K = 3


def prob_quantile(scores, clean_scores, tail, target_fpr=0.02):
    clean = np.asarray(clean_scores)
    scale = 0.5 * 1.4826 * np.median(np.abs(clean - np.median(clean))) + 1e-12
    if tail == 'left':
        z = (scores - np.quantile(clean, target_fpr)) / scale
    else:
        z = -(scores - np.quantile(clean, 1 - target_fpr)) / scale
    return 1.0 / (1.0 + np.exp(np.clip(z, -50, 50)))


def prob_gaussian(scores, mu, sigma, tail='left', k=2.0):
    if tail == 'left':
        return 1.0 / (1.0 + np.exp(np.clip((scores - (mu - k * sigma)) / (0.5 * sigma), -50, 50)))
    return 1.0 / (1.0 + np.exp(np.clip(-(scores - (mu + k * sigma)) / (0.5 * sigma), -50, 50)))


class DetectorSuite:

    def __init__(self, checkpoint_dir, device='cpu', target_fpr=0.02):
        from pathlib import Path
        d = Path(checkpoint_dir)
        self.device, self.target_fpr = device, target_fpr
        self.cvae = ConditionalVAE.load(d / 'cvae.pt', device)
        self.eusipco = EusipcoVAE.load(d / 'eusipco_vae.pth', device) if (d / 'eusipco_vae.pth').exists() else None
        self.flow = ConditionalFlow.load(d / 'flow.pt', device) if (d / 'flow.pt').exists() else None
        self.gmm = ConditionalGMM.load(d / 'gmm.pkl') if (d / 'gmm.pkl').exists() else None
        self.dnn = SupervisedDNN.load(d / 'dnn_choudhury.pt', device) if (d / 'dnn_choudhury.pt').exists() else None
        self.top_k = TOP_K
        self.wvae = ConditionalVAE.load(d / 'cvae_w.pt', device) if (d / 'cvae_w.pt').exists() else None

        self.wflow = ConditionalFlow.load(d / 'flow_w.pt', device) if (d / 'flow_w.pt').exists() else None
        self.wgmm = ConditionalGMM.load(d / 'gmm_w.pkl') if (d / 'gmm_w.pkl').exists() else None
        self.names = (['tp_hoang', 'vote_atiya'] + (['eusipco'] if self.eusipco else []) + ['cvae_u']
                      + (['flow_topk'] if self.flow else []) + (['gmm_topk'] if self.gmm else [])
                      + (['dnn_choudhury'] if self.dnn else []) + ['rmt_lmax', 'rmt_raw']
                      + (['wvae'] if self.wvae else []) + (['wflow_topk'] if self.wflow else [])
                      + (['wgmm_topk'] if self.wgmm else []))
        self.names += [f for f, (br, _) in FUSIONS.items() if all(b in self.names for b in br)]
        self.lambda_alpha = None
        self.calib = None
        self.atiya_eps = None

    @torch.no_grad()
    def scores(self, psi_emp, psi_th):
        L, T = psi_emp.shape[2:]
        feats, snr = covariance_features(psi_emp)
        tokens, _ = ap_tokens(self.cvae, feats, snr, self.device)
        recon = tokens[..., 1]
        topk = lambda x: np.sort(x, axis=1)[:, -self.top_k:].mean(1)
        ratio = np.real(np.einsum('ii...->...', psi_emp)) / np.real(np.einsum('ii...->...', psi_th))
        out = {'tp_hoang': np.real(np.einsum('iilt->t', psi_emp)) / np.real(np.einsum('iilt->t', psi_th)),
               'vote_atiya': (np.abs(ratio - 1) > self.atiya_eps).mean(0) if self.atiya_eps is not None
               else np.abs(ratio - 1).mean(0),
               'cvae_u': topk(recon)}
        if self.flow is not None or self.gmm is not None:
            x, c = feats.reshape(L * T, -1), snr.reshape(L * T, 1)
            if self.flow is not None:
                out['flow_topk'] = topk(self.flow.anomaly(x, c, self.device).reshape(L, T).T)
            if self.gmm is not None:
                out['gmm_topk'] = topk(self.gmm.anomaly(x, c).reshape(L, T).T)
        wf, wc, lw = whitened_features(psi_emp, psi_th)
        out['rmt_lmax'] = topk(lw[..., -1].T)
        out['rmt_raw'] = np.linalg.eigvalsh(np.transpose(psi_emp, (2, 3, 0, 1)))[..., -1].real.mean(0)
        xw, cw = wf.reshape(L * T, -1), wc.reshape(L * T, 1)
        if self.wvae is not None:
            _, rec_w, _, _ = self.wvae.link_statistics(torch.as_tensor(xw, device=self.device),
                                                       torch.as_tensor(cw, device=self.device))
            out['wvae'] = topk(rec_w.cpu().numpy().reshape(L, T).T)
        if self.wflow is not None:
            out['wflow_topk'] = topk(self.wflow.anomaly(xw, cw, self.device).reshape(L, T).T)
        if self.wgmm is not None:
            out['wgmm_topk'] = topk(self.wgmm.anomaly(xw, cw).reshape(L, T).T)
        for f in FUSIONS:
            if f in self.names:
                out[f] = self._fuse(out, f)
        if self.dnn is not None:
            out['dnn_choudhury'] = self.dnn.predict(supervised_features(psi_emp, psi_th), self.device)
        if self.eusipco is not None:
            tr = np.real(np.einsum('ii...->...', psi_emp))
            x = torch.as_tensor(block_real(psi_emp / (tr + 1e-12)), device=self.device)
            out['eusipco'] = self.eusipco.kl(x).cpu().numpy().reshape(L, T).mean(0)
        return out

    fusion_ref = None

    def _pvalue(self, b, x):
        ref = self.fusion_ref[b]
        x99, sig = self.fusion_tail[b]
        p_emp = np.maximum(1.0 - np.searchsorted(ref, x, side='right') / len(ref), 0.01)
        log_tail = (np.log(0.02) + gaussian.logsf((x - x99) / sig)) / np.log(10)
        return np.where(x > x99, log_tail, np.log10(p_emp))

    def _fuse(self, out, name='fused'):
        branches, rule = FUSIONS[name]
        xs = [np.log(np.maximum(out[b], 1e-12)) for b in branches]
        if getattr(self, 'fusion_ref', None) is None:
            return np.max(xs, axis=0)
        logp = [self._pvalue(b, x) for b, x in zip(branches, xs)]
        if rule == 'max':
            return -np.min(logp, axis=0)
        z = [-gaussian.ppf(np.clip(10.0 ** lp, 1e-300, 1.0)) for lp in logp]
        return -gaussian.logsf(np.sum(z, axis=0) / np.sqrt(len(z))) / np.log(10)

    def calibrate_atiya(self, clean_ratios):
        self.atiya_eps = float(np.quantile(np.abs(np.concatenate(clean_ratios) - 1), 1 - self.target_fpr))

    def calibrate(self, clean_score_dicts, clean_groups=None):
        fused = [f for f in FUSIONS if f in self.names]
        if fused:
            branches = sorted({b for f in fused for b in FUSIONS[f][0]})
            self.fusion_ref = {b: np.sort(np.log(np.maximum(np.concatenate([s[b] for s in clean_score_dicts]), 1e-12)))
                               for b in branches}
            self.fusion_tail = {b: (float(np.quantile(r, 0.99)),
                                    float(1.4826 * np.median(np.abs(r - np.median(r)))) + 1e-9)
                                for b, r in self.fusion_ref.items()}
            for s in clean_score_dicts:
                for f in fused:
                    s[f] = self._fuse(s, f)
        g_all = (np.concatenate(clean_groups) if clean_groups is not None
                 else np.ones(sum(len(s[self.names[0]]) for s in clean_score_dicts), int))
        self.groups = np.unique(g_all)
        self.calib, self.eusipco_fit = {}, {}
        for g in self.groups:
            sel = g_all == g
            self.calib[g] = {d: np.concatenate([s[d] for s in clean_score_dicts])[sel] for d in self.names}
            if 'eusipco' in self.names:
                self.eusipco_fit[g] = gaussian.fit(self.calib[g]['eusipco'])

    def probabilities(self, scores, groups=None):
        assert self.calib is not None, 'call calibrate() with attack-free networks first'
        T = len(scores[self.names[0]])
        g = np.ones(T, int) if groups is None else np.asarray(groups)
        g = self.groups[np.argmin(np.abs(g[:, None] - self.groups[None, :]), axis=1)]
        p = {d: np.zeros(T) for d in self.names}
        for gv in np.unique(g):
            sel = g == gv
            cal = self.calib[gv]
            for d in self.names:
                if d == 'dnn_choudhury':
                    p[d][sel] = scores[d][sel]
                elif d == 'vote_atiya':
                    p[d][sel] = 1.0 / (1.0 + np.exp(-(scores[d][sel] - 0.5) / 0.1))
                elif d in FUSIONS:
                    eta = np.quantile(cal[d], 1 - self.target_fpr)
                    p[d][sel] = 1.0 / (1.0 + np.exp(-np.clip((scores[d][sel] - eta) / FUSION_WIDTH, -50, 50)))
                elif d == 'eusipco':
                    p[d][sel] = prob_gaussian(scores[d][sel], *self.eusipco_fit[gv], tail='left')
                else:
                    p[d][sel] = prob_quantile(scores[d][sel], cal[d], TAIL[d], self.target_fpr)
        return p
