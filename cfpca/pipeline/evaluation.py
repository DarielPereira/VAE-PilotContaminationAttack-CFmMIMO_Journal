import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ..adversary import generate_adversaries
from ..config import SystemConfig, EvalConfig, checkpoint_name
from ..detection import DetectorSuite, TOP_K
from ..models import GMMChannelEstimator
from ..estimation import (ESTIMATORS as LMMSE_ESTIMATORS, pilot_covariance, lmmse_estimate, nmse_per_ue,
                          true_error_covariance)
from ..features import whitened_eigenvalues
from ..metrics import detection_metrics, uplink_se_mmse, downlink_secrecy
from ..network import random_network
from ..pilot_signals import observe_pilots, retransmit_pilots, draw_channels
from ..results import save_seed_result

RETRANSMISSION = {'retx_atiya': ('vote_atiya', True), 'retx_proposed': (None, True), 'retx_ideal': (None, False)}
ESTIMATORS = LMMSE_ESTIMATORS + ['gmm_cme'] + list(RETRANSMISSION)
SE_METHODS = ['agnostic', 'oas', 'gmm_cme', 'mp', 'mp_emp', 'mp_fflow', 'retx_atiya', 'oracle', 'no_attack']
SE_BLOCKS = ('se_all', 'se_attacked', 'dl_se_all', 'dl_se_attacked', 'dl_eve_rate', 'dl_secrecy_attacked',
             'dl_eve_rate_alleve', 'dl_secrecy_attacked_alleve', 'dl_secrecy_all_alleve')
C_BLOCKS = ('se_all_ctrue', 'se_all_c0', 'dl_secrecy_attacked_ctrue', 'dl_secrecy_attacked_c0')
C_METHODS = ['agnostic', 'oas', 'mp', 'oracle']


def estimated_statistics(net, num_samples, rng, adversaries=None, ue_power=None):
    if not num_samples:
        return None
    n = int(num_samples)
    h = draw_channels(net.R, n, rng, net.R_nlos, net.h_los)
    R_hat = np.einsum('lknm,lkqm->lknq', h, h.conj()) / n
    if adversaries is not None:
        g = draw_channels(adversaries.R, n, rng, adversaries.R_nlos, adversaries.h_los)
        Ra = np.einsum('lanm,laqm->lanq', g, g.conj()) / n
        share = adversaries.power[:, net.pilot_index] / ue_power
        share = share / np.bincount(net.pilot_index, minlength=net.num_pilots)[net.pilot_index][None, :]
        R_hat = R_hat + np.einsum('ak,lanq->lknq', share, Ra)
    return np.transpose(R_hat, (2, 3, 0, 1))


def _point_params(scen, value, rng):
    sweep = scen['sweep']
    A_rng = scen.get('num_adversaries')
    A = value if sweep == 'A' else int(rng.integers(A_rng[0], A_rng[1] + 1))
    pick = lambda key, default=None: value if sweep == key else scen.get(key, default)
    p_a = scen['p_total'] / A if scen.get('p_total') else pick('p_a')
    return dict(A=int(A), p_a=p_a, radius=pick('radius'), placement=scen.get('placement', 'uniform'),
                pilot_ratio=pick('pilot_ratio', 1.0), strategy=scen.get('strategy', 'random_subset'),
                power_spread=pick('power_spread') or 1.0, stealth_eps=pick('stealth_eps'), whiten_eps=pick('whiten_eps'),
                M=pick('M'), top_k=pick('top_k'), r_samples=pick('r_samples'),
                r_contaminated=scen.get('r_contaminated', False))


def run_scenario(name, seed, results_dir, checkpoint_root, num_setups=None, compute_se=None,
                 save_samples=True, log=print):
    torch.set_num_threads(1)
    ev = EvalConfig()
    scen = ev.scenarios[name]
    sys_cfg = replace(SystemConfig(), channel=scen.get('channel', 'local'), los=scen.get('los', True))
    N = scen.get('N', 2)
    n_setups = num_setups or ev.num_setups
    compute_se = scen.get('se', False) if compute_se is None else compute_se
    rng = np.random.default_rng(1000 * seed + sum(map(ord, name)))
    p, M, side = sys_cfg.ue_power_mw, sys_cfg.num_observations, sys_cfg.cell_side_m
    asd = sys_cfg.asd_for(sys_cfg.channel)
    det = DetectorSuite(Path(checkpoint_root) / checkpoint_name(N, sys_cfg.channel), target_fpr=ev.target_fpr)
    driver = ev.estimator_driver if ev.estimator_driver in det.names else 'cvae_u'
    ckpt_dir = Path(checkpoint_root) / checkpoint_name(N, sys_cfg.channel)
    gmm_cme = GMMChannelEstimator.load(ckpt_dir / 'gmm_cme.pkl') if (ckpt_dir / 'gmm_cme.pkl').exists() else None

    def pilot_groups(net):
        return np.bincount(net.pilot_index, minlength=net.num_pilots)

    def calibrate(pp):
        det.top_k = pp['top_k'] or TOP_K
        obs_list, groups = [], []
        for _ in tqdm(range(ev.num_calibration_setups), desc=f'{name} s{seed} calibration', leave=False):
            net = random_network(sys_cfg, rng, N, pp['pilot_ratio'])
            o = observe_pilots(net, p, pp['M'] or M, rng, R_assumed=estimated_statistics(net, pp['r_samples'], rng))
            obs_list.append((o.psi_emp, o.psi_th)); groups.append(pilot_groups(net))
        lmax = np.concatenate([whitened_eigenvalues(e, t)[..., -1].ravel() for e, t in obs_list])
        m_obs = pp['M'] or M
        edge = (1 + np.sqrt(N / m_obs)) ** 2
        det.lambda_alpha = float(np.quantile(lmax, 1 - ev.spectral_alpha))
        spectral.clear()
        spectral.update(M=m_obs, lambda_plus=float(edge), lambda_alpha=det.lambda_alpha,
                        exceed_plus=float(np.mean(lmax > edge)),
                        quantiles={str(q): float(np.quantile(lmax, q)) for q in (0.5, 0.9, 0.95, 0.98, 0.99)})
        det.calibrate_atiya([(np.real(np.einsum('ii...->...', e)) / np.real(np.einsum('ii...->...', t))).ravel()
                             for e, t in obs_list])
        det.calibrate([det.scores(e, t) for e, t in obs_list], groups)

    spectral = {}
    if not scen.get('recalibrate'):
        calibrate(_point_params(scen, scen['values'][0], np.random.default_rng(0)))
    c_sens = compute_se and scen.get('c_sensitivity', False)
    m_test = ev.test_blocks

    res = {'scenario': name, 'seed': seed, 'N': N, 'channel': sys_cfg.channel, 'sweep': scen['sweep'], 'values': [], 'num_setups': n_setups,
           'estimator_driver': driver, 'los': sys_cfg.los, 'detection': {d: [] for d in det.names},
           'nmse_attacked_db': {e: [] for e in ESTIMATORS}, 'nmse_clean_db': {e: [] for e in ESTIMATORS},
           'causal': ev.causal, 'spectral': [],
           **{b: ({m: [] for m in SE_METHODS} if compute_se else {}) for b in SE_BLOCKS},
           **{b: ({m: [] for m in C_METHODS} if c_sens else {}) for b in C_BLOCKS}}

    for v in scen['values']:
        t0 = time.time()
        if scen.get('recalibrate'):
            calibrate(_point_params(scen, v, np.random.default_rng(0)))
        labels, probs, raw = [], {d: [] for d in det.names}, {d: [] for d in det.names}
        nm_att, nm_clean = {e: [] for e in ESTIMATORS}, {e: [] for e in ESTIMATORS}
        se_acc = {b: {m: [] for m in SE_METHODS} for b in SE_BLOCKS}
        se_acc.update({b: {m: [] for m in C_METHODS} for b in C_BLOCKS})
        net_ids = []

        for _ in tqdm(range(n_setups), desc=f"{name} s{seed} {scen['sweep']}={v}", leave=False):
            pp = _point_params(scen, v, rng)
            net = random_network(sys_cfg, rng, N, pp['pilot_ratio'])
            adv = generate_adversaries(net, pp['A'], pp['p_a'], side, asd, rng,
                                       placement=pp['placement'], radius=pp['radius'], strategy=pp['strategy'],
                                       power_spread=pp['power_spread'], stealth_eps=pp['stealth_eps'], ue_power_mw=p,
                                       whiten_eps=pp['whiten_eps'])
            R_hat = estimated_statistics(net, pp['r_samples'], rng, adv if pp['r_contaminated'] else None, p)
            net_est = net if R_hat is None else replace(net, R=R_hat)
            obs = observe_pilots(net, p, pp['M'] or M, rng, adv, R_assumed=R_hat)
            obs_te = observe_pilots(net, p, m_test or pp['M'] or M, rng, adv, R_assumed=R_hat) if ev.causal else obs
            y = adv.labels(net.num_pilots)
            net_ids.append(np.full(net.num_pilots, len(net_ids)))
            sc = det.scores(obs.psi_emp, obs.psi_th)
            pr = det.probabilities(sc, pilot_groups(net))
            for d in det.names:
                probs[d].append(pr[d]); raw[d].append(sc[d])
            labels.append(y)

            attacked_ue = y[net.pilot_index] == 1
            est, tau_train, serving, pilots, obs_of, psi_used = {}, {}, {}, {}, {}, {}
            for e in LMMSE_ESTIMATORS:
                drive = pr.get('fused_flow', pr[driver]) if e == 'mp_fflow' else pr[driver]
                psi_used[e] = pilot_covariance(e, obs, drive, edge=det.lambda_alpha)
                est[e] = lmmse_estimate(net if e == 'oracle' else net_est, obs_te, psi_used[e], p)
                tau_train[e], serving[e], pilots[e], obs_of[e] = net.num_pilots, net.serving, net.pilot_index, obs_te
            est['gmm_cme'] = gmm_cme.estimate(net_est, obs_te, p) if gmm_cme is not None else est['agnostic']
            tau_train['gmm_cme'], serving['gmm_cme'] = net.num_pilots, net.serving
            pilots['gmm_cme'], obs_of['gmm_cme'] = net.pilot_index, obs_te
            for e, (det_name, persistent) in RETRANSMISSION.items():
                flagged = pr[det_name or driver] > 0.5
                if flagged.any():
                    net2, obs2 = retransmit_pilots(net, obs_te, p, rng, flagged, adv if persistent else None, R_hat)
                    est[e] = lmmse_estimate(net2 if R_hat is None else replace(net2, R=R_hat), obs2, obs2.psi_th, p)
                    tau_train[e], serving[e], pilots[e], obs_of[e] = 2 * net.num_pilots, net2.serving, net2.pilot_index, obs2
                else:
                    est[e], tau_train[e], serving[e] = est['agnostic'], net.num_pilots, net.serving
                    pilots[e], obs_of[e] = net.pilot_index, obs_te
            for e in ESTIMATORS:
                nm = nmse_per_ue(obs_te.H, est[e][0], serving[e], net.num_antennas)
                nm_att[e].append(nm[attacked_ue]); nm_clean[e].append(nm[~attacked_ue])

            if compute_se:
                tau_c, tau_p = sys_cfg.coherence_block, net.num_pilots
                p_dl = sys_cfg.dl_power_per_ap_mw * net.num_aps / net.num_ues
                att_mean = lambda v: v[attacked_ue].mean() if attacked_ue.any() else np.nan

                def push(m, ul, dl, eve, sec, eve_a=None, sec_a=None):
                    vals = [('se_all', ul.mean()), ('se_attacked', att_mean(ul)), ('dl_se_all', dl.mean()),
                            ('dl_se_attacked', att_mean(dl)), ('dl_eve_rate', att_mean(eve)),
                            ('dl_secrecy_attacked', att_mean(sec))]
                    if eve_a is not None:
                        vals += [('dl_eve_rate_alleve', att_mean(eve_a)), ('dl_secrecy_attacked_alleve', att_mean(sec_a)),
                                 ('dl_secrecy_all_alleve', sec_a.mean())]
                    else:
                        vals += [('dl_eve_rate_alleve', att_mean(eve)), ('dl_secrecy_attacked_alleve', att_mean(sec)),
                                 ('dl_secrecy_all_alleve', sec.mean())]
                    for b, val in vals:
                        se_acc[b][m].append(val)
                for m in SE_METHODS[:-1]:
                    ul = uplink_se_mmse(est[m][0], obs_of[m].H, serving[m], est[m][1], tau_c, tau_train[m], p)
                    dl, eve, sec, eve_a, sec_a = downlink_secrecy(est[m][0], obs_of[m].H, serving[m], est[m][1], tau_c,
                                                                  tau_train[m], p, p_dl, obs_of[m].H_adv, adv.power,
                                                                  pilots[m], return_all=True)
                    push(m, ul, dl, eve, sec, eve_a, sec_a)
                if c_sens:
                    for m in C_METHODS:
                        C_true = true_error_covariance(net, psi_used[m], obs.psi_true, p)
                        for tag, C in (('ctrue', C_true), ('c0', np.zeros_like(C_true))):
                            ul = uplink_se_mmse(est[m][0], obs_te.H, net.serving, C, tau_c, tau_p, p)
                            _, _, sec = downlink_secrecy(est[m][0], obs_te.H, net.serving, C, tau_c, tau_p, p, p_dl,
                                                         obs_te.H_adv, adv.power, net.pilot_index)
                            se_acc[f'se_all_{tag}'][m].append(ul.mean())
                            se_acc[f'dl_secrecy_attacked_{tag}'][m].append(att_mean(sec))
                obs0 = observe_pilots(net, p, m_test or pp['M'] or M, rng, R_assumed=R_hat)
                H0, C0 = lmmse_estimate(net_est, obs0, obs0.psi_th, p)
                ul = uplink_se_mmse(H0, obs0.H, net.serving, C0, tau_c, tau_p, p)
                dl, eve, sec = downlink_secrecy(H0, obs0.H, net.serving, C0, tau_c, tau_p, p, p_dl)
                push('no_attack', ul, dl, eve, sec)

        labels = np.concatenate(labels)
        res['values'].append(v)
        for d in det.names:
            res['detection'][d].append(detection_metrics(labels, np.concatenate(probs[d]), ev.target_fpr))
        for e in ESTIMATORS:
            res['nmse_attacked_db'][e].append(float(10 * np.log10(np.nanmean(np.concatenate(nm_att[e])))))
            res['nmse_clean_db'][e].append(float(10 * np.log10(np.nanmean(np.concatenate(nm_clean[e])))))
        res['spectral'].append(dict(spectral))
        if compute_se:
            for b in SE_BLOCKS:
                for m in SE_METHODS:
                    res[b][m].append(float(np.nanmean(se_acc[b][m])))
            if c_sens:
                for b in C_BLOCKS:
                    for m in C_METHODS:
                        res[b][m].append(float(np.nanmean(se_acc[b][m])))
        save_seed_result(res, results_dir)
        if save_samples:
            np.savez_compressed(Path(results_dir) / name / f'samples_seed{seed}_{v}.npz', labels=labels,
                                net_id=np.concatenate(net_ids),
                                **{f'score_{d}': np.concatenate(raw[d]) for d in det.names},
                                **{f'prob_{d}': np.concatenate(probs[d]) for d in det.names},
                                **{f'nmse_att_{e}': np.concatenate(nm_att[e]) for e in ESTIMATORS})

        det_line = '  '.join(f"{d}:{res['detection'][d][-1]['auc']:.3f}" for d in det.names)
        est_line = '  '.join(f"{e}:{res['nmse_attacked_db'][e][-1]:.1f}" for e in ESTIMATORS)
        log(f"[{name} | seed {seed}] {scen['sweep']}={v} ({time.time() - t0:.0f}s)\n   AUC       {det_line}\n"
            f"   NMSE att  {est_line}" + ("\n   SE/UE     " + '  '.join(f"{m}:{res['se_all'][m][-1]:.2f}"
                                                                        for m in SE_METHODS) if compute_se else ''))
    return res
