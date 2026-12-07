import argparse
import json
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cfpca.config import SystemConfig, checkpoint_name
from cfpca.estimation import lmmse_estimate, mp_correction
from cfpca.features import covariance_features, whitened_features
from cfpca.models import ConditionalFlow, ConditionalVAE
from cfpca.network import random_network
from cfpca.pilot_signals import observe_pilots


def main():
    ap = argparse.ArgumentParser(description='Run time per AP and pilot on a single CPU thread.')
    ap.add_argument('--checkpoints', default=str(ROOT / 'checkpoints'))
    ap.add_argument('--N', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--out', default=str(ROOT / 'figures' / 'timing.json'))
    args = ap.parse_args()
    torch.set_num_threads(1)

    d = Path(args.checkpoints) / checkpoint_name(args.N, '3gpp')
    wvae, cvae = ConditionalVAE.load(d / 'cvae_w.pt', 'cpu'), ConditionalVAE.load(d / 'cvae.pt', 'cpu')
    flow = ConditionalFlow.load(d / 'flow.pt', 'cpu')
    sys_cfg = replace(SystemConfig(), channel='3gpp', num_aps=(64,), num_ues=(30, 30))
    rng = np.random.default_rng(0)
    net = random_network(sys_cfg, rng, args.N)
    obs = observe_pilots(net, sys_cfg.ue_power_mw, sys_cfg.num_observations, rng)
    L, T = net.num_aps, net.num_pilots
    links = L * T

    def timed(fn, per=links):
        fn()
        t0 = time.perf_counter()
        for _ in range(args.repeats):
            fn()
        return (time.perf_counter() - t0) / args.repeats / per * 1e6

    @torch.no_grad()
    def wbranch():
        f, c, _ = whitened_features(obs.psi_emp, obs.psi_th)
        wvae.link_statistics(torch.as_tensor(f.reshape(links, -1)), torch.as_tensor(c.reshape(links, 1)))

    @torch.no_grad()
    def nbranch():
        f, c = covariance_features(obs.psi_emp)
        cvae.link_statistics(torch.as_tensor(f.reshape(links, -1)), torch.as_tensor(c.reshape(links, 1)))

    def nflow():
        f, c = covariance_features(obs.psi_emp)
        flow.anomaly(f.reshape(links, -1), c.reshape(links, 1), 'cpu')

    def sample_cov():
        np.einsum('lnmt,lqmt->nqlt', obs.y, obs.y.conj()) / (obs.num_obs * T)

    ref = np.sort(rng.random(5000))

    def fusion():
        s = np.sort(rng.random((T, L)), axis=1)[:, -3:].mean(1)
        np.searchsorted(ref, s)

    p_att = rng.random(T)
    res = {'N': args.N, 'L': L, 'tau_p': T, 'M': obs.num_obs,
           'sample_covariance_us': timed(sample_cov),
           'whitened_branch_us': timed(wbranch),
           'statistics_free_cvae_us': timed(nbranch),
           'statistics_free_flow_us': timed(nflow),
           'covariance_correction_us': timed(lambda: mp_correction(obs.psi_th, obs.psi_emp, p_att, obs.num_obs)),
           'mmse_estimation_us': timed(lambda: lmmse_estimate(net, obs, obs.psi_th, sys_cfg.ue_power_mw)),
           'cpu_fusion_us_per_pilot': timed(fusion, T),
           'cpu': platform.processor(), 'python': platform.python_version(), 'torch': torch.__version__,
           'numpy': np.__version__}
    for k, v in res.items():
        print(f'{k:28s} {v:.2f}' if isinstance(v, float) else f'{k:28s} {v}')
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
