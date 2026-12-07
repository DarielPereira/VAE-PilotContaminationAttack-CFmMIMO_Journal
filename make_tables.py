import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

ROBUSTNESS = [('Base, 5 mW', 'g_power', 5), ('1 adversary', 'g_A_sweep', 1), ('60 adversaries', 'g_A_sweep', 60),
              ('All links NLoS, 5 mW', 'g_nlos', 5), ('N=4, 1-3 adv., 5 mW', 'g_power_few_N4', 5),
              ('Heterog. budgets, s=30', 'g_hetero', 30), ('Genie adversaries, 5 mW', 'g_genie', 5),
              ('Co-located, 2 m', 'g_colocated', 2), ('Pilot reuse, 0.33', 'g_pilot_reuse', 0.33),
              ('M = 10 samples', 'g_M_sweep', 10), ('R from 5 samples', 'g_R_mismatch', 5),
              ('R from 2 samples', 'g_R_few', 2), ('N=4, R from 3 samples', 'g_R_few_N4', 3),
              ('R contaminated, 5 mW', 'g_power_Rcont', 5), ('Stealthy, eps=0.2', 'g_stealth', 0.2),
              ('Top-J with J=1', 'g_topk', 1)]
BASELINES = [('VAE-KL', 'eusipco'), ('Tot. power', 'tp_hoang'), ('Pow. voting', 'vote_atiya'),
             ('Sup. DNN', 'dnn_choudhury'), ('RMT test', 'rmt_raw'), ('Proposed', 'fused')]
COMPONENTS = [('1-3 adv.', 'g_power_few', 5), ('Base', 'g_power', 5), ('R cont.', 'g_power_Rcont', 5),
              ('Stealth', 'g_stealth', 0.2), ('Reuse', 'g_pilot_reuse', 0.33), ('R from 2', 'g_R_few', 2)]
VARIANTS = [('cVAE-N', 'cvae_u'), ('GMM-N', 'gmm_topk'), ('Flow-N', 'flow_topk'), ('cVAE-W', 'wvae'),
            ('GMM-W', 'wgmm_topk'), ('Flow-W', 'wflow_topk'), ('lmax-W', 'rmt_lmax'), ('Proposed', 'fused'),
            ('Proposed, Stouffer', 'fused_stouffer'), ('cVAE-W + Flow-N', 'fused_flow')]
ESTIMATORS = [('MMSE', 'agnostic'), ('OAS', 'oas'), ('Proposed', 'mp'), ('Oracle', 'oracle')]
SE_COLUMNS = ['se_all', 'se_all_ctrue', 'se_all_c0', 'dl_secrecy_attacked', 'dl_secrecy_attacked_ctrue',
              'dl_secrecy_attacked_alleve']


def table(title, header, rows):
    w = max(len(r[0]) for r in rows + [header]) + 2
    lines = [title, ''.join(h.ljust(w) if i == 0 else h.rjust(12) for i, h in enumerate(header))]
    lines += [r[0].ljust(w) + ''.join(str(c).rjust(12) for c in r[1:]) for r in rows]
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description='Paper tables from the stored results.')
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--out', default=str(ROOT / 'figures' / 'tables.txt'))
    args = ap.parse_args()
    res = Path(args.results)
    summ = {}

    def get(s):
        if s not in summ:
            f = res / s / 'summary.json'
            summ[s] = json.load(open(f)) if f.exists() else None
        return summ[s]

    def idx(s, v):
        return [float(x) for x in get(s)['values']].index(float(v))

    def det(s, v, d, key='tpr_at_fpr', field='mean'):
        return get(s)['detection'][d][key][field][idx(s, v)]

    out = []
    rows = [[lab] + [f'{det(s, v, d):.2f}' for _, d in BASELINES] for lab, s, v in ROBUSTNESS if get(s)]
    out.append(table('Detection probability at 2 % false alarms', [''] + [b for b, _ in BASELINES], rows))

    cols = [c for c in COMPONENTS if get(c[1])]
    rows = [[lab] + [f'{det(s, v, d):.2f}' for _, s, v in cols] for lab, d in VARIANTS]
    out.append(table('P_D of detector variants at 2 % false alarms', [''] + [c[0] for c in cols], rows))

    if get('g_power') and get('g_power').get('se_all_ctrue'):
        g = get('g_power')
        rows = [[str(v), lab] + [f"{g[b][e]['mean'][idx('g_power', v)]:.2f}" for b in SE_COLUMNS]
                for v in (5, 175) for lab, e in ESTIMATORS]
        rows = [[f'{r[0]} {r[1]}'] + r[2:] for r in rows]
        out.append(table('Uplink SE (C, C_true, 0) and secrecy SE (C, C_true, all adv.) [bit/s/Hz]',
                         ['p_a, estimator', 'UL C', 'UL Ctrue', 'UL 0', 'Sec C', 'Sec Ctrue', 'Sec all'], rows))

    d = res / 'g_M_sweep'
    seeds = sorted(d.glob('seed*.json'))
    if seeds:
        runs = [json.load(open(f)) for f in seeds]
        rows = []
        for i, M in enumerate(runs[0]['values']):
            sp = [r['spectral'][i] for r in runs]
            rows.append([str(M), f"{sp[0]['lambda_plus']:.2f}", f"{np.mean([s['quantiles']['0.98'] for s in sp]):.2f}",
                         f"{np.mean([s['exceed_plus'] for s in sp]):.3f}"])
        out.append(table('Spectral thresholds and clean-pilot exceedance versus M',
                         ['M', 'lambda_+', 'lambda_0.98', 'P(lmax>l+)'], rows))

    rows = [[lab, f"{det(s, v, 'fused', 'fpr_at_0.5'):.3f}", f"{det(s, v, 'fused', 'tpr_at_0.5'):.3f}"]
            for lab, s, v in ROBUSTNESS if get(s)]
    out.append(table('Proposed detector at the calibrated threshold eta', ['Scenario', 'P_FA at eta', 'P_D at eta'], rows))

    text = '\n'.join(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
