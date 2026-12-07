import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

DET_KEYS = ['auc', 'tpr_at_fpr', 'bce', 'fpr_at_0.5', 'tpr_at_0.5']
BLOCKS = ('nmse_attacked_db', 'nmse_clean_db', 'se_all', 'se_attacked', 'dl_se_all', 'dl_se_attacked',
          'dl_eve_rate', 'dl_secrecy_attacked', 'dl_eve_rate_alleve', 'dl_secrecy_attacked_alleve',
          'dl_secrecy_all_alleve', 'se_all_ctrue', 'se_all_c0', 'dl_secrecy_attacked_ctrue', 'dl_secrecy_attacked_c0')


def save_seed_result(res, results_dir):
    out = Path(results_dir) / res['scenario']; out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{res['seed']}.json", 'w') as fh:
        json.dump(res, fh, indent=1)


def _mean_ci(stack):
    a = np.asarray(stack, dtype=float)
    n = a.shape[0]
    mean = np.nanmean(a, axis=0)
    if n < 2:
        return mean.tolist(), np.zeros_like(mean).tolist()
    half = student_t.ppf(0.975, n - 1) * np.nanstd(a, axis=0, ddof=1) / np.sqrt(n)
    return mean.tolist(), half.tolist()


def aggregate(scenario_dir):
    d = Path(scenario_dir)
    runs = [json.load(open(f)) for f in sorted(d.glob('seed*.json'))]
    if not runs:
        return None
    n_pts = max(len(r['values']) for r in runs)
    runs = [r for r in runs if len(r['values']) == n_pts]
    ref = runs[0]
    summ = {k: ref[k] for k in ('scenario', 'N', 'sweep', 'values', 'num_setups', 'estimator_driver')}
    summ['channel'] = ref.get('channel', 'local')
    summ['seeds'] = [r['seed'] for r in runs]
    summ['detection'] = {}
    for det in ref['detection']:
        summ['detection'][det] = {}
        for k in DET_KEYS:
            m, h = _mean_ci([[pt[k] for pt in r['detection'][det]] for r in runs])
            summ['detection'][det][k] = {'mean': m, 'ci': h}
    for block in BLOCKS:
        summ[block] = {}
        for key in ref.get(block, {}):
            m, h = _mean_ci([r[block][key] for r in runs])
            summ[block][key] = {'mean': m, 'ci': h}
    with open(d / 'summary.json', 'w') as fh:
        json.dump(summ, fh, indent=1)

    return summ


def load_summary(scenario_dir):
    f = Path(scenario_dir) / 'summary.json'
    return json.load(open(f)) if f.exists() else None
