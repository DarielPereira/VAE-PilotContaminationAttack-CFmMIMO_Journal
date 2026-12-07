import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cfpca.config import EvalConfig, checkpoint_name

SCENARIOS = list(EvalConfig().scenarios)


def run_one(args):
    from cfpca.pipeline import run_scenario
    run_scenario(args.scenario, args.seeds[0], args.results, args.checkpoints, num_setups=args.setups,
                 save_samples=args.scenario == 'g_power_few', log=lambda m: print(m, flush=True))


def done(res_dir, scen, seed, n_points):
    f = res_dir / scen / f'seed{seed}.json'
    return f.exists() and len(json.load(open(f))['values']) == n_points


def main():
    ap = argparse.ArgumentParser(description='Monte Carlo evaluation of every scenario and seed.')
    ap.add_argument('--scenarios', nargs='+', default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--setups', type=int, default=None, help='networks per sweep point (default 100)')
    ap.add_argument('--checkpoints', default=str(ROOT / 'checkpoints'))
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--quick', action='store_true', help='10 networks per point, one seed, results_quick/')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--scenario', help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.scenario:
        return run_one(args)
    if args.quick:
        args.seeds, args.setups = args.seeds[:1], args.setups or 10
        args.results = str(ROOT / 'results_quick')
    res_dir, ckpt = Path(args.results), Path(args.checkpoints)
    log_dir = res_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    scen_cfg = EvalConfig().scenarios

    jobs = []
    for s in args.scenarios:
        c = scen_cfg[s]
        if not (ckpt / checkpoint_name(c.get('N', 2), c.get('channel', 'local')) / 'cvae_w.pt').exists():
            print(f'{s}: missing checkpoints in {ckpt}, skipped')
            continue
        jobs += [(s, k) for k in args.seeds if args.force or not done(res_dir, s, k, len(c['values']))]
    jobs.sort(key=lambda j: -scen_cfg[j[0]].get('N', 2) * (2 if scen_cfg[j[0]].get('se') else 1))
    print(f'{len(jobs)} jobs, {args.workers} workers, logs in {log_dir}')

    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

    def run(job):
        s, k = job
        cmd = [sys.executable, __file__, '--scenario', s, '--seeds', str(k), '--results', str(res_dir),
               '--checkpoints', str(ckpt)] + (['--setups', str(args.setups)] if args.setups else [])
        t0 = time.time()
        with open(log_dir / f'{s}_seed{k}.log', 'w') as fh:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
        return s, k, rc, time.time() - t0

    t_all = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
            s, k, rc, dt = f.result()
            print(f'[{i}/{len(jobs)}] {s} seed {k}: {"ok" if rc == 0 else "FAILED"} {dt / 60:.1f} min', flush=True)

    from cfpca.results import aggregate
    for s in args.scenarios:
        if (res_dir / s).exists():
            aggregate(res_dir / s)
    print(f'Done in {(time.time() - t_all) / 60:.1f} min. Summaries in {res_dir}/<scenario>/summary.json')


if __name__ == '__main__':
    main()
