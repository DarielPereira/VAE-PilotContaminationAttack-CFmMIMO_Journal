import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cfpca.config import checkpoint_name
from cfpca.pipeline import (generate_training_data, generate_whitened_data, generate_supervised_data, train_cvae,
                            train_whitened_models, train_density_models, train_supervised_dnn,
                            train_gmm_channel_estimator, train_eusipco)

CONFIGS = [(2, '3gpp'), (4, '3gpp')]


def main():
    ap = argparse.ArgumentParser(description='Generate the training data and train every model.')
    ap.add_argument('--quick', action='store_true', help='3 %% of the data and 2 epochs, written to *_quick/')
    ap.add_argument('--force', action='store_true', help='redo finished steps')
    ap.add_argument('--data-only', action='store_true', help='only generate the training datasets')
    args = ap.parse_args()

    suffix = '_quick' if args.quick else ''
    scale, epochs = (0.03, 2) if args.quick else (1.0, None)

    def step(title, target, fn, *a, **kw):
        if Path(target).exists() and not args.force:
            print(f'  [skip] {title}')
            return
        print(f'==== {title} ====', flush=True)
        t0 = time.time()
        fn(*a, **kw)
        print(f'  {(time.time() - t0) / 60:.1f} min', flush=True)

    for N, channel in CONFIGS:
        name = checkpoint_name(N, channel)
        data, ckpt = ROOT / f'data{suffix}' / name, ROOT / f'checkpoints{suffix}' / name
        ckpt.mkdir(parents=True, exist_ok=True)
        print(f'\n######## N = {N}, channel = {channel} ########')
        step('attack-free links', data / 'stage1_links.npz', generate_training_data, N, data, scale=scale,
             channel=channel)
        step('whitened covariances', data / 'stage1_whitened.npz', generate_whitened_data, N, data, scale=scale,
             channel=channel)
        step('supervised data [Choudhury]', data / 'stage3_supervised.npz', generate_supervised_data, N, data,
             scale=scale, channel=channel)
        if args.data_only:
            continue
        step('cVAE, flow and GMM on whitened covariances', ckpt / 'gmm_w.pkl', train_whitened_models, N, data, ckpt,
             epochs=epochs)
        step('cVAE on trace-normalized covariances', ckpt / 'cvae.pt', train_cvae, N, data, ckpt, epochs=epochs)
        step('flow and GMM on trace-normalized covariances', ckpt / 'gmm.pkl', train_density_models, N, data, ckpt,
             epochs=epochs)
        step('supervised DNN [Choudhury]', ckpt / 'dnn_choudhury.pt', train_supervised_dnn, N, data, ckpt,
             epochs=epochs)
        step('GMM channel estimator', ckpt / 'gmm_cme.pkl', train_gmm_channel_estimator, N, ckpt, scale=scale,
             channel=channel)
        step('EUSIPCO VAE', ckpt / 'eusipco_vae.pth', train_eusipco, N, ckpt, scale=scale,
             epochs=1 if args.quick else None, channel=channel)


if __name__ == '__main__':
    main()
