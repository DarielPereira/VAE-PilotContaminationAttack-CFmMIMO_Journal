# Unsupervised Detection and Mitigation of Low-Power Multi-Adversary Pilot Attacks in Cell-Free Massive MIMO

Code, trained models and results of the paper

D. Pérez-Adán, D. Pereira-Ruisánchez, Ó. Fresnedo, O. A. Dobre, and L. Castedo, "Unsupervised Detection and
Mitigation of Low-Power Multi-Adversary Pilot Attacks in Cell-Free Massive MIMO," submitted to *IEEE Transactions
on Signal and Information Processing over Networks*.

## Installation

```
git clone https://github.com/DarielPereira/VAE-PilotContaminationAttack-CFmMIMO_Journal.git
cd VAE-PilotContaminationAttack-CFmMIMO_Journal
pip install -r requirements.txt
```

## Usage

| Step | Command | Output |
|---|---|---|
| Training data and models | `python train.py` | `data/`, `checkpoints/` |
| Training data only | `python train.py --data-only` | `data/` |
| Monte Carlo simulations | `python simulate.py` | `results/<scenario>/` |
| Figures | `python make_figures.py` | `figures/*.pdf` |
| Tables | `python make_tables.py` | `figures/tables.txt` |
| Run times (Section V) | `python timing.py` | `figures/timing.json` |

The trained models are in `checkpoints/` and the simulation results of the paper are in `results/`, so
`make_figures.py` and `make_tables.py` run directly after cloning. Finished steps and simulations are skipped,
use `--force` to recompute them.

`--quick` runs a reduced version of `train.py` or `simulate.py` in a few minutes and writes to `*_quick/`
folders. A single scenario and seed can be simulated with, e.g.,
`python simulate.py --scenarios g_power --seeds 1`. Scenario parameters are in `cfpca/config.py`.

## Structure

```
cfpca/
  network.py        deployment, channels (local scattering and 3GPP UMi), pilot assignment, AP clusters
  adversary.py      multi-adversary pilot attacks
  pilot_signals.py  received pilots and covariances
  features.py       covariance features and whitening
  models/           cVAE, flow, GMM, supervised DNN, GMM channel estimator, VAE-KL baseline
  detection.py      detectors, calibration and fusion
  estimation.py     Marchenko-Pastur-gated LMMSE estimator and baselines
  metrics.py        detection metrics, uplink and downlink secrecy spectral efficiency
  pipeline/         training and evaluation of one scenario
  paper_figures.py  figures of the paper
```

## License

MIT


## Citation

If you use this code, please cite the paper above. The reference will be updated upon publication.
