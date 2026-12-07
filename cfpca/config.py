import math
from dataclasses import dataclass, field


@dataclass
class SystemConfig:
    num_aps: tuple = (36, 49, 64)
    num_ues: tuple = (20, 30)
    antennas_per_ap: int = 2
    ue_power_mw: float = 100.0
    cell_side_m: float = 250.0
    asd_rad: float = math.radians(10)
    num_observations: int = 50
    coherence_block: int = 200
    dl_power_per_ap_mw: float = 200.0
    channel: str = 'local'
    los: bool = True
    asd_3gpp_rad: float = math.radians(15)

    def asd_for(self, channel):
        return self.asd_3gpp_rad if channel == '3gpp' else self.asd_rad


def checkpoint_name(num_antennas, channel='local'):
    return f'N{num_antennas}' + ('' if channel == 'local' else f'_{channel}')


@dataclass
class TrainingConfig:
    vae_setups: int = 1000
    vae_beta: float = 0.2
    vae_free_bits: float = 0.2
    vae_epochs: int = 50
    vae_batch: int = 1024
    vae_lr: float = 1e-3
    supervised_setups: int = 2000
    patience: int = 5
    eusipco_setups: int = 1000
    eusipco_cell_side_m: float = 400.0
    eusipco_epochs: int = 20
    eusipco_batch: int = 32
    eusipco_lr: float = 1e-4
    seed: int = 0

    @staticmethod
    def vae_hidden(num_antennas):
        return (16 * num_antennas, 8 * num_antennas)

    @staticmethod
    def eusipco_hidden(num_antennas):
        return (8 * num_antennas, 4 * num_antennas)


ADV = dict(channel='3gpp', strategy='sniff', power_spread=10)


@dataclass
class EvalConfig:
    num_setups: int = 100
    num_calibration_setups: int = 60
    target_fpr: float = 0.02
    estimator_driver: str = 'fused'
    causal: bool = True
    test_blocks: int = None
    spectral_alpha: float = 0.02
    seeds: tuple = (1, 2, 3)
    scenarios: dict = field(default_factory=lambda: {
        'g_power':         dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 60), se=True,
                                c_sensitivity=True, **ADV),
        'g_total_power':   dict(N=2, sweep='A', values=[1, 3, 10, 30, 60], p_total=150, se=True, **ADV),
        'g_power_few':     dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 3), se=True, **ADV),
        'g_A_sweep':       dict(N=2, sweep='A', values=[1, 2, 3, 5, 10, 20, 40, 60], p_a=25, **ADV),
        'g_hetero':        dict(N=2, sweep='power_spread', values=[1, 3, 10, 30], num_adversaries=(1, 3), p_a=25,
                                se=True, **{**ADV, 'power_spread': None}),
        'g_stealth':       dict(N=2, sweep='stealth_eps', values=[0.05, 0.1, 0.2, 0.5, 1.0], num_adversaries=(1, 3),
                                p_a=100, se=True, **ADV),
        'g_adaptive':      dict(N=2, sweep='whiten_eps', values=[0.05, 0.1, 0.2, 0.5, 1.0], num_adversaries=(1, 3),
                                p_a=100, se=True, **{**ADV, 'strategy': 'nearest'}),
        'g_colocated':     dict(N=2, sweep='radius', values=[2, 5, 10, 20, 50, 100], num_adversaries=(1, 3), p_a=25,
                                placement='colocated', channel='3gpp', power_spread=10),
        'g_pilot_reuse':   dict(N=2, sweep='pilot_ratio', values=[1.0, 0.75, 0.5, 0.33], num_adversaries=(1, 3),
                                p_a=25, recalibrate=True, **ADV),
        'g_power_Rest':    dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 60), se=True,
                                r_samples=100, **ADV),
        'g_power_Rcont':   dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 60), se=True,
                                r_samples=100, r_contaminated=True, **ADV),
        'g_nlos':          dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 60), se=True,
                                los=False, **ADV),
        'g_genie':         dict(N=2, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 3), se=True,
                                **{**ADV, 'strategy': 'nearest'}),
        'g_M_sweep':       dict(N=2, sweep='M', values=[10, 20, 50, 100, 200], num_adversaries=(1, 3), p_a=25,
                                recalibrate=True, se=True, **ADV),
        'g_topk':          dict(N=2, sweep='top_k', values=[1, 2, 3, 5, 10, 20, 64], num_adversaries=(1, 3), p_a=25,
                                recalibrate=True, **ADV),
        'g_R_mismatch':    dict(N=2, sweep='r_samples', values=[5, 10, 20, 50, 200, 1000], num_adversaries=(1, 3),
                                p_a=25, recalibrate=True, se=True, **ADV),
        'g_power_few_N4':  dict(N=4, sweep='p_a', values=[5, 25, 50, 100, 175], num_adversaries=(1, 3), se=True, **ADV),
        'g_R_few':         dict(N=2, sweep='r_samples', values=[1, 2, 3, 5, 10], num_adversaries=(1, 3), p_a=25,
                                recalibrate=True, **ADV),
        'g_R_few_N4':      dict(N=4, sweep='r_samples', values=[1, 2, 3, 5, 10], num_adversaries=(1, 3), p_a=25,
                                recalibrate=True, **ADV),
    })
