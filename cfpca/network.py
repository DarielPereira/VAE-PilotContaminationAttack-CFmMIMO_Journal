from dataclasses import dataclass

import numpy as np
from scipy.linalg import toeplitz

BANDWIDTH_HZ = 20e6
NOISE_FIGURE_DB = 7.0
NOISE_POWER_DBM = -174 + 10 * np.log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB
PATHLOSS_EXPONENT_TERM = 36.7
PATHLOSS_CONSTANT_DB = -30.5
HEIGHT_DIFFERENCE_M = 10.0
ANTENNA_SPACING = 0.5


def db2pow(x_db):
    return 10 ** (np.asarray(x_db) / 10)


def channel_gain_db(distance_m):
    return PATHLOSS_CONSTANT_DB - PATHLOSS_EXPONENT_TERM * np.log10(distance_m) - NOISE_POWER_DBM


def local_scattering_correlation(num_antennas, nominal_angle, asd, spacing=ANTENNA_SPACING):
    d = np.arange(num_antennas)
    first_col = np.exp(1j * 2 * np.pi * spacing * np.sin(nominal_angle) * d) * \
        np.exp(-(asd ** 2) / 2 * (2 * np.pi * spacing * np.cos(nominal_angle) * d) ** 2)
    return toeplitz(first_col).T


CARRIER_GHZ = 3.5
AP_HEIGHT_M, UE_HEIGHT_M = 10.0, 1.5
SHADOW_STD_DB = {'los': 4.0, 'nlos': 7.82}
SHADOW_DECORR_M = 13.0
RICIAN_K_DB = (9.0, 5.0)
SHADOW_GRID_M = 10.0


def los_probability_umi(d2d):
    d = np.maximum(d2d, 1e-9)
    return np.where(d <= 18, 1.0, 18 / d + np.exp(-d / 36) * (1 - 18 / d))


def pathloss_umi_db(d2d, los, fc_ghz=CARRIER_GHZ, h_bs=AP_HEIGHT_M, h_ut=UE_HEIGHT_M):
    d3d = np.sqrt(d2d ** 2 + (h_bs - h_ut) ** 2)
    d_bp = 4 * (h_bs - 1) * (h_ut - 1) * fc_ghz * 1e9 / 3e8
    pl1 = 32.4 + 21 * np.log10(d3d) + 20 * np.log10(fc_ghz)
    pl2 = 32.4 + 40 * np.log10(d3d) + 20 * np.log10(fc_ghz) - 9.5 * np.log10(d_bp ** 2 + (h_bs - h_ut) ** 2)
    pl_los = np.where(d2d <= d_bp, pl1, pl2)
    pl_nlos = np.maximum(pl_los, 22.4 + 35.3 * np.log10(d3d) + 21.3 * np.log10(fc_ghz) - 0.3 * (h_ut - 1.5))
    return np.where(los, pl_los, pl_nlos)


def ula_response(num_antennas, angle, spacing=ANTENNA_SPACING):
    return np.exp(1j * 2 * np.pi * spacing * np.sin(angle) * np.arange(num_antennas))


class ShadowingMaps:
    _factor = {}

    def __init__(self, num_aps, side, rng):
        n = int(np.ceil(side / SHADOW_GRID_M)) + 1
        key = (n, side)
        if key not in self._factor:
            g = np.linspace(0, side, n)
            X, Y = np.meshgrid(g, g, indexing='ij')
            P = (X + 1j * Y).ravel()
            C = np.exp(-np.abs(P[:, None] - P[None, :]) / SHADOW_DECORR_M)
            w, V = np.linalg.eigh(C)
            self._factor[key] = V * np.sqrt(np.clip(w, 0, None))
        self.n, self.side = n, side
        self.maps = (self._factor[key] @ rng.standard_normal((n * n, num_aps))).T.reshape(num_aps, n, n)

    def __call__(self, positions):
        u = np.clip(positions.real / self.side * (self.n - 1), 0, self.n - 1 - 1e-9)
        v = np.clip(positions.imag / self.side * (self.n - 1), 0, self.n - 1 - 1e-9)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        m = self.maps
        val = ((1 - a) * (1 - b) * m[:, i, j] + a * (1 - b) * m[:, i + 1, j]
               + (1 - a) * b * m[:, i, j + 1] + a * b * m[:, i + 1, j + 1])
        norm = np.sqrt((1 - a) ** 2 * (1 - b) ** 2 + a ** 2 * (1 - b) ** 2 + (1 - a) ** 2 * b ** 2 + a ** 2 * b ** 2)
        return val / norm


def link_statistics_3gpp(tx_positions, ap_positions, num_antennas, asd, rng, shadowing, los_enabled=True):
    diff = tx_positions[None, :] - ap_positions[:, None]
    d2d = np.maximum(np.abs(diff), 1.0)
    los = (rng.random(d2d.shape) < los_probability_umi(d2d)) & los_enabled
    sf = shadowing(tx_positions) * np.where(los, SHADOW_STD_DB['los'], SHADOW_STD_DB['nlos'])
    gain_db = -pathloss_umi_db(d2d, los) + sf - NOISE_POWER_DBM
    K = np.where(los, db2pow(RICIAN_K_DB[0] + RICIAN_K_DB[1] * rng.standard_normal(d2d.shape)), 0.0)
    beta, angle = db2pow(gain_db), np.angle(diff)
    L, I = d2d.shape
    R_nlos = np.zeros((num_antennas, num_antennas, L, I), dtype=complex)
    h_los = np.zeros((num_antennas, L, I), dtype=complex)
    for l in range(L):
        for i in range(I):
            R_nlos[:, :, l, i] = beta[l, i] / (1 + K[l, i]) * local_scattering_correlation(num_antennas, angle[l, i], asd)
            if K[l, i] > 0:
                h_los[:, l, i] = np.sqrt(beta[l, i] * K[l, i] / (1 + K[l, i])) * ula_response(num_antennas, angle[l, i])
    R = R_nlos + np.einsum('nli,mli->nmli', h_los, h_los.conj())
    return R, R_nlos, h_los, gain_db


def correlation_matrices(tx_positions, ap_positions, num_antennas, asd):
    dist = np.sqrt(HEIGHT_DIFFERENCE_M ** 2 + np.abs(ap_positions[:, None] - tx_positions[None, :]) ** 2)
    gain_db = channel_gain_db(dist)
    L, I = gain_db.shape
    R = np.zeros((num_antennas, num_antennas, L, I), dtype=complex)
    for l in range(L):
        for i in range(I):
            angle = np.angle(tx_positions[i] - ap_positions[l])
            R[:, :, l, i] = db2pow(gain_db[l, i]) * local_scattering_correlation(num_antennas, angle, asd)
    return R, gain_db


@dataclass
class Network:
    num_aps: int
    num_ues: int
    num_antennas: int
    num_pilots: int
    ap_positions: np.ndarray
    ue_positions: np.ndarray
    gain_db: np.ndarray
    R: np.ndarray
    pilot_index: np.ndarray
    serving: np.ndarray
    R_nlos: np.ndarray = None
    h_los: np.ndarray = None
    shadowing: object = None
    channel: str = 'local'
    los_enabled: bool = True


def deploy_aps(num_aps, cell_side, rng):
    n = int(round(num_aps ** 0.5))
    spacing = cell_side / n
    grid = np.linspace(spacing / 2, cell_side - spacing / 2, n)
    pos = np.array([complex(x, y) for x in grid for y in grid])
    return pos + (cell_side / 50) * (rng.standard_normal(num_aps) + 1j * rng.standard_normal(num_aps))


def assign_pilots_dcc(gain_db, num_pilots):
    K = gain_db.shape[1]
    pilot_index = -np.ones(K, dtype=int)
    for k in range(K):
        if k < num_pilots:
            pilot_index[k] = k
        else:
            master = np.argmax(gain_db[:, k])
            interference = [db2pow(gain_db[master, :k][pilot_index[:k] == t]).sum() for t in range(num_pilots)]
            pilot_index[k] = int(np.argmin(interference))
    return pilot_index


def cluster_aps_dcc(gain_db, pilot_index, num_pilots):
    L, K = gain_db.shape
    D = np.zeros((L, K))
    for l in range(L):
        for t in range(num_pilots):
            ues = np.where(pilot_index == t)[0]
            if len(ues):
                D[l, ues[np.argmax(gain_db[l, ues])]] = 1
    return D


def generate_network(num_aps, num_ues, num_antennas, cell_side, asd, rng, num_pilots=None, channel='local',
                     los_enabled=True):
    num_pilots = num_ues if num_pilots is None else num_pilots
    ap_pos = deploy_aps(num_aps, cell_side, rng)
    ue_pos = (rng.random(num_ues) + 1j * rng.random(num_ues)) * cell_side
    R_nlos = h_los = shadowing = None
    if channel == 'local':
        R, gain_db = correlation_matrices(ue_pos, ap_pos, num_antennas, asd)
    elif channel == '3gpp':
        shadowing = ShadowingMaps(num_aps, cell_side, rng)
        R, R_nlos, h_los, gain_db = link_statistics_3gpp(ue_pos, ap_pos, num_antennas, asd, rng, shadowing,
                                                         los_enabled)
    else:
        raise ValueError(f'unknown channel model {channel!r}')
    pilot_index = assign_pilots_dcc(gain_db, num_pilots)
    serving = cluster_aps_dcc(gain_db, pilot_index, num_pilots)
    return Network(num_aps, num_ues, num_antennas, num_pilots, ap_pos, ue_pos, gain_db, R, pilot_index, serving,
                   R_nlos, h_los, shadowing, channel, los_enabled)


def transmitter_statistics(net, positions, rng, asd=None):
    if asd is None:
        from .config import SystemConfig
        asd = SystemConfig().asd_for(net.channel)
    if net.channel == '3gpp':
        R, R_nlos, h_los, _ = link_statistics_3gpp(positions, net.ap_positions, net.num_antennas, asd, rng,
                                                   net.shadowing, net.los_enabled)
        return R, R_nlos, h_los
    R, _ = correlation_matrices(positions, net.ap_positions, net.num_antennas, asd)
    return R, None, None


def random_network(sys_cfg, rng, num_antennas=None, pilot_ratio=1.0, cell_side=None):
    L = int(rng.choice(sys_cfg.num_aps))
    K = int(rng.integers(sys_cfg.num_ues[0], sys_cfg.num_ues[1] + 1))
    N = num_antennas or sys_cfg.antennas_per_ap
    tau_p = max(1, int(np.ceil(pilot_ratio * K - 1e-9)))
    return generate_network(L, K, N, cell_side or sys_cfg.cell_side_m, sys_cfg.asd_for(sys_cfg.channel), rng,
                            num_pilots=tau_p, channel=sys_cfg.channel, los_enabled=sys_cfg.los)
