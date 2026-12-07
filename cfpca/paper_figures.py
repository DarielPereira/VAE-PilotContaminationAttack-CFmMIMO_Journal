import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, ScalarFormatter, NullFormatter, FormatStrFormatter

from .plotting import NAME_MAP, STYLE, XLABEL, PAPER_STYLE, LOG_X
from .results import load_summary

DETECTORS = ['tp_hoang', 'eusipco', 'vote_atiya', 'dnn_choudhury', 'rmt_raw', 'fused']
SE_CURVES = ['no_attack', 'oracle', 'mp', 'oas', 'gmm_cme', 'agnostic', 'retx_atiya']
SE_YLABEL = {'se_all': 'Uplink SE [bit/s/Hz]', 'dl_secrecy_attacked': 'Secrecy SE [bit/s/Hz]'}
MISS_FLOOR = 1e-3


def _load(res_dir, name):
    d = os.path.join(res_dir, name)
    return load_summary(d) if os.path.isdir(d) else None


def _panel(w=3.85, h=1.75):
    plt.rcParams.update(PAPER_STYLE)
    fig, ax = plt.subplots(figsize=(w, h))
    return fig, ax


def _save(fig, path):
    fig.savefig(path + '.pdf')
    plt.close(fig)


def _legend(ax, ncol=None, loc='best', handlelength=1.6, **kw):
    h, l = ax.get_legend_handles_labels()
    if not h:
        return
    ncol = ncol or (1 if len(h) <= 4 else 2)
    kw.setdefault('framealpha', 1.0)
    fig = ax.figure
    while True:
        leg = ax.legend(loc=loc, ncol=ncol, edgecolor='0.6', fancybox=False, columnspacing=0.6,
                        handletextpad=0.3, handlelength=handlelength, borderpad=0.3, labelspacing=0.2, **kw)
        fig.canvas.draw()
        if ncol == 1 or leg.get_window_extent().width <= 0.98 * ax.get_window_extent().width:
            return leg
        ncol -= 1


def _axes(ax, sweep=None):
    ax.grid(True, which='major')
    if sweep in LOG_X:
        ax.set_xscale('log'); ax.set_xticks(LOG_X[sweep])
        ax.xaxis.set_major_formatter(ScalarFormatter()); ax.xaxis.set_minor_locator(NullLocator())
    if ax.get_yscale() == 'log':
        ax.grid(True, which='minor', alpha=0.2)


def _line(ax, x, y, key, label=None, **over):
    st = {**STYLE.get(key, {}), **over}
    ax.plot(x, y, label=label or NAME_MAP.get(key, key), **st)


def _miss(ax, summ, detectors=DETECTORS, legend=True, ncol=None, loc='best', ylim=None, band=0.0):
    for d in detectors:
        if d in summ['detection']:
            _line(ax, summ['values'], np.clip(1 - np.asarray(summ['detection'][d]['tpr_at_fpr']['mean']),
                                              MISS_FLOOR, 1), d)
    ax.set_yscale('log')
    lo, hi = ylim or (MISS_FLOOR * 0.7, 1.6)
    ax.set_ylim(lo, hi * 10 ** band)
    ax.set_yticks([t for t in (1e-3, 1e-2, 1e-1, 1.0) if lo <= t <= hi])
    ax.set_xlabel(XLABEL[summ['sweep']]); ax.set_ylabel('Miss probability')
    _axes(ax, summ['sweep'])
    if legend:
        _legend(ax, ncol, loc)


def _se(ax, summ, block, legend=True, ncol=3, loc='upper center', extra=None, band=True, ylim=None, anchor=None,
        alpha=1.0):
    for m in SE_CURVES:
        if m in summ.get(block, {}):
            _line(ax, summ['values'], summ[block][m]['mean'], m)
    if extra:
        extra(ax)
    ax.set_xlabel(XLABEL[summ['sweep']]); ax.set_ylabel(SE_YLABEL[block])
    _axes(ax, summ['sweep'])
    if ylim:
        ax.set_ylim(*ylim)
    lo, hi = ax.get_ylim()
    n_rows = int(np.ceil(len(ax.get_legend_handles_labels()[0]) / ncol))
    ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    if band:
        ax.set_ylim(lo, hi + (0.12 + 0.085 * n_rows) * (hi - lo) / 0.75)
    ax.set_yticks(ticks)
    if legend:
        kw = {} if anchor is None else dict(bbox_to_anchor=anchor, bbox_transform=ax.transData)
        _legend(ax, ncol, loc, framealpha=alpha, **kw)


def make_paper_figures(res_dir, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    f = lambda name: os.path.join(fig_dir, name)
    L = lambda name: _load(res_dir, name)
    made = []

    base, cont, few, st = L('g_power'), L('g_power_Rcont'), L('g_power_few'), L('g_stealth')
    if base is not None:
        fig, ax = _panel(h=1.95)
        _miss(ax, base, legend=False)
        _save(fig, f('fig05a_detection')); made.append('fig05a_detection')
        if cont is not None:
            fig, ax = _panel(h=1.95)
            _miss(ax, cont, ylim=(0.13, 1.1), ncol=3, loc='lower center')
            ax.set_yticks([0.2, 0.3, 0.5, 1.0]); ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            _save(fig, f('fig05b_detection')); made.append('fig05b_detection')
    if few is not None:
        npz = os.path.join(res_dir, 'g_power_few', f"samples_seed{few['seeds'][0]}_{few['values'][0]}.npz")
        if os.path.exists(npz):
            from sklearn.metrics import roc_curve
            z = np.load(npz); y = z['labels'] == 1
            fig, ax = _panel(w=3.8, h=1.95)
            grid = np.logspace(-3, 0, 60)
            for d in DETECTORS:
                if f'prob_{d}' in z:
                    fpr, tpr, _ = roc_curve(y, z[f'prob_{d}'])
                    _line(ax, grid, np.clip(1 - np.interp(grid, fpr, tpr), MISS_FLOOR, 1), d, markevery=8)
            ax.axvline(0.02, color='k', ls='--', lw=1.0, zorder=1)
            ax.annotate(r'$P_{\mathrm{FA}}=2\,\%$', xy=(0.02, 0.4), xytext=(0.04, 0.4), fontsize=6.8, ha='left',
                        va='center', zorder=5, bbox=dict(fc=(1, 1, 1, 0.65), ec='k', lw=1.0, ls='--', pad=1.5),
                        arrowprops=dict(arrowstyle='-|>', color='k', lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0))
            ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(1e-3, 1); ax.set_ylim(MISS_FLOOR * 0.7, 1.6)
            ax.set_xlabel('False-alarm probability'); ax.set_ylabel('Miss probability'); _axes(ax)
            _legend(ax, 2, 'lower left')
            _save(fig, f('fig06_roc')); made.append('fig06_roc')
    for res, name, ylim, yt, anchor in ((st, 'fig07', None, None, (0.24, 11.55)),
                                        (_load(res_dir, 'g_adaptive'), 'fig11', (0.08, 1.4), [0.1, 0.2, 0.5, 1.0], (0.24, 12.2))):
        if res is None:
            continue
        stem = 'stealth' if name == 'fig07' else 'adaptive'
        fig, ax = _panel(h=1.95)
        _miss(ax, res, ['vote_atiya', 'dnn_choudhury', 'rmt_raw', 'fused'], ncol=2, loc='lower left', ylim=ylim)
        if yt:
            ax.set_yticks(yt); ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(NullFormatter())
        _save(fig, f(f'{name}a_{stem}')); made.append(f'{name}a_{stem}')
        if res.get('dl_secrecy_attacked'):
            fig, ax = _panel()
            _se(ax, res, 'dl_secrecy_attacked', band=False, ylim=(7.4, 15.6), anchor=anchor, ncol=3)
            _save(fig, f(f'{name}b_{stem}')); made.append(f'{name}b_{stem}')
    if base is not None and base.get('se_all'):
        def r_variants(block):
            def add(ax):
                for name, lab, ls in (('g_power_Rest', r'Prop. (est. $\mathbf{R}$)', (0, (1, 1))),
                                      ('g_power_Rcont', r'Prop. (cont. $\mathbf{R}$)', (0, (5, 1, 1, 1)))):
                    s_ = L(name)
                    if s_ is not None and s_.get(block, {}).get('mp'):
                        _line(ax, s_['values'], s_[block]['mp']['mean'], 'mp', label=lab, ls=ls, marker='', color='#8b0000')
            return add
        fig, ax = _panel()
        _se(ax, base, 'se_all', extra=r_variants('se_all'), band=False, ylim=(1.0, 15.2), ncol=3,
            loc='upper right', anchor=(181, 13.75))
        _save(fig, f('fig08a_se')); made.append('fig08a_se')
        fig, ax = _panel()
        _se(ax, base, 'dl_secrecy_attacked', extra=r_variants('dl_secrecy_attacked'), band=False, ylim=(0.8, 15.8),
            ncol=3, loc='upper right', anchor=(181, 14.3))
        _save(fig, f('fig08b_se')); made.append('fig08b_se')
    tp = L('g_total_power')
    if tp is not None:
        fig, ax = _panel(h=1.6)
        _miss(ax, tp, legend=False)
        _legend(ax, 3, 'center', framealpha=0.6, bbox_to_anchor=(7.7, 0.16), bbox_transform=ax.transData)
        _save(fig, f('fig10a_total_power')); made.append('fig10a_total_power')
        if tp.get('dl_secrecy_attacked'):
            fig, ax = _panel()
            _se(ax, tp, 'dl_secrecy_attacked', band=False, ylim=(2.3, 15.5), anchor=(7.7, 14.35), ncol=3, alpha=0.6)
            ax.set_yticks([5, 10, 15])
            _save(fig, f('fig10b_total_power')); made.append('fig10b_total_power')
    rm, ms = L('g_R_mismatch'), L('g_M_sweep')
    for s_, tag in ((rm, 'a'), (ms, 'b')):
        if s_ is None or not s_.get('se_all'):
            continue
        fig, ax = _panel(h=1.6) if tag == 'a' else _panel()
        _se(ax, s_, 'se_all', legend=False, band=False)
        lo, hi = ax.get_ylim()
        ticks = [t for t in range(0, int(hi) + 1, 2) if t >= lo] if tag == 'a' else [t for t in ax.get_yticks() if lo <= t <= hi]
        lo = lo - 0.42 * (hi - lo) if tag == 'a' else lo
        ax.set_ylim(lo, hi + 0.16 * (hi - lo)); ax.set_yticks([t for t in ticks if t >= 0])
        h, l = ax.get_legend_handles_labels()
        top = [i for i, k in enumerate(l) if k in (NAME_MAP['no_attack'], NAME_MAP['oracle'])]
        rest = [i for i in range(len(l)) if i not in top]
        style = dict(edgecolor='0.6', fancybox=False, columnspacing=0.8, handletextpad=0.3, handlelength=2.2,
                     borderpad=0.3, labelspacing=0.2, framealpha=0.6)
        if tag == 'a':
            ax.add_artist(ax.legend([h[i] for i in rest], [l[i] for i in rest], loc='lower right', ncol=3, **style))
        ax.legend([h[i] for i in top], [l[i] for i in top], loc='upper center', ncol=2, **style)
        _save(fig, f(f'fig09{tag}_se_robustness')); made.append(f'fig09{tag}_se_robustness')
    return made
