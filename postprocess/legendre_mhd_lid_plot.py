"""Render a completed lid run on a wall-clustered grid, without time interpolation."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use('Agg')
from matplotlib import colors, font_manager, pyplot as plt, ticker
import numpy as np
from numpy.polynomial.legendre import legint, legvander

from postprocess.legendre_mhd_lid import Array, LidRun, Row, same_time, total_fields
from postprocess.plotting import latex_binary, latex_style, usetex_available


class _Frame(NamedTuple):
    time: float
    panels: tuple[Array, ...]
    lines: tuple[Array, Array]


def _indices(times: Array) -> list[int]:
    """Prefer the four study times. Short runs use up to four saved frames."""
    selected = [i for i, t in enumerate(times) if any(same_time(t, v) for v in (1., 10., 50., 100.))]
    if len(selected) >= 3:
        return selected
    return [int(i) for i in np.linspace(0, len(times)-1, min(4, len(times))).round()]


def _sample(time: float, coefficients: Array, basis: Array) -> _Frame:
    """Evaluate [x,y] coefficients and integrate both line potentials spectrally."""
    values = basis[:, :-1]
    u, v, bx, by, omega, current = values @ coefficients @ values.T
    # psi(x,0)=0 and A(0,y)=0 since u.n=0 at the bottom and B.n=0 at the left.
    # Integrate total fields, including the lid lift and A_background = -b*x.
    psi = values @ legint(coefficients[0], axis=1, lbnd=-1., scl=.5) @ basis.T
    flux = basis @ legint(-coefficients[3], axis=0, lbnd=-1., scl=.5) @ values.T
    return _Frame(time, (np.hypot(u, v), np.hypot(bx, by), omega, current), (psi, flux))


def _scale(peak: float, signed: bool) -> tuple[colors.Normalize, Array]:
    """Share the entire sampled range. Signed fields resolve weak interior signals."""
    peak = peak if peak > 0 else 1.
    locator = ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
    ticks = np.asarray(locator.tick_values(0., peak*(1-1.e-12)), dtype=np.float64)
    limit = max(peak, float(ticks[-1]))
    if signed:
        norm = colors.AsinhNorm(linear_width=limit/100, vmin=-limit, vmax=limit)
        return norm, limit*np.array([-1., -.1, -.01, 0., .01, .1, 1.])
    return colors.Normalize(0., limit), ticks


def _figure_style() -> tuple[Row, str]:
    font = 'Times New Roman'
    use_xe = (usetex_available() and latex_binary('xelatex') and latex_binary('pdftocairo')
              and font in font_manager.get_font_names())
    style = {'font.serif': [font, 'Times', 'DejaVu Serif'], 'font.size': 11,
             'axes.edgecolor': '#334658', 'axes.linewidth': .65, 'axes.titlesize': 13,
             'pgf.texsystem': 'xelatex', 'pgf.rcfonts': False,
             'pgf.preamble': r'\usepackage{amsmath}\usepackage{fontspec}\setmainfont{Times New Roman}'}
    return style, 'pgf' if use_xe else 'agg'


def render_fields(case: LidRun, target: Path, *, dpi: int = 180) -> None:
    """Render total fields from a verified run, using common color scales across time."""
    if dpi <= 0:
        raise ValueError('Expected a positive rendering resolution')
    xi = -np.cos(np.linspace(0., np.pi, max(513, 4*case.n+1)))
    x = .5*(1+xi)
    basis = np.asarray(legvander(xi, case.n+2), dtype=np.float64)
    frames = [_sample(float(case.time[i]), total_fields(case.z[i], case.n, case.b), basis)
              for i in _indices(case.time)]
    scales = [_scale(max(float(np.max(np.abs(f.panels[j]))) for f in frames), j >= 2) for j in range(4)]
    titles = (r'Flow speed $|\mathbf{u}|$', r'Magnetic field $|\mathbf{B}|$',
              r'Vorticity $\omega$', r'Current density $j$')
    cmaps = ('YlGnBu', 'YlOrBr', 'RdBu_r', 'RdBu_r')
    style, backend = _figure_style()
    with latex_style(style):
        rows = len(frames)
        height = 3.01*rows+2.32
        fig, axes = plt.subplots(rows, 4, figsize=(13., height), squeeze=False)
        fig.subplots_adjust(left=.105, right=.987, top=1-.94/height, bottom=1.48/height,
                            wspace=.085, hspace=.085)
        fig.text(.105, 1-.36/height, 'Lid-driven MHD cavity', fontsize=17, color='#15334c')
        fig.text(.987, 1-.36/height,
                 rf'$\mathrm{{Re}}={case.re:g}\qquad \mathrm{{Rm}}={case.rm:g}'
                 rf'\qquad b={case.b:g}\qquad n={case.n}\qquad \Delta t={case.dt:g}$',
                 fontsize=12, ha='right')
        try:
            for i, frame in enumerate(frames):
                for j, panel in enumerate(frame.panels):
                    ax = axes[i, j]
                    norm, ticks = scales[j]
                    # Matplotlib expects [y,x]. The nonuniform samples include all walls.
                    mesh = ax.pcolormesh(x, x, panel.T, shading='nearest', norm=norm,
                                         cmap=cmaps[j], rasterized=True)
                    if j < 2:
                        potential = frame.lines[j]
                        lo, hi = float(np.min(potential)), float(np.max(potential))
                        if hi > lo:
                            levels = np.linspace(lo, hi, 18)[1:-1]
                            if j == 0:
                                # Include weak secondary eddies near the walls.
                                small = (hi-lo)*np.array([-.01, -.001, .001, .01])
                                levels = np.unique(np.r_[levels, small[(small > lo) & (small < hi)]])
                            ax.contour(x, x, potential.T, levels=levels, linewidths=.48,
                                       colors='#142935', linestyles='solid')
                    ax.set(xlim=(0., 1.), ylim=(0., 1.), aspect='equal')
                    ax.set_xticks([0., .5, 1.], ['0', '0.5', '1'])
                    ax.set_yticks([0., .5, 1.], ['0', '0.5', '1'])
                    ax.tick_params(length=2.6, pad=3, labelleft=(j == 0), labelbottom=(i == rows-1))
                    if i == 0:
                        ax.set_title(titles[j], pad=9)
                    if j == 0:
                        ax.set_ylabel('$y$', rotation=0, labelpad=6, fontsize=11)
                        fig.text(.056, ax.get_position().y0+ax.get_position().height/2,
                                 rf'$t={frame.time:g}$', ha='right', va='center', fontsize=13)
                    if i == rows-1:
                        ax.set_xlabel('$x$', labelpad=1, fontsize=11)
                        pos = ax.get_position()
                        cax = fig.add_axes((pos.x0+.008, .64/height, pos.width-.016, .095/height))
                        bar = fig.colorbar(mesh, cax=cax, orientation='horizontal', ticks=ticks,
                                           format=ticker.FormatStrFormatter('%.3g'))
                        bar.ax.tick_params(length=2.4, pad=3)
            fig.text(.105, .11/height, 'Contours show instantaneous streamlines and magnetic field lines.'
                     '  Vorticity and current density use symmetric inverse hyperbolic sine scales.',
                     fontsize=10, color='#34495e')
            fig.savefig(target, dpi=dpi, backend=backend)
        finally:
            plt.close(fig)


def render_history(case: LidRun, metrics: Row, target: Path, *, dpi: int = 160) -> None:
    """Plot physical energy, lid work and matched refinements at saved times."""
    style, backend = _figure_style()
    ink = '#143552'
    colorset = ('#007771', '#cb521c', '#5462ae', '#954277', '#785621')
    info = {c['id']: c for c in metrics['cases']}
    frames = info[case.id]['snapshots']
    time = [s['time'] for s in frames]
    with latex_style(style):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
        fig.subplots_adjust(left=.081, right=.976, top=.844, bottom=.135, wspace=.20, hspace=.32)
        fig.text(.081, .94, 'Lid-driven MHD cavity', fontsize=18, color=ink)
        fig.text(.976, .94, rf'$\mathrm{{Re}}={case.re:g}\qquad \mathrm{{Rm}}={case.rm:g}'
                 rf'\qquad b={case.b:g}$', fontsize=13, ha='right', color=ink)
        try:
            energy, work, velocity, curl = axes.flat
            for ax in axes.flat:
                ax.set_xlim(0, case.T)
                ax.grid(True, color='#dde4eb', lw=.6)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
            energy.set_title(rf'Physical energy, $n={case.n}$', loc='left', color=ink)
            h = case.history
            for key, label, color in (('total', 'Total', ink), ('kinetic', 'Kinetic', colorset[0]),
                                      ('magnetic', 'Magnetic', colorset[1])):
                energy.plot(h['time'], h[key+'_energy'], lw=1.5, label=label, color=color)
            energy.legend(frameon=False, loc='best')
            work.set_title(rf'Power at saved times, $n={case.n}$', loc='left', color=ink)
            for key, color, label in (('lid_power', colorset[0], 'Lid input'),
                                      ('dissipation', colorset[1], 'Dissipation')):
                work.plot(time, [s[key] for s in frames], '.-', color=color, lw=1.2, label=label)
            work.legend(frameon=False, loc='best')
            for ax, name in ((velocity, 'Velocity'), (curl, 'Vorticity')):
                ax.set_title(name+r', relative $L^2$ difference', loc='left', color=ink)
                ax.set_xlabel(r'Time $t$')
            pairs = [p for p in metrics['pairs'] if p['fine'] == case.id or p['kind'] == 'time']
            for i, p in enumerate(pairs):
                a, b = info[p['coarse']], info[p['fine']]
                temporal = p['kind'] == 'time'
                label = (rf"$n={a['n']}$, $\Delta t={a['dt']:g},{b['dt']:g}$" if temporal else
                         rf"$n={a['n']},{b['n']}$")
                for ax, key in ((velocity, 'u_rel'), (curl, 'omega_rel')):
                    positive = [s for s in p['snapshots'] if s['time'] > 0 and s[key] and s[key] > 0]
                    if positive:
                        ax.semilogy([s['time'] for s in positive], [s[key] for s in positive],
                                    's--' if temporal else 'o-', color=colorset[i % len(colorset)],
                                    ms=3.3, lw=1.25, label=label)
            handles, labels = velocity.get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False,
                           fontsize=10, bbox_to_anchor=(.5, .012))
            fig.savefig(target, dpi=dpi, backend=backend)
        finally:
            plt.close(fig)
