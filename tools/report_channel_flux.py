"""Compare four completed Bandaru startup runs without integrating the flow.

At fixed wall forcing and pressure drop compare Q=0.3 and 0.5 at two matched
space/time resolutions. Inspect centerline magnetic-field depletion, acceleration
and refinement differences through t=60.1. This finite window cannot establish a
steady branch or locate a bifurcation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import matplotlib
matplotlib.use('Agg')
from matplotlib import colors, font_manager, pyplot as plt
import numpy as np
from numpy.typing import NDArray

from postprocess.plotting import latex_binary, latex_style, usetex_available
from run_support.records import load_record, run_identity, write_json
from run_support.source import PROJECT, digest, provenance, source_fingerprint

Array = NDArray[np.float64]
Row = dict[str, Any]
Q_VALUES = (.3, .5)
SCENES = (0., 3., 15.5, 60.1)
ENERGY, VELOCITY = 'core_magnetic_energy', 'centerline_velocity'
DIVERGENCE = ('divergence_inf', 'magnetic_divergence_inf')
INK, PALETTE = '#173650', ('#006e87', '#b14812')
DPI = 180


@dataclass(frozen=True)
class Run:
    name: str
    config: Row
    source: str
    time: Array
    history: dict[str, Array]
    x: Array
    z: Array
    speed: Array
    potential: Array
    summary: Row


def _require(ok: bool | np.bool_, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _matches(a: Array, b: Array) -> bool:
    return a.shape == b.shape and bool(np.allclose(a, b, atol=1.e-11, rtol=1.e-10))


def _read(path: Path) -> Run:
    cfg, info = load_record(path, require_complete=True)
    source = info['source']
    _require(info['run_id'] == path.name and info['representation'] == 'channel-fl-flux-v1'
             and info['identity'] == run_identity(cfg, source)
             and source_fingerprint(source['source_files']) == source['code_sha256'],
             f'Unexpected channel record {path}')
    _require(cfg['phase'] == 'production' and cfg['scheme'] == 'sdirk3' and cfg['T'] == SCENES[-1]
             and cfg['Q'] in Q_VALUES and cfg['initial'] == 'rest plus analytic harmonic background'
             and cfg['kappa'] == cfg['beta'] == cfg['drive'] == cfg['wall_amplitude'] == 1.
             and cfg['epsilon'] == .005 and cfg['output_shape'] == [257, 129],
             f'Expected the Bandaru production setup in {path}')
    k, n, steps, dt = (cfg[key] for key in ('kmax', 'n', 'steps', 'dt'))
    _require(0 < k < 128 and n >= 2 and steps > 0 and dt > 0, 'Invalid discretization')
    with h5py.File(path/'results.h5', 'r') as data:
        _require(data.attrs['status'] == 'complete' and data.attrs['layout'] == 'time,x,z'
                 and data.attrs['scheme'] == cfg['scheme']
                 and data.attrs['periodic_x_endpoint'] == 'duplicated', f'Invalid layout in {path}')

        def read(key: str, shape: tuple[int, ...]) -> Array:
            dataset = data[key]
            _require(dataset.shape == shape and dataset.dtype.kind == 'f', f'Invalid {path}/{key}')
            a: Array = dataset[:]
            _require(bool(np.isfinite(a).all()), f'Nonfinite {path}/{key}')
            return a

        x, z = read('grid/x', (257,)), read('grid/z', (129,))
        _require(_matches(x, np.linspace(0., 2*np.pi, 257))
                 and _matches(z, -np.cos(np.linspace(0., np.pi, 129))), 'Unexpected sampling grid')
        time = read('times', (steps+1,))
        frames = read('snapshots/time', (len(cfg['snapshot_times']),))
        nodes = np.rint(frames/dt).astype(int)
        _require(_matches(time, dt*np.arange(steps+1)) and _matches(frames, np.array(cfg['snapshot_times']))
                 and nodes[0] == 0 and nodes[-1] == steps and np.all(np.diff(nodes) > 0)
                 and _matches(frames, time[nodes]), f'Invalid time grid in {path}')
        select = [cfg['snapshot_times'].index(t) for t in SCENES]
        history = {key: read('diagnostics/'+key, time.shape)
                   for key in (VELOCITY, ENERGY, 'mean_flow_rate', 'core_normal_rms', *DIVERGENCE)}
        checks = {key: float(abs(read('stages/'+key, (steps, 4))).max())
                  for key in ('residual', 'divergence_inf', 'continuity_residual')}
        size = 2*(2*k+1)*n
        q = read('snapshots/coefficients', (len(frames), size))
        _require(not np.any(q[0]) and np.array_equal(q[-1], read('final/coefficients', (size,))),
                 'Inconsistent initial or final coefficients')
        u, w, bx, bz, a = (read('snapshots/'+key, (len(frames), len(x), len(z)))
                           for key in ('u', 'w', 'bx', 'bz', 'a'))
        # The repeated x endpoint has zero quadrature weight. The grid resolves
        # the square of every retained Fourier mode when 2*kmax < 256.
        mid = len(z)//2
        field2 = bx[:, :-1, mid]**2+bz[:, :-1, mid]**2
        _require(_matches(field2.mean(axis=1), history[ENERGY][nodes])
                 and _matches(u[:, :-1, mid].mean(axis=1), history[VELOCITY][nodes])
                 and np.all(history[ENERGY] >= 0), 'Centerline data disagree with the saved fields')
        _require(np.allclose(a[0], np.sin(x[:, None])*np.cosh(z)/np.cosh(1.), atol=1e-11, rtol=0.)
                 and np.allclose(bz[:, :, [0, -1]], np.cos(x[:, None]), atol=1e-10, rtol=0.)
                 and np.allclose(a[:, :, [0, -1]], np.sin(x[:, None]), atol=1e-10, rtol=0.)
                 and np.max(np.hypot(u[:, :, [0, -1]], w[:, :, [0, -1]])) < 1.e-10,
                 'Initial field or wall conditions do not match the Bandaru problem')

    summary = dict(run_id=path.name, config=cfg, identity=info['identity'],
                   manifest_sha256=digest(path/'manifest.json'), results_sha256=info['results_sha256'],
                   final={key: float(row[-1]) for key, row in history.items()},
                   energy_ratio=float(history[ENERGY][-1]/history[ENERGY][0]),
                   max_divergence={key: float(abs(history[key]).max()) for key in DIVERGENCE},
                   max_stage=checks, snapshot_times=frames.tolist())
    return Run(path.name, cfg, source['code_sha256'], time, history, x, z,
               np.hypot(u[select], w[select]), a[select], summary)


def _pairs(cases: list[Run]) -> list[tuple[Run, Run]]:
    _require(len({c.source for c in cases}) == 1, 'Require the same numerical source')
    pairs = []
    for q in Q_VALUES:
        group = sorted((c for c in cases if c.config['Q'] == q), key=lambda c: c.config['kmax'])
        _require(len(group) == 2, f'Expected coarse and fine records at Q={q}')
        coarse, fine = group
        a, b = coarse.config, fine.config
        _require(a['kmax'] < b['kmax'] and a['n'] < b['n'] and a['dt'] >= b['dt'],
                 f'Invalid refinement at Q={q}')
        pairs.append((coarse, fine))
    for low, high in zip(*pairs, strict=True):
        _require(dict(low.config, Q=high.config['Q']) == high.config, 'Unmatched configurations across Q')
    return pairs


def _differences(coarse: Run, fine: Run) -> dict[str, Array]:
    indices = np.rint(coarse.time/fine.config['dt']).astype(int)
    _require(_matches(coarse.time, fine.time[indices]), 'Time grids are not nested')
    return {name: abs(coarse.history[name]-fine.history[name][indices]) for name in (ENERGY, VELOCITY)}


def _history(pairs: list[tuple[Run, Run]], target: Path, backend: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.5), sharex=True,
                             gridspec_kw={'height_ratios': [2., 1.]})
    try:
        fig.subplots_adjust(left=.085, right=.974, top=.83, bottom=.157, wspace=.21, hspace=.29)
        fig.text(.085, .935, 'Magnetic flux expulsion in a periodic channel', color=INK, fontsize=17)
        fig.text(.974, .935, r'$\epsilon=0.005\qquad \beta=\kappa=1$', ha='right', fontsize=12)
        for (coarse, fine), color in zip(pairs, PALETTE, strict=True):
            difference = _differences(coarse, fine)
            for i, name in enumerate((ENERGY, VELOCITY)):
                ax = axes[0, i]
                label = rf"$Q={fine.config['Q']:g}$"
                ax.plot(fine.time, fine.history[name], color=color, label=label+', fine', lw=1.5)
                ax.plot(coarse.time, coarse.history[name], color=color, linestyle='none', marker='o',
                        ms=4.2, markevery=max(1, len(coarse.time)//32), markerfacecolor='white',
                        label=label+', coarse')
                axes[1, i].plot(coarse.time, difference[name], color=color, lw=1.2)
        if all(np.min(c.history[ENERGY]) > 0 for p in pairs for c in p):
            axes[0, 0].set_yscale('log')
        axes[0, 0].set_title(r'Centerline magnetic energy $\langle B_x^2+B_z^2\rangle_x$', loc='left')
        axes[0, 1].set_title(r'Centerline velocity $\langle u\rangle_x$', loc='left')
        for ax in axes[1]:
            ax.set_title('Absolute difference at common times', loc='left', fontsize=11)
            ax.set_xlabel('Time $t$')
            ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2))
        for ax in axes.flat:
            ax.set_xlim(0., SCENES[-1])
            ax.grid(color='#d9e1e7', linewidth=.6)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False,
                   loc='lower center', bbox_to_anchor=(.5, .017), fontsize=11)
        fig.savefig(target, dpi=DPI, backend=backend)
    finally:
        plt.close(fig)


def _fields(fine: list[Run], target: Path, backend: str) -> None:
    fig, axes = plt.subplots(len(SCENES), 2, figsize=(12., 9.15), sharex=True, sharey=True)
    try:
        fig.subplots_adjust(left=.095, right=.977, top=.881, bottom=.151, wspace=.065, hspace=.085)
        fig.text(.095, .95, 'Magnetic field lines and flow speed', color=INK, fontsize=17)
        cfg = fine[0].config
        fig.text(.977, .95, rf"$K={cfg['kmax']},\quad N_z={cfg['n']},\quad \Delta t={cfg['dt']:g}$",
                 ha='right', fontsize=12)
        peak = max(float(c.speed.max()) for c in fine)
        norm = colors.AsinhNorm(linear_width=1., vmin=0., vmax=peak)
        cmap = colors.LinearSegmentedColormap.from_list('speed', ['#fcfcf5', '#bde5ed', '#60b9c5', '#2a929e'])
        levels = np.linspace(-.95, .95, 20)
        for i, t in enumerate(SCENES):
            for j, case in enumerate(fine):
                ax = axes[i, j]
                mesh = ax.pcolormesh(case.x, case.z, case.speed[i].T, cmap=cmap, norm=norm,
                                     shading='nearest', rasterized=True)
                ax.contour(case.x, case.z, case.potential[i].T, levels=levels, colors='#122336',
                           linewidths=.63, linestyles='solid')
                ax.set(xlim=(0., 2*np.pi), ylim=(-1., 1.), yticks=[-1., 0., 1.], aspect='equal')
                ax.set_xticks([0., np.pi/2, np.pi, 1.5*np.pi, 2*np.pi],
                              ['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
                ax.tick_params(length=2.5)
                if i == 0:
                    ax.set_title(rf"$Q={case.config['Q']:g}$", pad=6)
                if i == len(SCENES)-1:
                    ax.set_xlabel('$x$', labelpad=1)
                if j == 0:
                    pos = ax.get_position()
                    fig.text(.055, (pos.y0+pos.y1)/2, rf'$t={t:g}$', va='center', ha='right', fontsize=12)
                    ax.set_ylabel('$z$', rotation=0, labelpad=6)
        cax = fig.add_axes((.295, .057, .43, .013))
        ticks = [v for v in (0, .5, 1, 2, 5, 10, 20, 40, 80) if v <= peak]
        bar = fig.colorbar(mesh, cax=cax, orientation='horizontal', ticks=ticks, format='%g')
        bar.ax.tick_params(length=2.5)
        fig.text(.277, .059, r'$|\mathbf{u}|$', ha='right', fontsize=12)
        fig.text(.743, .059, 'Inverse hyperbolic sine scale', fontsize=9)
        fig.savefig(target, dpi=DPI, backend=backend)
    finally:
        plt.close(fig)


def _summary(pairs: list[tuple[Run, Run]], differences: list[Row]) -> str:
    low, high = [b.summary for _, b in pairs]
    lines = [
        '# 通道磁通排斥与中心线流速', '',
        r'从静止流体与解析调和磁场启动，流向周期为 $2\pi$，两壁 $B_z=\cos x$，'
        r'无滑移，单位压降驱动。固定 $\epsilon=0.005$、$\beta=\kappa=1$，采用普通 SDIRK3。'
        r'与 [Bandaru 等人的算例](https://arxiv.org/abs/1505.02313) 对照两种 $Q$ 下的启动过程。',
        '', r'中心线取 $z=0$。记 $U_c=\langle u\rangle_x$，'
        r'$E_c=\langle B_x^2+B_z^2\rangle_x$，角括号为单周期平均。'
        r'这里的 $E_c$ 沿用算例的中心线指标，未乘 $1/2$ 或能量权重。', '',
        f"细解到 $t={SCENES[-1]:g}$ 时，$Q=0.3$ 和 $Q=0.5$ 的中心线磁场平方均值分别保留"
        f"初值的 {low['energy_ratio']:.2%} 和 {high['energy_ratio']:.2%}，"
        f"中心线平均流速分别为 {low['final'][VELOCITY]:.5f} 和 {high['final'][VELOCITY]:.5f}。"
        '这组有限时间启动轨迹不能单独确定稳态、临界点或双稳区间。', '',
        '| 运行 ID | $Q$ | $K$ | $N_z$ | 步长 | 终点 $U_c$ | 终点 $E_c$ | 最大速度散度 | 最大磁场散度 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for pair in pairs:
        for case in pair:
            c = case.config
            end, div = case.summary['final'], case.summary['max_divergence']
            lines.append(f"| {case.name} | {c['Q']} | {c['kmax']} | {c['n']} | {c['dt']} | "
                         f"{end[VELOCITY]:.8f} | {end[ENERGY]:.9f} | {div[DIVERGENCE[0]]:.3e} | "
                         f"{div[DIVERGENCE[1]]:.3e} |")
    lines += ['', '## 时空联合加密', '',
              r'只在相同物理时刻对齐两档记录，不插值。$K$ 为最高 Fourier 波数的整数索引，'
              r'$N_z$ 为每个模态的壁向自由度数。表内为两档离散结果的绝对差，不能分离时间和空间误差。', '',
              '| $Q$ | 共同节点数 | 最大流速差 | 终点流速差 | 最大磁场平方均值差 | 终点磁场平方均值差 |',
              '|---|---:|---:|---:|---:|---:|']
    for row in differences:
        u, b = row[VELOCITY], row[ENERGY]
        lines.append(f"| {row['Q']} | {row['nodes']} | {u['max']:.3e} | {u['end']:.3e} | "
                     f"{b['max']:.3e} | {b['end']:.3e} |")
    lines += ['', '![中心线诊断与联合加密差异](history.png)', '',
              '## 磁力线与速度模', '',
              r'两列均为细解。各图采用同一组总磁势 $a$ 等值线，相邻等值线的磁势差为 0.1。'
              '底色表示总速度模，所有帧共用反双曲正弦色标以保留低速区细节。', '',
              '![磁力线与速度模](fields.png)', '', '[运行来源与逐项指标](analysis.json)', '']
    return '\n'.join(lines)


def _path(root: Path, name: str) -> Path:
    path = root/name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or path.resolve() != path:
        raise ValueError(f'Invalid record ID {name}')
    return path


def report(run_ids: list[str], report_id: str, *, root: Path = PROJECT) -> Path:
    """Verify explicit input runs and atomically publish a separate report."""
    target = _path(root/'reports/fourier_legendre', report_id)
    if target.exists():
        raise FileExistsError(target)
    _require(len(run_ids) == len(set(run_ids)) == 4, 'Supply four distinct run IDs')
    cases = [_read(_path(root/'runs/fourier_legendre/flux-v1', name)) for name in run_ids]
    pairs = _pairs(cases)
    differences = []
    for a, b in pairs:
        row: Row = dict(Q=a.config['Q'], nodes=len(a.time), coarse=a.name, fine=b.name)
        for key, diff in _differences(a, b).items():
            row[key] = dict(max=float(diff.max()), end=float(diff[-1]), peak_time=float(a.time[diff.argmax()]))
        differences.append(row)
    font = 'Times New Roman'
    use_xe = (usetex_available() and latex_binary('xelatex') and latex_binary('pdftocairo')
              and font in font_manager.get_font_names())
    backend = 'pgf' if use_xe else 'agg'
    style = {'font.serif': [font, 'Times', 'DejaVu Serif'], 'font.size': 11,
             'axes.edgecolor': INK, 'axes.linewidth': .65, 'axes.titlesize': 13,
             'pgf.texsystem': 'xelatex', 'pgf.rcfonts': False,
             'pgf.preamble': r'\usepackage{amsmath}\usepackage{fontspec}\setmainfont{Times New Roman}'}
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)/'report'
        out.mkdir()
        with latex_style(style):
            _history(pairs, out/'history.png', backend)
            _fields([b for _, b in pairs], out/'fields.png', backend)
        (out/'summary.md').write_text(_summary(pairs, differences))
        analysis = dict(report_id=report_id, representation='channel-fl-flux-v1', backend=backend,
                        source=provenance(task_paths=('postprocess/plotting.py', 'tools/report_channel_flux.py')),
                        compute_sha256=cases[0].source, inputs=[c.summary for c in cases],
                        scenes=SCENES, differences=differences,
                        files={p.name: digest(p) for p in sorted(out.iterdir())})
        write_json(out/'analysis.json', analysis)
        out.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs=4, required=True)
    parser.add_argument('--report-id', required=True)
    args = parser.parse_args()
    print(report(args.runs, args.report_id))


if __name__ == '__main__':
    main()
