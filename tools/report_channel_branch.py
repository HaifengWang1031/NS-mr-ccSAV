"""Read two completed Bandaru sweeps. Verify every window before plotting.

Hold physics, discretization and drift controls fixed. At shared Q compare
last-window means. Hollow markers indicate unresolved finite-window values.
No integration, interpolation between Q samples or steady-state inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from postprocess.plotting import latex_binary, latex_style, usetex_available
from run_support.source import digest, provenance, source_fingerprint

Row = dict[str, Any]
Array = NDArray[np.float64]
OBSERVABLES = ['centerline_velocity', 'core_magnetic_energy']
FLOORS = [1., .01]
ROOT = Path('runs/fourier_legendre/branch-v1')


def _path(root: Path, name: str) -> Path:
    path = root/name
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or path.resolve() != Path.cwd()/path:
        raise ValueError(f'Invalid branch path {path}')
    return path


def _manifest(folder: Path, direction: int) -> Row:
    path = folder/'manifest.json'
    if path.is_symlink():
        raise ValueError(f'Expected a regular manifest in {folder}')
    info = json.loads(path.read_text())
    if (info.get('format') != 'fl-branch-v1' or info['id'] != folder.name
            or info['status'] != 'complete' or info['scheme'] != 'sdirk3'
            or info['observables'] != OBSERVABLES or info['floors'] != FLOORS
            or len(set(info['keys'])) != len(info['keys'])
            or not set(OBSERVABLES).issubset(info['keys'])):
        raise ValueError(f'Expected a completed branch in {folder}')
    source = info['source']
    if (source['source_schema'] != 2 or 'tools/channel_branch.py' not in source['source_files']
            or source_fingerprint(source['source_files']) != source['code_sha256']):
        raise ValueError(f'Invalid source identity in {folder}')
    cfg = info['config']
    q = cfg['points']
    params = [*q, cfg['dt'], cfg['window'], cfg['tolerance']]
    if (info['physics'] != dict(epsilon=.005, beta=1., wall_amplitude=1., drive=1.)
            or info['kappa'] != 1. or cfg['phase'] not in ('screen', 'production')
            or not all(type(cfg[key]) is int for key in ('kmax', 'n', 'min_windows', 'max_windows'))
            or cfg['kmax'] < 1 or cfg['n'] < 2 or not 2 <= cfg['min_windows'] <= cfg['max_windows']
            or not np.isfinite(params).all() or min(params) <= 0
            or len(q) < 2 or not (direction*np.diff(q) > 0).all()
            or q != [point['Q'] for point in info['points']]):
        raise ValueError(f'Incorrect controls or sweep direction in {folder}')
    return info


def _window(path: Path, entry: Row, keys: list[str], time: Array,
            initial: Array, window: float) -> tuple[Array, Array]:
    if (entry['status'] != 'complete' or entry['steps'] != len(time)-1
            or entry['file'] != path.name or path.is_symlink() or digest(path) != entry['sha256']):
        raise ValueError(f'Incomplete window or checksum mismatch at {path}')
    with np.load(path, allow_pickle=False) as archive:
        t, h, residual, z, final = (archive[k] for k in ('time', 'history', 'residual', 'initial', 'final'))
    if (any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all() for a in (t, h, residual, z, final))
            or t.shape != time.shape or h.shape != (len(keys), len(t))
            or residual.shape != (len(t)-1,) or (residual < 0).any()
            or z.shape != initial.shape or final.shape != z.shape
            or not np.allclose(z, initial, rtol=1.e-13, atol=0.)
            or t[-1] != entry['time'] or not (np.diff(t) > 0).all()
            or not np.allclose(t, time, rtol=1.e-10, atol=1.e-12)):
        raise ValueError(f'Invalid window layout, times or continuation at {path}')
    means = np.array([np.trapezoid(h[keys.index(key)], x=t)/window for key in OBSERVABLES])
    if np.shape(entry['means']) != (2,) or not np.allclose(means, entry['means'], rtol=1.e-12, atol=1.e-14):
        raise ValueError(f'Inconsistent window means at {path}')
    return means, final


def _branch(folder: Path, info: Row) -> list[Row]:
    cfg = info['config']
    limit, minimum = cfg['max_windows'], cfg['min_windows']
    count = round(cfg['window']/cfg['dt'])
    if count < 1 or not np.isclose(count*cfg['dt'], cfg['window'], rtol=1.e-12, atol=0.):
        raise ValueError('Window must span an integral number of time steps')
    grid = cfg['dt']*np.arange(count+1)
    size = 2*(2*cfg['kmax']+1)*cfg['n']
    state = np.zeros(size)
    rows: list[Row] = []
    for i, point in enumerate(info['points']):
        q, windows = point['Q'], point['windows']
        if i:
            # Transfer at fixed physical B. The magnetic energy weight varies as 1/Q.
            state[size//2:] *= np.sqrt(rows[-1]['Q']/q)
        if not minimum <= len(windows) <= limit:
            raise ValueError(f'Invalid number of windows at Q={q}')
        old = None
        qualified = False
        for j, entry in enumerate(windows):
            path = folder/f'point-{i:02d}-window-{j:02d}.npz'
            time = grid+j*cfg['window']
            means, state = _window(path, entry, info['keys'], time, state, cfg['window'])
            if old is not None:
                drift = abs(means-old)/np.maximum(np.maximum(abs(means), abs(old)), FLOORS)
                if (np.shape(entry['drift']) != (2,)
                        or not np.allclose(drift, entry['drift'], rtol=1.e-12, atol=1.e-14)):
                    raise ValueError(f'Inconsistent drift at {path}')
                qualified = j+1 >= minimum and bool((drift <= cfg['tolerance']).all())
                if qualified and j+1 != len(windows):
                    raise ValueError(f'Unexpected continuation after qualification at {path}')
            old = means
        if point['qualified'] is not qualified or (not qualified and len(windows) < limit):
            raise ValueError(f'Incorrect stopping decision at Q={q}')
        rows.append(dict(Q=q, time=entry['time'], windows=len(windows), steps=count*len(windows),
                         means=means.tolist(), drift=drift.tolist(), qualified=qualified))
    return rows


def _figure(path: Path, data: Row) -> None:
    from matplotlib import font_manager, pyplot as plt
    from matplotlib.lines import Line2D

    font = 'Times New Roman'
    xe = (usetex_available() and latex_binary('xelatex') and latex_binary('pdftocairo')
          and font in font_manager.get_font_names())
    style = {'font.serif': [font, 'Times', 'DejaVu Serif'], 'font.size': 11,
             'axes.edgecolor': '#334658', 'axes.linewidth': .65, 'axes.titlesize': 13,
             'pgf.texsystem': 'xelatex', 'pgf.rcfonts': False,
             'pgf.preamble': r'\usepackage{amsmath}\usepackage{fontspec}\setmainfont{Times New Roman}'}
    cfg = data['controls']
    with latex_style(style):
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.65))
        try:
            fig.subplots_adjust(left=.078, right=.975, bottom=.235, top=.764, wspace=.285)
            fig.text(.078, .9, 'Pressure-driven MHD channel', color='#143552', fontsize=17)
            fig.text(.975, .9, rf"$K={cfg['kmax']}\qquad n={cfg['n']}\qquad \Delta t={cfg['dt']:g}$",
                     ha='right', fontsize=12)
            for i, ax in enumerate(axes):
                ax.set_title(('Centerline velocity', 'Core magnetic energy')[i], loc='left', color='#143552')
                ax.set(xlabel='$Q$', ylabel=(r'$U_c$', r'$\langle B_x^2+B_z^2\rangle_c$')[i])
                ax.grid(color='#dce5ed', lw=.6)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
                for key, color, marker, line, size in (('up', '#006962', 'o', '-', 7.),
                                                       ('down', '#c34914', 'D', '--', 4.3)):
                    rows = data[key]
                    x = [r['Q'] for r in rows]
                    y = [r['means'][i] for r in rows]
                    ax.plot(x, y, ls=line, lw=1.4, color=color, marker=marker, ms=size,
                            mfc='white', mew=1.3, label='Increasing $Q$' if key == 'up' else 'Decreasing $Q$')
                    ax.plot([r['Q'] for r in rows if r['qualified']],
                            [r['means'][i] for r in rows if r['qualified']],
                            ls='none', marker=marker, color=color, ms=size)
            handles = list(axes[0].get_lines()[::2])
            for fill, label in (('#374754', 'Drift check passed'), ('white', 'Window limit reached')):
                handles.append(Line2D([], [], ls='none', marker='o', color='#374754', mfc=fill, label=label))
            fig.legend(handles=handles, ncol=4, loc='lower center', frameon=False,
                       fontsize=10, bbox_to_anchor=(.5, .02))
            fig.savefig(path, dpi=180, backend='pgf' if xe else 'agg')
        finally:
            plt.close(fig)


def _summary(data: Row) -> str:
    cfg = data['controls']
    lines = ['# 双强无散通道 MHD 的正反向扫描', '',
             rf"固定 $\epsilon=0.005$、$\beta=\kappa=1$、单位压降驱动和单位壁磁场幅值。"
             rf"普通 SDIRK3，$K={cfg['kmax']}$，$n={cfg['n']}$，$\Delta t={cfg['dt']:g}$。"
             f"阶段为 `{cfg['phase']}`。正扫 `{data['ids']['up']}`，反扫 `{data['ids']['down']}`。",
             '', '两条分支各自从静止流体和给定背景磁场启动。每次改变 $Q$ 时继承上一个点的物理场，'
             '重新计时。曲线和表格采用最后一个窗口的梯形积分均值。', '',
             '![中心线速度和磁能随 Q 变化](hysteresis.png)', '',
             r'$U_c$ 为中心线流向速度的流向均值，$E_c$ 为中心线 $B_x^2+B_z^2$ 的流向均值。'
             f"每窗长 {cfg['window']:g}，最少 {cfg['min_windows']} 窗，最多 {cfg['max_windows']} 窗。"
             '相邻窗口均值的绝对差除以两均值的绝对值和下限三者中的最大值，'
             f"速度与磁能下限分别为 1 和 0.01。两项漂移均不超过 {cfg['tolerance']:.3g} 时通过。"
             '空心点达到窗口上限仍未通过。有限时间窗口的差异不能证明双稳态。', '',
             '| 方向 | $Q$ | 窗数 | 末时刻 | $U_c$ | $E_c$ | 速度漂移 | 磁能漂移 | 判定 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for key, name in (('up', '递增'), ('down', '递减')):
        for row in data[key]:
            values = ' | '.join(f'{v:.8g}' for v in row['means']+row['drift'])
            verdict = '通过' if row['qualified'] else '未通过'
            lines.append(f"| {name} | {row['Q']:g} | {row['windows']} | {row['time']:g} | {values} | {verdict} |")
    lines += ['', '## 共同采样点', '', '差值取递减分支减去递增分支，仅比较实测的同一 $Q$。', '',
              '| $Q$ | 速度差 | 磁能差 | 两方向均通过 |', '|---|---:|---:|---|']
    for r in data['common']:
        lines.append(f"| {r['Q']:g} | {r['delta_u']:.8g} | {r['delta_b']:.8g} | "
                     f"{'是' if r['qualified'] else '否'} |")
    return '\n'.join([*lines, '', '[校验信息和数据](analysis.json)', ''])


def report(up: str, down: str, report_id: str) -> Path:
    """Validate both ordered histories, then publish an independent read-only comparison."""
    target = _path(Path('reports/fourier_legendre'), report_id)
    if target.exists():
        raise FileExistsError(target)
    a, b = _path(ROOT, up), _path(ROOT, down)
    first, second = _manifest(a, 1), _manifest(b, -1)
    controls = {k: v for k, v in first['config'].items() if k != 'points'}
    if (first['source']['code_sha256'] != second['source']['code_sha256']
            or first['keys'] != second['keys']
            or controls != {k: v for k, v in second['config'].items() if k != 'points'}):
        raise ValueError('Expected common branch controls, layout and computation source')
    ascending = _branch(a, first)
    descending = _branch(b, second)
    reverse = {row['Q']: row for row in descending}
    common = []
    for row in ascending:
        if row['Q'] in reverse:
            other = reverse[row['Q']]
            du, db = np.subtract(other['means'], row['means'])
            common.append(dict(Q=row['Q'], delta_u=float(du), delta_b=float(db),
                               qualified=row['qualified'] and other['qualified']))
    if not common:
        raise ValueError('Expected a shared Q value')
    data = dict(ids=dict(up=up, down=down), controls=controls, kappa=first['kappa'],
                physics=first['physics'], scheme=first['scheme'], observables=OBSERVABLES,
                floors=FLOORS, up=ascending, down=descending, common=common,
                manifests={p.name: digest(p/'manifest.json') for p in (a, b)},
                compute_sha256=first['source']['code_sha256'],
                source=provenance(task_paths=('postprocess/plotting.py', 'tools/report_channel_branch.py')))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)/'report'
        out.mkdir()
        _figure(out/'hysteresis.png', data)
        (out/'summary.md').write_text(_summary(data))
        data['files'] = {p.name: digest(p) for p in out.iterdir()}
        (out/'analysis.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        out.rename(target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--up', required=True)
    parser.add_argument('--down', required=True)
    parser.add_argument('--report-id', required=True)
    args = parser.parse_args()
    print(report(args.up, args.down, args.report_id))
