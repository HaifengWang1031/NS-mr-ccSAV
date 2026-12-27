"""Compare completed smooth-lid Legendre MHD runs by explicit ID, without a solver."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from postprocess.legendre_mhd_lid import LidRun, Row, compare_cases, read_run
from run_support.source import digest, provenance

_FIELDS = ('u_rel', 'b_rel', 'induced_rel', 'omega_rel', 'j_rel')


def _path(root: str, name: str) -> Path:
    path = Path(root)/'legendre_mhd_lid'/name
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)
            or path.resolve() != Path.cwd()/path):
        raise ValueError(f'Invalid lid record path {path}')
    return path


def _fmt(value: float | None) -> str:
    return '—' if value is None else f'{value:.3e}'


def _comparison(pair: Row, by_id: dict[str, Row], maxima: bool) -> str:
    a, b = by_id[pair['coarse']], by_id[pair['fine']]
    if pair['kind'] == 'space':
        name = f"空间 {a['n']} → {b['n']}，步长 {a['dt']:g}"
    else:
        name = f"时间 {a['dt']:g} → {b['dt']:g}，{a['n']} 模态"
    common = pair['snapshots'][1:]
    entries = []
    for key in _FIELDS:
        valid = [s for s in common if s[key] is not None]
        if maxima and valid:
            sample = max(valid, key=lambda s: s[key])
            entries.append(f"{_fmt(sample[key])} ({sample['time']:g})")
        else:
            entries.append(_fmt(common[-1][key]))
    return f"| {name} | {common[-1]['time']:g} | "+' | '.join(entries)+' |'


def _summary(ref: LidRun, data: Row, figures: bool) -> str:
    cfg = ref.manifest['config']
    gpu = ref.manifest['source'].get('cuda')
    machine = f"{gpu['gpu']}，MPS {gpu['mps']}" if gpu else 'CPU'
    by_id = {c['id']: c for c in data['cases']}
    lines = [
        '# 光滑顶盖与竖直外场的双强无散 MHD', '',
        f"单位方腔，$Re={ref.re:g}$，$Rm={ref.rm:g}$，$B_0=(0,{ref.b:g})$。"
        r"顶盖 $g(x)=16x^2(1-x)^2$，以速度提升与均匀磁场启动。"
        r"四壁法向磁通固定，实验室系 $E_z=0$ 为自然条件。初始顶壁存在电场不相容层。",
        '', f"{machine}。{cfg['phase']} 阶段，SDIRK3-mr-ccSAV（`{cfg['scheme']}`），"
        rf"$\gamma={cfg['gamma']:g}$，$r_0={cfg['r0']:g}$，{cfg['linear_solver']}。"
        '计时累计各段积分，含诊断，未计初始化和分段存盘。计时只反映本次资源分配。',
        '', '## 全程记录', '',
        '| 运行 ID | n | 步长 | 终点 | 步数 | 秒 | 最大速度散度 | 最大磁场散度 | 最大阶段残差 | 最大标量模 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in by_id.values():
        m = c['maximum']
        lines.append(f"| {c['id']} | {c['n']} | {c['dt']:g} | {c['T']:g} | {c['step']} | "
                     f"{c['integration_seconds']:.2f} | {m['divergence_inf']:.3e} | "
                     f"{m['magnetic_divergence_inf']:.3e} | {m['stage_residual']:.3e} | {m['r']:.3e} |")
    lines += ['', '散度和标量检查每个接受节点。阶段残差覆盖各步各阶段。'
              '分段末的 Gauss 内点场模采样另存于指标文件。通过有限时段检查不构成稳定性证明。', '']
    if figures:
        lines += ['![能量和分辨率对照](stability.png)', '']
    lines += [r'## 加密差异', '',
              r'总场转到正交归一 Legendre 基，粗层高阶系数补零。按相同物理时刻计算 $L^2$ 差，'
              '除以较细一组的范数。只配对直接保存的时刻。细层也有离散误差。'
              '感应磁场 $B-B_0$ 与总磁场的绝对差一致，分母去掉了共同的均匀外场。', '']
    for maxima in (False, True):
        lines += ['各列在共同正时刻的最大相对差，括号内为出现时刻。' if maxima else '最后共同快照的相对差。',
                  '', r'| 加密 | 最后共同时间 | $U$ | $B$ | $B-B_0$ | $\omega$ | $j$ |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        lines += [_comparison(pair, by_id, maxima) for pair in data['pairs']]
        lines.append('')
    lines += ['## 终点的谱尾与能量收支', '',
              r'| 运行 ID | 动能 | 磁能 | 末段总能量范围 | 速度谱尾 | 磁场谱尾 | 壁面电场 | 顶盖功率 | 耗散 | 收支残差 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c in by_id.values():
        end, f = c['end'], c['snapshots'][-1]
        lines.append(f"| {c['id']} | {end['kinetic_energy']:.8f} | {end['magnetic_energy']:.8f} | "
                     f"{c['late_energy_min']:.9f} – {c['late_energy_max']:.9f} | "
                     f"{_fmt(f['u_tail'])} | {_fmt(f['b_tail'])} | {f['wall_electric_inf']:.3e} | "
                     f"{f['lid_power']:.6e} | {f['dissipation']:.6e} | {_fmt(f['balance_defect'])} |")
    lines += ['', r'末段取最后 20% 时间。谱尾取两个方向中至少一个次数达到 $\lfloor0.8(n+2)\rfloor$ '
              r'的总场系数的 $L^2$ 范数占比。壁面电场取四条边各 321 个余弦分布点上的最大绝对值。',
              '', r'总物理能量 $E$ 的收支残差采用以下连续关系。', '',
              '$$', r'\delta=\frac{dE}{dt}+\frac{\|\omega\|^2}{Re}+\frac{\|j\|^2}{Rm}-P,\qquad '
              r'P=-\frac{1}{Re}\int_0^1g(x)\omega(x,1)\,dx.', '$$', '',
              '初值不计算导数。内部时刻用相邻积分节点的中心差分，终点用二阶后差。'
              '壁面应力重构、自然条件近似、时间离散和差分都会影响收支残差。'
              '顶盖持续输入机械功，不能由此推出 SAV 离散能量单调。', '']
    lines += ['## 末两帧间的变化', '',
              r'同一算例最后两个快照的 $L^2$ 差除以末帧范数。该量衡量场随时间的变化，不能替代空间加密检查。', '',
              r'| 运行 ID | 时间区间 | $U$ | $B$ | $B-B_0$ | $\omega$ | $j$ |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for c in by_id.values():
        change = c['last_interval']
        lines.append(f"| {c['id']} | {change['start']:g} – {change['end']:g} | "
                     + ' | '.join(_fmt(change[k]) for k in _FIELDS)+' |')
    lines.append('')
    if figures:
        lines += [f'## 总场快照 · {ref.id}', '', '![速度、磁场、涡量和电流](fields.png)', '']
    lines += ['[逐时刻指标](metrics.json) · [运行清单与来源](analysis.json)', '']
    return '\n'.join(lines)


def report(run_ids: list[str], report_id: str, *, phase: str = 'production',
           figures: bool = True) -> Path:
    """Publish a new report only after every requested run and figure succeeds."""
    target = _path('reports', report_id)
    if target.exists():
        raise FileExistsError(target)
    paths = [_path('runs', name) for name in run_ids]
    cases = [read_run(p) for p in paths]
    if any(c.manifest['config']['phase'] != phase for c in cases):
        raise ValueError('Run phase does not match the requested report phase')
    cases.sort(key=lambda c: (-c.dt, c.n))
    data = compare_cases(cases)
    if not data['pairs'] or any(len(p['snapshots']) < 2 for p in data['pairs']):
        raise ValueError('Supply comparable runs with common positive snapshot times')
    ref = max(cases, key=lambda c: (c.T, c.n, -c.dt))
    inputs = {p.name: digest(p/'manifest.json') for p in paths}
    analysis = dict(phase=phase, reference=ref.id, manifests=inputs,
                    compute_sha256=ref.manifest['source']['code_sha256'],
                    source=provenance(task_paths=('postprocess', 'tools/report_legendre_mhd_lid.py')))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp)/'report'
        out.mkdir()
        if figures:
            from postprocess.legendre_mhd_lid_plot import render_fields, render_history
            render_history(ref, data, out/'stability.png')
            render_fields(ref, out/'fields.png')
        (out/'summary.md').write_text(_summary(ref, data, figures))
        (out/'metrics.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        analysis['files'] = {p.name: digest(p) for p in sorted(out.iterdir())}
        (out/'analysis.json').write_text(json.dumps(analysis, indent=2, allow_nan=False)+'\n')
        out.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-id', required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--phase', choices=('screen', 'production'), default='production')
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    print(report(args.runs, args.report_id, phase=args.phase, figures=not args.no_figures))


if __name__ == '__main__':
    main()
