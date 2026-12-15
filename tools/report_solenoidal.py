"""Compare explicit direct and Woodbury vortex records, without running a solver."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from html import escape
import json
from math import isclose, isfinite
from pathlib import Path
import platform
import re
from statistics import median
from typing import Any

from run_support import source as provenance

Row = dict[str, Any]
SOLVERS = ('direct', 'woodbury')
PI_STEP_RTOL = 1e-6
# The benchmark uses the default PI limits with no CFL limiter.
PI_MIN_FACTOR, PI_MAX_FACTOR = 0.2, 2.0
MAXIMA = ('residual', 'scalar_residual', 'continuity_residual', 'divergence_inf')


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _path(root: str, name: str) -> Path:
    _check(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name)), f'无效编号 {name}')
    path = Path(root) / 'solenoidal' / name
    _check(path.resolve() == Path.cwd() / path, f'目录不允许符号链接 {path}')
    return path


def _decision(a: Row, atol: float, number: int) -> None:
    """A failed solve has no estimate. A failed diagnostic can follow a valid estimate."""
    message = f'PI 试步 {number} 的误差或决策无效'
    error, eu, er, defect = a['error'], a['error_u'], a['error_r'], a['scalar_defect']
    reason = a['reason']
    exception = reason.startswith(('RuntimeError: ', 'FloatingPointError: ', 'LinAlgError: '))
    _check(a['accepted'] is (reason == ''), message)
    if exception and error is None:
        _check(eu is None and er is None and defect is None, message)
        return

    # The writer represents nonfinite measurements as null, never as zero.
    _check(defect is None or isfinite(defect), message)
    _check(all(x is None or 0 <= x < float('inf') for x in (eu, er)), message)
    scaled = abs(defect)/atol if defect is not None else float('inf')
    if isfinite(scaled):
        _check(er is not None and isclose(er, scaled), message)
    else:
        _check(er is None, message)
    if reason == 'nonfinite_error':
        _check(error is None and (eu is None or er is None), message)
        return
    _check(eu is not None and er is not None and error == max(eu, er), message)
    if error > 1:
        _check(reason == 'error_exceeded', message)
    else:
        _check(a['accepted'] or exception, message)


def _pi(record: Row, end: float) -> None:
    config = record['config']
    time, proposal, accepted = 0., config['dt'], 0
    history = (None, None, None)
    attempts = record['attempts']
    for i, a in enumerate(attempts, 1):
        dt, factor = a['step'], a['factor']
        _check(a['controller'] == 'PIController' and a['boundary_partition'] is False
               and a['output_truncated'] is False and isclose(a['t'], time, rel_tol=1e-12)
               and 0 < dt and PI_MIN_FACTOR <= factor <= PI_MAX_FACTOR
               and isclose(dt, min(proposal, end-time), rel_tol=1e-12), f'PI 试步 {i} 的时间或步长不连续')
        _check(history == tuple(a['previous_accepted_error'+k] for k in ('', '_u', '_r')),
               f'PI 试步 {i} 的历史不一致')
        _decision(a, config['scalar_atol'], i)
        proposal = dt*factor
        if a['accepted']:
            accepted += 1
            time += dt
            history = (a['error'], a['error_u'], a['error_r'])
        else:
            _check(factor <= .8, f'PI 试步 {i} 拒绝后未按上限缩步')
    _check(accepted == record['accepted_steps'] > 0 and len(attempts)-accepted == record['rejected_steps']
           and attempts[-1]['accepted'] and isclose(time, end, rel_tol=1e-12), 'PI 步数或终点错误')


def _fixed_samples(r: Row) -> list[int]:
    c = r['config']
    steps, warmup, times = c['steps'], c['warmup'], r['step_s']
    _check(1 <= warmup < steps == len(times) and c['sample'] >= 1
           and not {'attempts', 'accepted_steps', 'rejected_steps'}.intersection(r)
           and all(t > 0 for t in times) and times[0] == r['first_step_s']
           and isclose(sum(times), r['advance_s'])
           and isclose(1000*median(times[warmup:]), r['median_step_ms']), '固定步计时不完整')
    return sorted({1, steps, *range(c['sample'], steps+1, c['sample'])})


def _check_work(record: Row) -> None:
    """A full trial costs four batches, doubled by Woodbury refinement."""
    config, metrics = record['config'], record['solver_metrics']
    solves, factors = metrics['stokes_solves'], metrics['stokes_factorizations']
    full = 4 if config['linear_solver'] == 'direct' else 8
    attempts = record.get('attempts', [])
    count = len(attempts) if attempts else config['steps']
    _check(type(solves) is int and type(factors) is int and 0 < factors <= count, '求解次数或分解次数无效')
    if not attempts or 'provenance' not in record:
        # Legacy records lack per-trial counters. Only pre-estimate exceptions
        # can have fewer than four stages, so check the tight aggregate bounds.
        interrupted = sum(a['error'] is None and a['reason'] != 'nonfinite_error' for a in attempts)
        _check((count-interrupted)*full <= solves <= count*full, '求解次数与试步不符')
        return
    for i, a in enumerate(attempts, 1):
        work, factored = a['stokes_solves'], a['stokes_factorizations']
        interrupted = a['error'] is None and a['reason'] != 'nonfinite_error'
        _check(type(work) is int and 0 <= work <= full and (interrupted or work == full)
               and type(factored) is int and factored in (0, 1), f'PI 试步 {i} 的求解次数或分解次数无效')
    _check(solves == sum(a['stokes_solves'] for a in attempts)
           and factors == sum(a['stokes_factorizations'] for a in attempts), '逐次求解次数或分解次数与总数不符')


def _check_source(r: Row) -> None:
    env, device = r['environment'], r['config']['device']
    _check(bool(re.fullmatch('[a-f0-9]{64}', r['source_sha256'])) and all(env[k] for k in ('host', 'python', 'numpy')),
           '缺少源码哈希或设备环境')
    if device == 'cuda':
        _check(bool(env['gpu'] and env['cupy']) and (env['mps'] is None or 0 < int(env['mps']) <= 100),
               'CUDA 设备或 MPS 配置无效')
    if 'provenance' in r:
        source = r['provenance']
        files = source['source_files']
        _check(source['source_schema'] == 2
               and source['code_sha256'] == r['source_sha256'] == provenance.source_fingerprint(files)
               and {*provenance.ENVIRONMENT_FILES, 'tools/benchmark_solenoidal.py', 'run_support/source.py',
                    'solver/__init__.py'} <= files.keys()
               and any(map(provenance.is_cuda_source, files)) == (device == 'cuda')
               and (device != 'cuda' or bool({'solver_gpu/__init__.py', 'solver/cuda/__init__.py'} & files.keys()))
               and all(re.fullmatch('[a-f0-9]{64}', digest) for digest in files.values()), '计算来源无效')
        if device == 'cuda':
            cuda = source['cuda']
            _check(all(cuda[k] == env[k] for k in ('cupy', 'gpu', 'mps'))
                   and cuda['driver'] > 0 and cuda['runtime'] > 0 and bool(cuda['packages']),
                   'CUDA 环境与设备不一致')
        else:
            _check('cuda' not in source, 'CPU 记录含有 CUDA 设备来源')


def _validate(r: Row, name: str) -> None:
    c = r['config']
    _check(c['run_id'] == name and c['method'] == 'strong' and c['linear_solver'] in SOLVERS
           and c['projection'] in SOLVERS and c['variable'] is False and c['device'] in ('cpu', 'cuda')
           and type(c['size']) is int and c['size'] >= 3
           and all(0 < c[k] < float('inf') for k in ('dt', 'nu', 'scalar_atol'))
           and 0 <= min(c['atol'], c['rtol']) and 0 < c['atol']+c['rtol'] < float('inf'), '配置无效')
    _check(0 <= r['setup_s'] < r['total_s'] < float('inf') and r['advance_s'] > 0
           and isclose(r['total_s'], r['setup_s']+r['advance_s']), '总时间无效')
    _check_source(r)
    end = c['adaptive_until']
    if end is None:
        indices = _fixed_samples(r)
    else:
        _check(0 < end < float('inf') and 'step_s' not in r, 'PI 终点无效')
        _pi(r, end)
        indices = [r['accepted_steps']]
    _check_work(r)
    _check([s['step'] for s in r['samples']] == indices, '采样不完整')
    _check(all(0 <= r['stage_max'][k] < float('inf') for k in MAXIMA), '阶段诊断无效')
    for sample in r['samples']:
        target = end if end is not None else sample['step']*c['dt']
        _check(isclose(sample['t'], target, rel_tol=1e-12) and isfinite(sample['r'])
               and all(0 <= sample[k] < float('inf') for k in ('velocity_l2_error', 'divergence_inf')),
               '采样时间、终点或误差无效')


def _source_identity(record: Row) -> Row | None:
    """Job identifiers vary across repeats. Keep all device and library versions."""
    if 'provenance' not in record:
        return None
    source = dict(record['provenance'])
    source.pop('job_id', None)
    if 'cuda' in source:
        source['cuda'] = {k: v for k, v in source['cuda'].items() if k != 'job_id'}
    return source


def _environment(record: Row) -> Row:
    return {k: v for k, v in record['environment'].items() if k not in ('job', 'job_id')}


def _reason(attempt: Row) -> str:
    return attempt['reason'].partition(':')[0]


def _settings(config: Row) -> Row:
    """Only compare the options used by this mode of advancement."""
    unused = ('steps', 'sample', 'warmup') if config['adaptive_until'] is not None else ('atol', 'rtol', 'scalar_atol')
    return {k: v for k, v in config.items() if k not in ('run_id', 'linear_solver', *unused)}


def _check_pair(ref: Row, r: Row) -> None:
    name = r['config']['run_id']
    config = r['config']
    _check(_settings(config) == _settings(ref['config']) and _environment(r) == _environment(ref)
           and r['source_sha256'] == ref['source_sha256'] and _source_identity(r) == _source_identity(ref),
           f'{name} 配置、环境或源码不同')
    if config['adaptive_until'] is not None:
        trials = r['attempts']
        _check(len(trials) == len(ref['attempts']) and all(
            _reason(a) == _reason(b) and isclose(a['step'], b['step'], rel_tol=PI_STEP_RTOL)
            for a, b in zip(trials, ref['attempts'])), f'{name} 的 PI 拒步决策或步序不同')


def _compare(records: list[Row]) -> list[Row]:
    ref = records[0]
    config = ref['config']
    env = _environment(ref)
    pi = config['adaptive_until'] is not None
    controls = ('atol', 'rtol', 'scalar_atol') if pi else ('warmup', 'sample')
    settings = {k: config[k] for k in ('device', 'size', 'nu', 'projection', 'dt', *controls)}
    rows = []
    for solver in SOLVERS:
        runs = [r for r in records if r['config']['linear_solver'] == solver]
        _check(len(runs) > 0 and len(runs)*2 == len(records), '两种求解器需要相同数量的对照记录')
        for r in runs:
            _check_pair(ref, r)
        reasons = Counter(_reason(a) for a in runs[0].get('attempts', []) if not a['accepted'])
        rows.append(dict(**settings, **env, linear_solver=solver, mode='pi' if pi else 'fixed', repeats=len(runs),
                         median_step_ms=None if pi else median(r['median_step_ms'] for r in runs),
                         setup_s=median(r['setup_s'] for r in runs), advance_s=median(r['advance_s'] for r in runs),
                         total_s=median(r['total_s'] for r in runs), final_time=runs[0]['samples'][-1]['t'],
                         accepted_steps=ref['samples'][-1]['step'], rejected_steps=ref.get('rejected_steps', 0),
                         rejection_reasons=', '.join(f'{k} × {n}' for k, n in reasons.items()),
                         velocity_l2_error=max(r['samples'][-1]['velocity_l2_error'] for r in runs),
                         **{k: max(r['stage_max'][k] for r in runs) for k in MAXIMA},
                         source_sha256=ref['source_sha256'], run_ids=' '.join(r['config']['run_id'] for r in runs),
                         record_sha256=' '.join(r['record_sha256'] for r in runs)))
    metric = 'total_s' if pi else 'median_step_ms'
    for row in rows:
        row['speedup'] = rows[0][metric]/row[metric]
        row['advance_speedup'] = rows[0]['advance_s']/row['advance_s']
    return rows


def _comparison_table(rows: list[Row], mode: str) -> str:
    pairs = [r for r in rows if r['mode'] == mode]
    if not pairs:
        return ''
    title, metric, unit = (('PI 自适应 · 总耗时', 'total_s', '秒') if mode == 'pi'
                           else ('固定步长 · 预热后单步', 'median_step_ms', '毫秒'))
    scale = max(1., *(r['speedup'] for r in pairs))
    headings = ('设备', '每向模态', f'直接法 / {unit}', f'Woodbury / {unit}', '加速比')
    parts = [f'<section><h2>{title}</h2><div><table><tr>',
             *(f'<th>{s}</th>' for s in headings), '</tr>']
    for baseline, candidate in zip(pairs[::2], pairs[1::2], strict=True):
        speed = candidate['speedup']
        device = escape(candidate.get('gpu', 'CPU'))
        if candidate.get('mps'):
            device += f" · MPS {int(candidate['mps'])}%"
        color = '#07796c' if speed >= 1 else '#b65724'
        parts.append(f'<tr><td>{device}</td><td>{candidate["size"]}</td>'
                     f'<td>{baseline[metric]:.4g}</td><td>{candidate[metric]:.4g}</td>'
                     f'<td class="bar" style="--w:{speed/scale:.2%};--c:{color}">{speed:.3f}×</td></tr>')
    return ''.join([*parts, '</table></div></section>'])


def _html(rows: list[Row]) -> str:
    parts = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>逐点无散谱方法对照</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{font:16px/1.65 system-ui;color:#173345;margin:3% auto;max-width:1240px;padding:0 1em}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:.45em;text-align:right}th{background:#16475a;color:white}tr:nth-child(odd){background:#edf6f7}
td:first-child,th:first-child{text-align:left}
.bar{width:35%;color:var(--c);font-weight:700}
.bar:before{content:"";float:left;margin-top:.5em;border-radius:3px;
background:var(--c);width:calc(var(--w)*.68);height:.68em}
section{margin-bottom:2.2em}h1,h2{letter-spacing:.02em}h2{font-size:1.25rem}
details{padding:.45em;border-bottom:1px solid #d4e2e5}a{color:#006e64}
summary{cursor:pointer}div{overflow:auto}code{overflow-wrap:anywhere}</style>
<h1>逐点无散谱方法 · 受迫涡旋</h1>
<a href="summary.csv">下载 CSV</a>　<a href="#accuracy">查看精度和阶段残差</a>　<a href="#runs">核对运行来源</a>
<p>每组使用相同数量的对照记录，计时取中位数。固定步按每次去掉预热后的单步中位数比较，PI 按总秒数比较。
总秒数含建模和推进，含预热或拒步，不含共同初值投影。加速比为直接法用时除以该法用时。
大于 1 表示 Woodbury 更快。两张表的条形长度分别按表内最大值缩放。</p>''',
             _comparison_table(rows, 'pi'), _comparison_table(rows, 'fixed'), '''
<h2 id="accuracy">精度和阶段残差</h2>
<p>速度 L² 误差取终点对解析解的误差。误差、阶段动量残差和阶段物理散度均列组内最大值。
PI 仅统计接受步的阶段诊断，逐次核对拒步决策及试步步长（相对容差 10⁻⁶）。</p>
<div><table><tr><th>设备</th><th>n</th><th>步法</th><th>求解器</th><th>ms/步</th><th>总秒</th>
<th>加速比</th><th>接受/拒绝</th><th>每次运行拒步原因</th><th>终点</th><th>速度 L²</th><th>动量残差</th><th>物理散度</th></tr>''']
    sources = []
    for r in rows:
        device, mode = 'CPU', '固定步' if r['mode'] == 'fixed' else 'PI'
        if r['device'] == 'cuda':
            device = f"CUDA 共享 MPS {r['mps']}%" if r['mps'] else 'CUDA · MPS 未记录'
        ms = '—' if r['median_step_ms'] is None else f"{r['median_step_ms']:.4g}"
        label = f"{device} · n={r['size']} · {mode} · {r['linear_solver']} · {r['repeats']} 次"
        cells = (device, r['size'], mode, r['linear_solver'], ms, f"{r['total_s']:.4g}", f"{r['speedup']:.3f}×",
                 f"{r['accepted_steps']}/{r['rejected_steps']}", r['rejection_reasons'] or '—', f"{r['final_time']:.8g}",
                 *(f'{r[k]:.3e}' for k in ('velocity_l2_error', 'residual', 'divergence_inf')))
        parts.append('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in cells)+'</tr>')
        info = f"{r['host']} {r.get('gpu', '')} · ν={r['nu']} · 初始步长 {r['dt']} · 初值投影 {r['projection']}"
        info += (f" · atol={r['atol']} · rtol={r['rtol']} · 标量容差 {r['scalar_atol']}" if mode == 'PI'
                 else f" · 预热 {r['warmup']} 步")
        sources.append(f"<details><summary>{escape(label)}</summary>{escape(info)}<br><code>{r['run_ids']}"
                       f"<br>源码 SHA256 {r['source_sha256']}</code></details>")
    return '\n'.join([*parts, '</table></div><h2 id="runs">运行来源</h2><a href="analysis.json">分析记录</a>',
                      '<p>各编号对应 <code>runs/solenoidal/运行编号/record.json</code>。'
                      'CSV 按编号顺序列出原始记录及分析脚本的 SHA256。</p>',
                      *sources, '</html>'])


def _read(name: str) -> Row:
    path = _path('runs', name) / 'record.json'
    _check(not path.is_symlink(), f'{path} 不允许符号链接')
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
        _validate(record, name)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} 记录无效，{exc}') from exc
    record['record_sha256'] = sha256(raw).hexdigest()
    return record


def report(run_ids: list[str], report_id: str) -> Path:
    target = _path('reports', report_id)
    _check(bool(run_ids) and len(set(run_ids)) == len(run_ids), '需要不重复的显式运行编号')
    groups: dict[tuple[str, int, bool], list[Row]] = {}
    inputs = []
    for name in run_ids:
        record = _read(name)
        c = record['config']
        groups.setdefault((c['device'], c['size'], c['adaptive_until'] is not None), []).append(record)
        inputs.append(dict(run_id=name, path=f'runs/solenoidal/{name}/record.json', sha256=record['record_sha256'],
                           solver_metrics=record['solver_metrics'], source_sha256=record['source_sha256'],
                           rejection_reasons=Counter(a['reason'] for a in record.get('attempts', []) if not a['accepted'])))
    rows = [row for key in sorted(groups) for row in _compare(groups[key])]
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    for row in rows:
        row['analysis_sha256'] = digest
    page = _html(rows)
    sources = {'tools/report_solenoidal.py': digest,
               'run_support/source.py': provenance.digest(Path(provenance.__file__))}
    analysis = dict(status='complete', report_id=report_id, inputs=inputs,
                    parameters=dict(run_ids=run_ids, pi_step_rtol=PI_STEP_RTOL),
                    source=dict(source_files=sources, python=platform.python_version()))
    metadata = json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False)+'\n'
    target.mkdir(parents=True, exist_ok=False)
    with (target/'summary.csv').open('x', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    (target/'index.html').write_text(page, encoding='utf-8')
    (target/'analysis.json').write_text(metadata, encoding='utf-8')
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True, nargs='+', action='extend')
    parser.add_argument('--report-id', required=True)
    args = parser.parse_args(argv)
    try:
        print(report(args.run_id, args.report_id))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
