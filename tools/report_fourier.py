"""Compare explicit old/new periodic Fourier benchmark IDs without running a solver."""
from __future__ import annotations

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median
from typing import Any

import numpy as np

from run_support.source import digest, source_fingerprint

Row = dict[str, Any]
Arrays = dict[str, np.ndarray]
BENCHMARK = 'tools/benchmark_fourier.py'
STAGES = ('stage_residual', 'stage_scalar_residual', 'stage_continuity_residual',
          'stage_divergence_inf', 'stage_r')
TOL = 2e-11
DEFECT_LIMIT = 1e-10


def _folder(root: str, name: str) -> Path:
    path = Path(root)/'fourier_single'/name
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name) or path.resolve() != path.absolute():
        raise ValueError(f'非法编号或路径 {name}')
    return path


def _read(name: str) -> tuple[Row, Arrays]:
    folder = _folder('runs', name)
    path = folder/'result.npz'
    manifest = folder/'manifest.json'
    if path.is_symlink() or manifest.is_symlink():
        raise ValueError(f'{name} 记录包含符号链接')
    meta = json.loads(manifest.read_text())
    if meta['format'] != 'periodic-fourier-benchmark-v1' or meta['status'] != 'complete':
        raise ValueError(f'{name} 记录版本不匹配或运行未完成')
    source, c = meta['source'], meta['config']
    files = source['source_files']
    if (meta['sha256'] != digest(path) or source['source_schema'] != 2 or BENCHMARK not in files
            or not all(re.fullmatch('[0-9a-f]{64}', v) for v in files.values())
            or source['code_sha256'] != source_fingerprint(files)):
        raise ValueError(f'{name} 结果或源码清单 SHA256 校验失败')
    steps, n, stride = c['steps'], c['n'], meta['sample_stride']
    if (c['run_id'] != name or c['backend'] not in ('cpu', 'gpu') or c['case'] not in ('ns', 'mhd', 'forced')
            or meta['scheme'] != 'sdirk3_mrsav' or n < 16 or stride != (n+511)//512
            or steps < 1 or not 0 < c['dt'] < float('inf')):
        raise ValueError(f'{name} 配置无效')
    times = meta['seconds']
    pool = meta['max_cupy_pool_reserved_bytes']
    if (len(times) != c['repeat'] or not times
            or not all(isfinite(t) and t > 0 for t in [*times, meta['setup_seconds'], meta['cold_seconds']])
            or not isclose(meta['median_ms_per_step'], 1000*median(times)/steps, rel_tol=1e-12)
            or not 0 < meta['maxrss_bytes'] < float('inf')
            or (c['backend'] == 'gpu' and (not source['cuda']['gpu'] or not pool or not 0 < pool < float('inf')))):
        raise ValueError(f'{name} 计时或内存记录无效')

    with np.load(path, allow_pickle=False) as record:
        data = dict(record)
    m = (n+stride-1)//stride
    shapes = {'time': (steps+1,), 'u': (m, m), 'v': (m, m)}
    shapes.update({'pressure': (m, m)} if c['case'] == 'ns' else {'magnetic_field': (2, m, m)})
    shapes.update({k: (steps, 4) for k in STAGES})
    shapes.update({k: (steps+1,) for k in meta['final']})
    if (data.keys() != shapes.keys() or not {'r', 'kinetic', 'divergence_inf', 'dissipation'} <= meta['final'].keys()
            or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in shapes.items())
            or any(data[k][-1] != v for k, v in meta['final'].items())
            or data['time'][-1] != meta['end']
            or not np.allclose(data['time'], c['dt']*np.arange(steps+1), atol=0., rtol=1e-11)):
        raise ValueError(f'{name} 物理场、阶段、节点或终点记录无效')
    return meta, data


def _metrics(meta: Row, data: Arrays) -> Row:
    return dict(run=meta['config']['run_id'], job=meta['job'], sha256=meta['sha256'], code_sha256=meta['source']['code_sha256'],
                setup_s=meta['setup_seconds'], cold_step_s=meta['cold_seconds'], total_s=median(meta['seconds']),
                ms_step=meta['median_ms_per_step'], rss_bytes=meta['maxrss_bytes'],
                cupy_pool_bytes=meta['max_cupy_pool_reserved_bytes'],
                residual=float(np.max(data['stage_residual'])),
                scalar_residual=float(np.max(data['stage_scalar_residual'])),
                continuity=float(np.max(data['stage_continuity_residual'])),
                divergence=max(float(np.max(v)) for k, v in data.items() if k.endswith('divergence_inf')))


def compare(old: str, new: str) -> Row:
    left, a = _read(old)
    right, b = _read(new)
    config = left['config']
    space = dict(left['space'], discretization='fourier_solenoidal', coefficient_layout='transverse_complex_v1')
    if (left['space']['discretization'] != 'fourier_leray' or right['space'] != space
            or right['config'] != dict(config, run_id=new) or a.keys() != b.keys()
            or any(left[k] != right[k] for k in ('scheme', 'physics', 'gamma', 'sample_stride'))
            or not np.array_equal(a['time'], b['time'])):
        raise ValueError(f'{old} 与 {new} 未匹配旧新布局、配置或节点')
    before, after = left['source'], right['source']
    if (before['source_files'][BENCHMARK] != after['source_files'][BENCHMARK]
            or any(before.get(k) != after.get(k) for k in ('python', 'platform', 'packages', 'threads',
                                                           'fftw_version', 'cuda'))):
        raise ValueError(f'{old} 与 {new} 基准脚本或运行环境不同')

    errors = {}
    for key, values in a.items():
        candidate = b[key]
        errors[key] = float(np.max(np.abs(candidate-values)))
        if key.endswith(('residual', 'divergence_inf')):
            for name, x in ((old, values), (new, candidate)):
                if np.min(x) < 0 or np.max(x) > DEFECT_LIMIT:
                    raise ValueError(f'{name} 的 {key} 超限，最大值 {np.max(x):.4e}')
        elif not np.allclose(candidate, values, rtol=TOL, atol=TOL):
            raise ValueError(f'{old} 与 {new} 的 {key} 不符，最大差 {errors[key]:.4e}')

    row = dict(config, end=left['end'], stride=left['sample_stride'], gpu=before.get('cuda', {}).get('gpu'),
               mps=before.get('cuda', {}).get('mps'), velocity_diff=max(errors['u'], errors['v']),
               magnetic_diff=errors.get('magnetic_field'), pressure_diff=errors.get('pressure'),
               r_diff=max(errors['r'], errors['stage_r']), stage_diff=max(errors[k] for k in STAGES),
               node_diff=max(errors[k] for k in left['final']))
    del row['run_id']
    for prefix, metrics in [('old', _metrics(left, a)), ('new', _metrics(right, b))]:
        row.update({f'{prefix}_{k}': v for k, v in metrics.items()})
    row['speedup'] = row['old_ms_step']/row['new_ms_step']
    return row


def _summary(rows: list[Row]) -> str:
    lines = ['# 双周期 Fourier 新旧对照', '',
             f'共 {len(rows)} 对通过校验。终态速度、磁场或 NS 末级压力按记录中的步幅抽样，'
             f'逐节点诊断和四阶段标量按绝对与相对容差各 {TOL:g} 比较。'
             f'每版残差和散度分别要求不超过 {DEFECT_LIMIT:g}。', '',
             '计时取预热后到达相同终点的推进耗时中位数。每次固定步长，无拒步。'
             '倍率为旧耗时除以新耗时，小于 1 表示变慢。'
             'CPU 列出进程峰值 RSS，GPU 列出 CuPy 池保留量，后者不含池外显存。', '',
             '|算例|旧 → 新|步数 × 重复|场最大差|动量残差峰值 旧 → 新|毫秒/步 旧 → 新|倍率|MiB 旧 → 新|',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        metric = 'cupy_pool_bytes' if r['backend'] == 'gpu' else 'rss_bytes'
        err = max(r['velocity_diff'], r['pressure_diff'] or 0., r['magnetic_diff'] or 0.)
        lines.append(f"|{r['backend'].upper()} {r['case']} {r['n']}²|{r['old_run']} → {r['new_run']}|"
                     f"{r['steps']} × {r['repeat']}|{err:.2e}|"
                     f"{r['old_residual']:.2e} → {r['new_residual']:.2e}|"
                     f"{r['old_ms_step']:.3f} → {r['new_ms_step']:.3f}|{r['speedup']:.3f}×|"
                     f"{r['old_'+metric]/2**20:.1f} → {r['new_'+metric]/2**20:.1f}|")
    return '\n'.join([*lines, '', '[逐项数据、建模、冷启动和终点耗时](comparison.csv)', ''])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', nargs=2, action='append', metavar=('OLD', 'NEW'), required=True)
    parser.add_argument('--report-id', required=True)
    args = parser.parse_args()
    try:
        out = _folder('reports', args.report_id)
        rows = [compare(*pair) for pair in args.pair]
        out.mkdir(parents=True, exist_ok=False)
        with (out/'comparison.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (out/'summary.md').open('x', encoding='utf-8') as f:
            f.write(_summary(rows))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(out/'summary.md')


if __name__ == '__main__':
    main()
