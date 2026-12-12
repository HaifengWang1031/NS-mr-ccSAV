"""Verify committed MAC checkpoints and PI histories on CPU without advancing a flow."""
import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from run_support.mac_checkpoint import committed_blocks, read_checkpoint
from run_support.source import digest
from solver.adaptivity import AdaptiveContinuation
from solver.core import State

Row = dict[str, Any]
_MEMORY = ('pool_used_bytes', 'pool_reserved_bytes', 'gpu_free_bytes')
_MAXIMA = ('divergence_inf', 'max_residual', 'max_scalar_residual', 'max_divergence')


@dataclass
class _Run:
    summary: Row
    nodes: list[Row]
    attempts: list[Row]
    state: State


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _history(record: Row, old: AdaptiveContinuation, config: Row) -> AdaptiveContinuation:
    """Check proposals and PI history across retries, including the first trial after restart."""
    time, proposal = record['start_time'], old.step
    accepted, attempted = old.accepted_steps, old.attempted_steps
    nodes, attempts = record['nodes'], record['attempts']
    _check(bool(nodes) and bool(attempts) and attempts[-1]['accepted'] is True, '块未在接受节点结束')
    for trial in attempts:
        attempted += 1
        label = f'试步 {attempted}'
        dt, factor = trial['step'], trial['factor']
        remaining = config['end_time'] - time
        _check(trial['t'] == time and dt > 0 and isclose(dt, min(proposal, remaining), rel_tol=1e-13)
               and 0 < factor < float('inf'), f'{label} 起点或步长不连续')
        previous = (trial['previous_accepted_error'], trial['previous_accepted_error_u'],
                    trial['previous_accepted_error_r'])
        _check(previous == (old.previous_error, old.previous_u, old.previous_r), f'{label} PI 历史不一致')
        _check(trial['controller'] == 'PIController' and trial['boundary_partition'] is False
               and trial['output_truncated'] is False, f'{label} 不是自然 PI 节点')
        proposal = dt * factor
        if trial['accepted'] is False:
            _check(bool(trial['reason']) and factor < 1, f'{label} 拒步缺少原因或未缩步')
            continue
        error, eu, er = trial['error'], trial['error_u'], trial['error_r']
        _check(trial['accepted'] is True and trial['reason'] == '' and 0 <= min(eu, er)
               and error == max(eu, er) <= 1, f'{label} 接受标志或误差无效')
        index = accepted - record['start_step']
        _check(index < len(nodes), f'{label} 缺少接受节点')
        node = nodes[index]
        accepted += 1
        proposal = min(proposal, config['controller']['max_step'])
        _check(node['index'] == accepted and time < node['t'] <= config['end_time']
               and isclose(node['t'], time + dt, rel_tol=1e-13) and node['next_step'] == proposal,
               f'接受节点 {accepted} 的时间、编号或下一步长不一致')
        _check(isfinite(node['r']) and all(0 <= node[k] < float('inf') for k in ('kinetic', *_MAXIMA)),
               f'接受节点 {accepted} 诊断无效')
        time = node['t']
        old = AdaptiveContinuation(proposal, error, eu, er, accepted, attempted)
    _check(accepted == record['start_step'] + len(nodes), '接受节点数与试步记录不一致')
    return old


def _read(run_id: str, expected: int, require_rejection: bool) -> _Run:
    _check(bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id)), '无效运行编号')
    blocks = committed_blocks(Path('runs/mac_restart') / run_id)
    config = blocks[0][1]['config']
    history = AdaptiveContinuation(min(config['initial_step'], config['controller']['max_step']))
    nodes: list[Row] = []
    attempts: list[Row] = []
    boundaries = []
    for checkpoint, record, record_sha256 in blocks:
        block = checkpoint.parent
        history = _history(record, history, config)
        nodes.extend(record['nodes'])
        attempts.extend(record['attempts'])
        state, saved = read_checkpoint(checkpoint, config)
        time = nodes[-1]['t']
        _check(state.t == time and state.r == nodes[-1]['r'] and state.u.shape == (config['n'], config['n']+1)
               and saved == history and asdict(saved) == record['continuation'], f'{block} 检查点与节点或续算历史不一致')
        # committed_blocks has already verified both files against their digests.
        boundary = {k: record[k] for k in ('job_id', 'session', 'start_step', 'start_time', 'compute_seconds',
                                          'write_seconds', 'checkpoint_bytes', 'checkpoint_sha256', 'parent_sha256')}
        boundaries.append(dict(boundary, path=block.as_posix(), record_sha256=record_sha256,
                               end_step=len(nodes), end_time=time))
    _check(len(nodes) == expected, f'{run_id} 要求 {expected} 步，实际 {len(nodes)} 步')
    _check(not require_rejection or not attempts[0]['accepted'], f'{run_id} 首次试步未被拒绝')
    rejected = Counter(a['reason'] for a in attempts if not a['accepted'])
    ranges = {}
    for key in _MEMORY:
        values = [node[key] for node in nodes if node[key] is not None]
        ranges[key] = [min(values), max(values)] if values else None
    summary = dict(run_id=run_id, config=config, blocks=boundaries, continuation=asdict(history),
                   accepted_steps=len(nodes), attempted_steps=len(attempts), rejected_steps=rejected.total(),
                   rejection_rate=rejected.total()/len(attempts), rejection_reasons=dict(rejected),
                   first_attempt_rejected=not attempts[0]['accepted'], final_time=time, final_r=state.r,
                   first_kinetic=nodes[0]['kinetic'], final_kinetic=nodes[-1]['kinetic'], memory_bytes=ranges,
                   maxima={k: max(n[k] for n in nodes) for k in _MAXIMA},
                   **{k: sum(b[k] for b in boundaries) for k in ('compute_seconds', 'write_seconds', 'checkpoint_bytes')})
    return _Run(summary, nodes, attempts, state)


def _compare(a: _Run, b: _Run) -> Row:
    def numerical(nodes: list[Row]) -> list[Row]:
        return [{k: v for k, v in node.items() if k not in _MEMORY} for node in nodes]

    checks = {k: a.summary[k] == b.summary[k] for k in ('config', 'continuation')}
    checks.update(nodes=numerical(a.nodes) == numerical(b.nodes), attempts=a.attempts == b.attempts,
                  r=a.state.r == b.state.r, u=np.array_equal(a.state.u, b.state.u),
                  v=np.array_equal(a.state.v, b.state.v))
    differences: dict[str, float | None] = {'r': abs(a.state.r - b.state.r)}
    for name in ('u', 'v'):
        x, y = getattr(a.state, name), getattr(b.state, name)
        differences[name] = float(np.max(np.abs(x-y))) if x.shape == y.shape else None
    return dict(reference=b.summary, identical=checks, max_abs_difference=differences, passed=all(checks.values()))


def _markdown(s: Row) -> str:
    lines = [f"# MAC 续算核验 · {s['run_id']}", '',
             f"共试步 {s['attempted_steps']} 次，接受 {s['accepted_steps']} 步，拒绝 {s['rejected_steps']} 次"
             f"（{s['rejection_rate']:.2%}）。首次试步{'被拒绝' if s['first_attempt_rejected'] else '通过'}。",
             f"时间从 0 推进至 {s['final_time']:.16g}。首个接受节点动能为 {s['first_kinetic']:.12g}，"
             f"末节点为 {s['final_kinetic']:.12g}，末态标量为 {s['final_r']:.12g}。",
             f"计算用时 {s['compute_seconds']:.3f} 秒，检查点写入与读回校验用时 {s['write_seconds']:.3f} 秒。",
             '', '## 全程最大值', '']
    for key, name in zip(_MAXIMA, ('节点散度', '阶段动量残差', '标量残差', '阶段散度'), strict=True):
        lines.append(f"- {name} {s['maxima'][key]:.6g}")
    for key, name in zip(_MEMORY, ('显存池已用', '显存池保留', '设备空闲显存'), strict=True):
        if bounds := s['memory_bytes'][key]:
            lines.append(f'- {name} {bounds[0]/2**20:.2f} 至 {bounds[1]/2**20:.2f} MiB')
    if c := s.get('comparison'):
        failed = [key for key, ok in c['identical'].items() if not ok]
        lines += ['', f"## 对照运行 · {c['reference']['run_id']}", '',
                  '全部数值记录相同。' if c['passed'] else f"未通过，差异项为 {', '.join(failed)}。"]
        for key, difference in c['max_abs_difference'].items():
            lines.append(f"- 末态 {key} 最大绝对差 {difference if difference is not None else '形状不同'}")
    lines += ['', '## 已提交块', '', '| 作业 | 进程 | 接受步区间 | 终点时间 | 计算秒 | 写盘秒 |',
              '| --- | --- | --- | --- | --- | --- |']
    for b in s['blocks']:
        lines.append(f"| {b['job_id']} | {b['session']} | {b['start_step']+1}–{b['end_step']} | "
                     f"{b['end_time']:.12g} | {b['compute_seconds']:.3f} | {b['write_seconds']:.3f} |")
    lines += ['', '## 核验依据', '',
              f"要求接受 {s['parameters']['expected_steps']} 步，"
              f"{'要求' if s['parameters']['require_rejection'] else '未要求'}首次试步被拒绝。",
              f"分析脚本 `{s['analysis_path']}` 的 SHA256 为 `{s['analysis_sha256']}`。",
              '各块相对路径、运行记录与检查点的 SHA256 见 [summary.json](summary.json)。']
    return '\n'.join(lines) + '\n'


def _report(args: argparse.Namespace) -> tuple[Path, list[str]]:
    """Preserve a comparison failure as evidence, but never publish invalid input."""
    run = _read(args.run_id, args.expected_steps, args.require_rejection)
    summary = run.summary
    failed: list[str] = []
    if args.compare_with is not None:
        _check(args.compare_with != args.run_id, '必须指定不同的对照运行')
        reference = _read(args.compare_with, args.expected_steps, args.require_rejection)
        comparison = _compare(run, reference)
        summary['comparison'] = comparison
        failed = [name for name, same in comparison['identical'].items() if not same]
    # Identify this report script independently of either producing job.
    summary.update(status='failed' if failed else 'complete', parameters=vars(args),
                   analysis_path='tools/mac_restart_report.py', analysis_sha256=digest(Path(__file__)))
    metadata = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    markdown = _markdown(summary)
    directory = Path('reports/mac_restart') / args.run_id / uuid4().hex
    directory.mkdir(parents=True)
    (directory / 'summary.md').write_text(markdown, encoding='utf-8')
    (directory / 'summary.json').write_text(metadata, encoding='utf-8')
    return directory, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--compare-with')
    parser.add_argument('--expected-steps', required=True, type=int)
    parser.add_argument('--require-rejection', action='store_true')
    args = parser.parse_args()
    try:
        directory, failed = _report(args)
        print(directory)
        _check(not failed, f"对照未通过，差异项为 {', '.join(failed)}")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
