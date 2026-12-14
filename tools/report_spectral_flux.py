"""Check two explicit spectral flux runs and report matched warmed-up timings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from statistics import median
from typing import Any

import numpy as np

from run_support.source import digest, source_fingerprint

TOL = 2.e-11
DEFECT = 1.e-10
ENTRY = 'tools/benchmark_spectral_flux.py'


def _folder(root: str, name: str) -> Path:
    path = Path(root)/'spectral_flux'/name
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name) or path.resolve() != path.absolute():
        raise ValueError(f'Expected a simple ID and local directory: {name}')
    return path


def _read(name: str) -> dict[str, Any]:
    path = _folder('runs', name)/'manifest.json'
    if path.is_symlink():
        raise ValueError('Unexpected manifest link')
    meta = json.loads(path.read_text())
    config, source = meta['config'], meta['source']
    files = source['source_files']
    if (meta['format'] != 'spectral-flux-v1' or config['run_id'] != name
            or source['source_schema'] != 2 or ENTRY not in files
            or source_fingerprint(files) != source['code_sha256']):
        raise ValueError(f'Invalid source manifest for {name}')
    tags = {f'{case}-{n}' for case in config['cases'] for n in config[case.split('-')[0]+'_sizes']}
    if (not tags or tags != meta['results'].keys() or config['repeat'] < 1
            or config['steps'] < 1 or not 0 < config['dt'] < float('inf')):
        raise ValueError(f'Incomplete case inventory for {name}')
    meta['manifest_sha256'] = digest(path)
    return meta


def _data(meta: dict[str, Any], tag: str) -> dict[str, np.ndarray]:
    c, row = meta['config'], meta['results'][tag]
    if not re.fullmatch(r'(fourier|legendre)-(ns|mhd)(-lid)?-[1-9][0-9]*', tag):
        raise ValueError(f'Invalid case {tag}')
    path = _folder('runs', c['run_id'])/f'{tag}.npz'
    if path.is_symlink() or digest(path) != row['sha256']:
        raise ValueError(f'{tag} SHA256 mismatch')
    for key in ('nonlinear_ms', 'step_ms'):
        if len(row[key]) != c['repeat'] or not all(0 < t < float('inf') for t in row[key]):
            raise ValueError(f'{tag} invalid timings')
    with np.load(path, allow_pickle=False) as record:
        data = dict(record)
    steps, n = c['steps'], int(tag.split('-')[-1])
    periodic, mhd = tag.startswith('fourier'), 'mhd' in tag
    q = n if periodic else n+2
    expected = {'velocity': (2, q, q), 'lifting_work': (), 'time': (steps+1,)}
    if mhd:
        expected['magnetic'] = (2, q, q)
    if not (periodic and mhd):
        expected['pressure'] = (n, n) if periodic else (q*q,)
    required = {'initial', 'nonlinear', 'node_divergence_inf', 'node_r', 'stage_r', 'stage_residual',
                'stage_scalar_residual', 'stage_divergence_inf', 'stage_continuity_residual'}
    required.add('node_total_energy' if mhd else 'node_kinetic')
    if mhd:
        required.add('node_magnetic_divergence_inf')
    if (not required <= data.keys() or not np.any(data['nonlinear'])
            or any(data[k].shape != shape for k, shape in expected.items())
            or not np.allclose(data['time'], np.arange(steps+1)*c['dt'], rtol=1.e-11, atol=0.)):
        raise ValueError(f'{tag} invalid data or time grid')
    for k, a in data.items():
        if (not a.size or not np.isfinite(a).all()
                or (k.startswith('stage_') and a.shape != (steps, 4))
                or (k.startswith('node_') and a.shape != (steps+1,))):
            raise ValueError(f'{tag} invalid {k}')
        if k.endswith(('residual', 'divergence_inf')) and (a.min() < 0 or a.max() > DEFECT):
            raise ValueError(f'{tag} {k} exceeds {DEFECT:g}')
    return data


def compare(before: str, after: str) -> dict[str, Any]:
    a, b = _read(before), _read(after)
    sa, sb = a['source'], b['source']
    if (dict(a['config'], run_id=after) != b['config'] or a['physics'] != b['physics']
            or sa['source_files'][ENTRY] != sb['source_files'][ENTRY]
            or any(sa.get(k) != sb.get(k) for k in ('platform', 'python', 'packages', 'threads',
                                                    'fftw_version', 'cuda'))):
        raise ValueError('Unmatched configuration, benchmark or environment')
    rows = {}
    for tag, left in a['results'].items():
        right = b['results'][tag]
        x, y = _data(a, tag), _data(b, tag)
        if (left['space'] != right['space'] or x.keys() != y.keys()
                or not np.array_equal(x['time'], y['time']) or not np.array_equal(x['initial'], y['initial'])):
            raise ValueError(f'{tag} unmatched fields, nodes or initial state')
        errors = {}
        for key, old in x.items():
            new = y[key]
            if old.shape != new.shape:
                raise ValueError(f'{tag} mismatched {key} shapes')
            errors[key] = float(np.max(np.abs(old-new)))
            if not key.endswith(('residual', 'divergence_inf')) and not np.allclose(old, new, atol=TOL, rtol=TOL):
                raise ValueError(f'{tag} {key} mismatch {errors[key]:.4e}')
        row: dict[str, Any] = dict(max_abs_diff=errors)
        for key in ('nonlinear_ms', 'step_ms'):
            t0, t1 = median(left[key]), median(right[key])
            row[key] = dict(before=t0, after=t1, speedup=t0/t1)
        for label, data in [('before', x), ('after', y)]:
            row[label+'_peaks'] = {k: float(v.max()) for k, v in data.items()
                                   if k.endswith(('residual', 'divergence_inf'))}
        rows[tag] = row
    return dict(before=before, after=after, tolerance=TOL, defect_limit=DEFECT,
                manifests=[a['manifest_sha256'], b['manifest_sha256']],
                analyzer_sha256=digest(Path(__file__)), cases=rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', required=True)
    p.add_argument('--after', required=True)
    p.add_argument('--report-id', required=True)
    args = p.parse_args()
    report = compare(args.before, args.after)
    folder = _folder('reports', args.report_id)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for tag, row in report['cases'].items():
        flux, step = row['nonlinear_ms'], row['step_ms']
        print(f"{tag} flux {flux['before']:.4g} -> {flux['after']:.4g} ms ({flux['speedup']:.3f}x), "
              f"step {step['before']:.4g} -> {step['after']:.4g} ms ({step['speedup']:.3f}x), "
              f"max diff {max(row['max_abs_diff'].values()):.3g}")


if __name__ == '__main__':
    main()
