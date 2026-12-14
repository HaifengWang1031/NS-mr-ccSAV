"""Check direct imports even inside CUDA code paths unavailable on CPU CI."""
import ast
from pathlib import Path

import pytest


PROJECT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('package', ['solver', 'solver_gpu'])
def test_numerics_do_not_own_run_storage_reports_or_experiment_commands(package):
    forbidden = {'experiments', 'tools', 'tests', 'postprocess', 'run_support', 'h5py'}
    if package == 'solver':
        forbidden.update({'solver_gpu', 'cupy', 'cupyx', 'nvmath'})

    violations = []
    for path in sorted((PROJECT/package).rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                if module.partition('.')[0] in forbidden:
                    violations.append(f'{path.relative_to(PROJECT)}:{node.lineno} imports {module}')
                if package == 'solver_gpu' and module == 'solver.schemes.sdirk3_mrsav':
                    violations.append(f'{path.relative_to(PROJECT)}:{node.lineno} use schemes.device_stage')
    assert not violations, '\n'.join(violations)
