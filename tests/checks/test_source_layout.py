"""Changing only CUDA code must not invalidate a CPU checkpoint."""
from pathlib import Path

from run_support import source


def test_benchmark_inventory_tracks_implementation_not_import_aliases(monkeypatch):
    monkeypatch.setattr(source, '_cuda_environment', lambda: {})
    entry = source.PROJECT/'tools/benchmark_solenoidal.py'
    cpu = set(source.benchmark_provenance(entry, cuda=False)['source_files'])
    gpu = set(source.benchmark_provenance(entry, cuda=True)['source_files'])
    assert {'solver/cuda/graph.py', 'solver/spectral/cuda/model.py'} <= gpu - cpu
    assert not any(name.startswith('solver_gpu/') for name in gpu)
    assert cpu == {name for name in gpu if not source.is_cuda_source(name)}


def test_device_files_only_affect_device_inventory(tmp_path: Path) -> None:
    cpu = ['solver/mac/model.py', 'run_support/source.py', *source.ENVIRONMENT_FILES]
    gpu = ['solver/cuda/graph.py', 'solver/mac/cuda/model.py']
    for name in cpu + gpu:
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('before')

    def fingerprint(cuda: bool) -> str:
        files = source._collect_files(tmp_path, ('solver',), cuda=cuda)
        return source.source_fingerprint({p.relative_to(tmp_path).as_posix(): source.digest(p) for p in files})

    for inventory in (source.source_files(root=tmp_path), source.legacy_source_files(tmp_path)):
        assert set(inventory) == {tmp_path/name for name in cpu}
    initial = fingerprint(False)
    for name in gpu:
        before = fingerprint(True)
        (tmp_path/name).write_text('after')
        assert fingerprint(False) == initial and fingerprint(True) != before
    (tmp_path/cpu[0]).write_text('after')
    assert fingerprint(False) != initial
