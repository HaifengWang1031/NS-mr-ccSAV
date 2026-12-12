#!/bin/bash
#SBATCH --partition=short
#SBATCH --gres=mps:25
#SBATCH --job-name=mac-restart
#SBATCH --time=00:15:00
#SBATCH --output=mac-restart-%j.log
set -euo pipefail
umask 077
if [[ $# != 2 || ! $2 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
    echo "Usage: sbatch tools/mac_restart.sbatch {verify|first|resume} RUN_ID" >&2
    exit 2
fi
id=$2
# Launch from a checkout or from a job directory next to an immutable src tree.
root=$PWD
if [[ ! -d solver ]]; then
    root=$(cd ../src && pwd)
    (cd "$root" && sha256sum -c ../source.sha256 --quiet)
    export CUPY_CACHE_DIR="$root/../cupy-cache" CUDA_CACHE_PATH="$root/../cuda-cache"
    export NUMBA_CACHE_DIR="$root/../numba-cache" MPLCONFIGDIR="$root/../mpl"
fi
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python="$root/.venv/bin/python"
echo "START $SLURM_JOB_ID $(hostname) $(date '+%Y-%m-%dT%H:%M:%S%z') $1 $id"
# Keep the launch directory for runs and reports. Each Python package can
# come from there or from the sibling src tree, exactly as in python -m.
sha256sum "$0"
"$python" - <<'PY'
from hashlib import file_digest
from importlib.util import find_spec
from pathlib import Path

for name in ('run_support.source', 'run_support.mac_checkpoint', 'tools.mac_restart', 'tools.mac_restart_report'):
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        raise SystemExit(f'Missing MAC restart module: {name}')
    path = Path(spec.origin)
    with path.open('rb') as stream:
        print(file_digest(stream, 'sha256').hexdigest(), path, sep='  ')
PY
advance() {
    "$python" -u -m tools.mac_restart --device cuda --run-id "$1" --size "$2" \
        --stop-after "$3" --checkpoint-every "$4" "${@:5}"
}
report() {
    "$python" -m tools.mac_restart_report --run-id "$1" --expected-steps "$2" "${@:3}"
}
case "$1" in
    verify)
        advance "$id-full" 512 24 24
        advance "$id-split" 512 12 12
        advance "$id-split" 512 24 12 --resume
        report "$id-split" 24 --compare-with "$id-full" --require-rejection
        ;;
    first)
        advance "$id" 4096 500 250
        report "$id" 500
        ;;
    resume)
        advance "$id" 4096 1000 250 --resume
        report "$id" 1000
        ;;
    *) echo "Invalid phase $1" >&2; exit 2 ;;
esac
echo "COMPLETE $(date '+%Y-%m-%dT%H:%M:%S%z')"
