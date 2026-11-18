#!/bin/bash
# The account to charge is not written here: #SBATCH directives are read before any shell runs,
# so a variable would never expand. Export SBATCH_ACCOUNT before submitting -- sbatch reads it
# natively -- or pass `sbatch -A <account> ...` on the command line.
#SBATCH -p cclake
#SBATCH -t 00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -J es-tests
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail

# The pre-flight of a sweep: the shipped tree's test suite and the cell declarations, run on a compute
# node in the environment the sweep will use. Submit the sweep's jobs with --dependency=afterok on this
# one, so nothing runs on a tree whose tests fail. The login node is not used for it: its Python imports
# from the shared filesystem take minutes, and compute there is stopped by the site's watchdog.

cd "${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" || {
    echo "cannot enter ${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" >&2; exit 1; }

echo "== inputs =="
echo "  cwd $(pwd)"
for required in reproduction/cluster/env.sh reproduction src tests/run_tests.py; do
    [ -e "$required" ] || { echo "  MISSING $required" >&2; exit 1; }
    echo "  ok $required"
done
source reproduction/cluster/env.sh
[ -d "$ENDOGENOUS_SUE_DATA" ] || { echo "  MISSING data at $ENDOGENOUS_SUE_DATA" >&2; exit 1; }
echo "  ok data $(ls "$ENDOGENOUS_SUE_DATA" | wc -l) network directories"
python -c "import sys, numpy, scipy, numba, networkx; print('  ok python', sys.version.split()[0], \
'numpy', numpy.__version__, 'scipy', scipy.__version__, 'numba', numba.__version__, \
'networkx', networkx.__version__)"
python -c "import endogenous_sue; print('  package from', endogenous_sue.__file__)"
echo "host $(hostname)  cores $SLURM_CPUS_PER_TASK  started $(date -u +%FT%TZ)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u reproduction/tools/cells.py --list
set +e
python -u tests/run_tests.py
status=$?
echo "finished $(date -u +%FT%TZ)  elapsed ${SECONDS}s  exit $status"
exit $status
