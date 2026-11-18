#!/bin/bash
# The account to charge is not written here: #SBATCH directives are read before any shell runs,
# so a variable would never expand. Export SBATCH_ACCOUNT before submitting -- sbatch reads it
# natively -- or pass `sbatch -A <account> ...` on the command line.
#SBATCH -p cclake
#SBATCH -t 04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -J es-single
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail

# One task that runs an exhibit over every cell it declares, for the exhibits whose cells take seconds
# each and would waste a job array: the free-flow screen, the inventory, the witness, the regime table.
#
#   EXHIBIT=screen sbatch -J es-screen reproduction/cluster/single.slurm
#   EXHIBIT=regimes sbatch -J es-regimes -t 08:00:00 reproduction/cluster/single.slurm
#
# The exhibit resumes: a cell already in the sink is skipped, so resubmitting continues. OUT overrides
# the sink, which is how one exhibit runs as several concurrent tasks without two writers on one file:
#
#   EXHIBIT=regimes OUT=results/reproduce/regimes/<network>.jsonl EXTRA_ARGS="--networks <network>" \
#       sbatch -J es-regimes reproduction/cluster/single.slurm
#
# with <network> resolved from reproduction/tools/cells.py, never typed.

cd "${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" || {
    echo "cannot enter ${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" >&2; exit 1; }

EXHIBIT=${EXHIBIT:?set EXHIBIT to the exhibit this task runs}

echo "== inputs =="
echo "  cwd $(pwd)  exhibit $EXHIBIT"
for required in reproduction/cluster/env.sh reproduction src "reproduction/exhibits/${EXHIBIT}.py"; do
    [ -e "$required" ] || { echo "  MISSING $required" >&2; exit 1; }
    echo "  ok $required"
done
source reproduction/cluster/env.sh
[ -d "$ENDOGENOUS_SUE_DATA" ] || { echo "  MISSING data at $ENDOGENOUS_SUE_DATA" >&2; exit 1; }
echo "  ok data $(ls "$ENDOGENOUS_SUE_DATA" | wc -l) network directories"
python -c "import numpy, scipy; print('  ok python', numpy.__version__, scipy.__version__)" || exit 1
python -c "import numba; print('  ok numba', numba.__version__)" \
    || echo "  WARNING: no numba, the compiled kernels degrade to Python and every time below is wrong"
echo "  declared cells: $(python reproduction/tools/cells.py "$EXHIBIT" --count 2>/dev/null || echo 'own grid')"
echo "host $(hostname)  cores $SLURM_CPUS_PER_TASK  started $(date -u +%FT%TZ)"

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

set +e
python -u "reproduction/exhibits/${EXHIBIT}.py" \
    --out "${OUT:-results/reproduce/${EXHIBIT}.jsonl}" \
    --checkpoint-dir "$HPCWORK/checkpoints" \
    ${EXTRA_ARGS:-}
status=$?
echo "finished $(date -u +%FT%TZ)  elapsed ${SECONDS}s  exit $status"

sleep 20
echo "== resources used =="
sacct -j "$SLURM_JOB_ID" --units=G \
    --format=JobID%20,Partition%10,AllocCPUS%9,ReqMem%9,MaxRSS%10,MaxVMSize%10,Elapsed%12,State%15
exit $status
