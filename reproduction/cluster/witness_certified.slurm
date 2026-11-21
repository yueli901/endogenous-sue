#!/bin/bash
# The account to charge is read by sbatch from SBATCH_ACCOUNT, or given as `sbatch -A <account>`.
#SBATCH -p icelake
#SBATCH -t 01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH -J es-witness-cert
#SBATCH -o logs/witness_certified_%j.out
#SBATCH -e logs/witness_certified_%j.err
set -euo pipefail

# The five-node witness, certified. One job, one core: every candidate support of the subset
# enumeration at each dispersion of config.WITNESS_DISPERSIONS, solved by Newton's method in
# config.WITNESS_DIGITS digits, its residual, potentials and gaps evaluated in interval arithmetic.
# A minute or so of arithmetic in pure Python; the hour is headroom.

cd "${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" || {
    echo "cannot enter ${ENDOGENOUS_SUE_ROOT:-$SLURM_SUBMIT_DIR}" >&2; exit 1; }

echo "== inputs =="
echo "  cwd $(pwd)"
for required in reproduction/cluster/env.sh reproduction/exhibits/witness_certified.py src; do
    [ -e "$required" ] || { echo "  MISSING $required" >&2; exit 1; }
    echo "  ok $required"
done
source reproduction/cluster/env.sh
python -c "import numpy, scipy; print('  ok python', numpy.__version__, scipy.__version__)" || exit 1
python -c "import mpmath; print('  ok mpmath', mpmath.__version__)" || {
    echo "  MISSING mpmath: python -m pip install 'mpmath>=1.2'" >&2; exit 1; }

echo "host $(hostname)  cores $SLURM_CPUS_PER_TASK"
echo "started $(date -u +%FT%TZ)"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

set +e
python -u reproduction/exhibits/witness_certified.py --out results/reproduce/witness_certified.jsonl
status=$?
echo "finished $(date -u +%FT%TZ)  elapsed ${SECONDS}s  exit $status"

sleep 20
sacct -j "$SLURM_JOB_ID" --units=G \
    --format=JobID%20,AllocCPUS%9,ReqMem%9,MaxRSS%10,Elapsed%12,State%15
exit $status
