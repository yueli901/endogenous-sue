# The one place the environment is named. Sourced by every job script, from the checkout's root.
# Set HPCWORK before submitting, or in your shell profile. It is the only site-specific path.
HPCWORK=${HPCWORK:?set HPCWORK to the scratch directory holding the data and checkpoints}
export HPCWORK

# sbatch reads SBATCH_ACCOUNT from the submitting environment. It is needed when the job is
# submitted, not when it runs, so export it in your shell before calling sbatch.
: "${SBATCH_ACCOUNT:?export SBATCH_ACCOUNT to the project account the job should charge}"
export ENDOGENOUS_SUE_DATA="${ENDOGENOUS_SUE_DATA:-$HPCWORK/data/TransportationNetworks}"

# The Python environment. ENDOGENOUS_SUE_ENV_PREFIX names it outright, which is needed where it lives
# outside HPCWORK, as it does when HPCWORK is a project directory inside a shared scratch area. A prefix
# holding pyvenv.cfg is a virtualenv and is activated by its own script (CSD3's environment is a
# virtualenv over the system Python, and `conda activate` refuses it). Otherwise conda, under the home
# directory or the scratch directory, by prefix or by name; and with no conda, a module plus a
# virtualenv beside the checkout. Activation scripts read unset variables, so nounset is lifted around
# them and restored after.
ENV_NAME=${ENDOGENOUS_SUE_ENV:-myenv}
PREFIX=${ENDOGENOUS_SUE_ENV_PREFIX:-}
CONDA_BASE=""
for base in "${ENDOGENOUS_SUE_CONDA:-}" "$HOME/miniconda3" "$HPCWORK/miniconda3"; do
    if [ -n "$base" ] && [ -f "$base/etc/profile.d/conda.sh" ]; then CONDA_BASE=$base; break; fi
done
set +u
if [ -n "$PREFIX" ] && [ -f "$PREFIX/pyvenv.cfg" ]; then
    source "$PREFIX/bin/activate"
elif [ -n "$CONDA_BASE" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "${PREFIX:-$ENV_NAME}" 2>/dev/null \
        || conda activate "$ENV_NAME" 2>/dev/null || conda activate "$HPCWORK/envs/$ENV_NAME"
else
    module load "${ENDOGENOUS_SUE_PYTHON_MODULE:-python/3.9.12/gcc/pdcqf4o5}"
    source "$HPCWORK/venv/bin/activate"
fi
set -u
echo "  python $(command -v python)"

# The shipped tree, not whatever an earlier editable install of the package points at. The exhibits put
# the checkout on sys.path themselves, but one-line python calls in the job scripts do not, and a stale
# install imported in their place answers with an older declaration.
export PYTHONPATH="$(pwd)/src:$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p logs "$HPCWORK/checkpoints" results/reproduce
