# Cluster scripts

The Slurm scripts the long exhibits ran with. Every exhibit in `../exhibits/` also runs on its own, without
a scheduler.

## What a site supplies

| thing | how to set it |
|---|---|
| the account to charge | export `SBATCH_ACCOUNT` before submitting, or pass `sbatch -A` |
| the scratch path | export `HPCWORK`, from which `env.sh` derives the data and checkpoint paths |
| the Python | `env.sh` activates `ENDOGENOUS_SUE_ENV_PREFIX` or the conda environment `ENDOGENOUS_SUE_ENV` (default `endogenous-sue`), or a module and a virtualenv |
| the partition and wall | `#SBATCH -p` and `-t` in each script |

## The scripts

`exhibit.slurm` runs one declared cell per array task for any exhibit, named by `EXHIBIT`, with the array
range given on the command line. `TIME_BUDGET` (seconds) makes the exhibit checkpoint and stop before the
wall, `CELL_SECONDS` gives each cell its own budget, and `EXTRA_ARGS` passes anything else through.
`single.slurm` runs one exhibit over all its cells in one task, for the exhibits whose cells take seconds.
`certificate_sweep.slurm`, `convergence.slurm`, `witness.slurm` and `witness_certified.slurm` run those
exhibits, `tests.slurm` runs the test suite on a compute node, and `resubmit.sh` chains rounds of an array
across the wall-clock limit.

`../tools/cells.py` resolves an array index to a cell against the declarations in `endogenous_sue.config`,
so no job script names a network.
