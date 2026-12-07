#!/bin/bash
#SBATCH --job-name=spectral-optimization
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=solver.%j.out
#SBATCH --error=solver.%j.err

set -euo pipefail

# Keep BLAS thread pools small so parallel worker processes do not
# oversubscribe the allocated CPUs (workers x threads <= cpus-per-task).
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

ENV=/share/extremal/rjconti/spectral-env
PYTHON="$ENV/bin/python"
cd /share/extremal/rjconti/spectral-geometry-optimization

# Use the environment interpreter directly: `conda activate` fails in
# non-interactive batch shells unless `conda init` has modified the shell rc.
if [ ! -x "$PYTHON" ]; then
    echo "Python interpreter not found at $PYTHON" >&2
    exit 1
fi

# Bootstrap notebook-execution dependencies if the environment lacks them.
"$PYTHON" -c "import nbformat, ipykernel; from nbclient import NotebookClient; assert 'on_cell_executed' in NotebookClient.class_traits()" 2>/dev/null \
    || "$PYTHON" -m pip install --quiet 'nbclient>=0.10' nbformat ipykernel
"$PYTHON" -c "import spectral_geometry" 2>/dev/null \
    || "$PYTHON" -m pip install --quiet -e .

# Each reconstruction cell clears its old checkpoints once by default.
# Submit with `SPECTRAL_COLD_START=0 sbatch run_solver.sh` to resume instead.
# FRESH_START remains a compatibility alias; stage resume stays enabled.
export SPECTRAL_COLD_START="${SPECTRAL_COLD_START:-${FRESH_START:-1}}"

# Worker processes for screening and hybrid starts; the notebook reads this
# (unset or 0 keeps the library default of at most 4 workers).
export SPECTRAL_WORKERS="${SPECTRAL_WORKERS:-8}"

# Stream cell output while retaining the executed notebook on success.
"$PYTHON" -u run_notebook.py solver.ipynb