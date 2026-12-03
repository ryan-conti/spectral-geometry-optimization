#!/bin/bash
#SBATCH --job-name=spectral-b3
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=solver.%j.out
#SBATCH --error=solver.%j.err

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

ENV=/share/extremal/rjconti/spectral-env
cd /share/extremal/rjconti/spectral-geometry-optimization

"$ENV/bin/jupyter" nbconvert --to notebook --execute --inplace solver.ipynb \
    --ExecutePreprocessor.timeout=-1