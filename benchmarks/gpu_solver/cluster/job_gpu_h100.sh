#!/bin/bash
### One NVIDIA H100 for the GPU path of the solver (05_nonlinear_solver/fesolver). The commands come in $STEPS, a file of bash
### lines written by ../combos.py steps (one wbpipe record run per combination):
###   python combos.py steps --list first --gpu H100 --out steps.sh
###   sbatch --export=ALL,STEPS=$PWD/steps.sh job_gpu_h100.sh
### Site details (partition, account, module names, paths) are placeholders: set them for your cluster.
#SBATCH --job-name=fe_gpu
#SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=fe_gpu_%j.txt
##SBATCH --account=<project-id>

module load CUDA/12.9.1          # the runs of this folder used CUDA 12.9.1
export PY=<python-env>/bin/python
export ROOT=<checkout>                                   # this repository
export PYTHONPATH=$ROOT/2_simulation/05_nonlinear_solver:$ROOT/1_geometry/01_differentiable_geometry
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$SLURM_JOB_ID
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $ROOT/2_simulation/05_nonlinear_solver
START=$(date +%s)
echo "$SLURM_CPUS_PER_TASK cores, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
source $STEPS
S=$(( $(date +%s) - START ))
echo "done $(date), job run time $((S / 3600))h$(( (S % 3600) / 60 ))m$((S % 60))s"
