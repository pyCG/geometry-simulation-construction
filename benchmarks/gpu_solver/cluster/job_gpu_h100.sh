#!/usr/bin/zsh
### One H100 of RWTH CLAIX-2023 for the GPU work of fesolver: the CLAIX twin of gpu_engaging.sh (same steps files, same paths through
### the links of 15_GPU_FEM/cluster/claix_setup.sh). The commands come in $STEPS (a file of bash lines):
###   sbatch --export=ALL,STEPS=$HOME/gpu_fe/steps_nl_h100.sh gpu_claix.sh
#SBATCH --job-name=fe_gpu
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=fe_gpu_%j.txt
##SBATCH --account=<project-id>      # without it the personal default quota is used (10 GPU-h per month)

module load CUDA/12.9.1          # sm_100 needs CUDA >= 12.8; the default CUDA/12.6.3 is too old
export PY=$HPCWORK/envs/gpufe/bin/python
export ROOT=$HOME/gpu_fe/PhD
export PYTHONPATH=$ROOT/10_Modeling:$ROOT/01_Symmetric_Waterbomb
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$SLURM_JOB_ID
export SYS=$HOME/gpu_fe/systems RES=$HOME/gpu_fe/results
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $RES
cd $ROOT/10_Modeling
START=$(date +%s)
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
source $STEPS
S=$(( $(date +%s) - START ))
echo "done $(date), job run time $((S / 3600))h$(( (S % 3600) / 60 ))m$((S % 60))s"
