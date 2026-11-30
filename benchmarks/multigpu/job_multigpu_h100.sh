#!/bin/bash
### Multi-GPU PCG with NCCL (benchmarks/bench_multigpu.py) on up to 4 H100 of one node. mit_preemptable allows
### 4 GPUs per user (the job can be preempted; it then has to be resubmitted).
###   sbatch multigpu_engaging.sh                                   (strong 128, 160; weak 96 per GPU; 1, 2, 4 GPUs)
###   sbatch --export=ALL,SMOKE=1 --gres=gpu:2 -t 00:20:00 multigpu_engaging.sh
#SBATCH --job-name=mgpu
#SBATCH --partition=c23g
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=mgpu_%j.txt

set -e
module load CUDA/12.9.1
ROOT=$HOME/15_GPU_FEM
PY=$HPCWORK/envs/gpufe/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=$ROOT/src
export TMPDIR=/dev/shm/mgpu_$SLURM_JOB_ID                 # rank files in memory, removed at the end
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT
START=$(date +%s)
echo "node $(hostname), job $SLURM_JOB_ID, partition $SLURM_JOB_PARTITION"
nvidia-smi --query-gpu=index,name --format=csv,noheader
nvidia-smi topo -m
df -h /dev/shm | tail -1
cd $ROOT/benchmarks
if [ "${SMOKE:-0}" = "1" ]; then
    $PY bench_multigpu.py --gpus 1 2 --strong 32 --weak 24 --suffix _smoke
else
    $PY bench_multigpu.py --gpus 1 2 4
fi
echo "job run time $(( ($(date +%s) - START) / 60 )) min $(( ($(date +%s) - START) % 60 )) s"
