#!/bin/bash
### Multi-GPU PCG with NCCL (gpufem/benchmarks/bench_multigpu.py) on up to 4 H100 of one node: strong scaling at 128^3 and
### 160^3 Hex8 cells, weak scaling at 96^3 cells per GPU, on 1, 2, 4 GPUs -> results/m3_multigpu.csv.
###   sbatch job_multigpu_h100.sh
###   sbatch --export=ALL,SMOKE=1 --gres=gpu:2 -t 00:20:00 job_multigpu_h100.sh
### Site details (partition, account, module names, paths) are placeholders: set them for your cluster.
#SBATCH --job-name=mgpu
#SBATCH --partition=<gpu-partition>
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --mem=480G
#SBATCH --time=03:00:00
#SBATCH --output=mgpu_%j.txt
##SBATCH --account=<project-id>

set -e
module load CUDA/12.9.1
ROOT=<checkout>/2_simulation/06_gpu_numerical_algorithms/gpufem
PY=<python-env>/bin/python
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONPATH=$ROOT/src
export TMPDIR=/dev/shm/mgpu_$SLURM_JOB_ID                 # rank files in memory, removed at the end
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT
START=$(date +%s)
echo "node <node>, job $SLURM_JOB_ID"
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
