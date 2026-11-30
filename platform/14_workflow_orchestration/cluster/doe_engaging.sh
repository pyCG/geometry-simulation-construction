#!/bin/bash
### The FE DoE of the module surrogate on one CPU node of MIT ORCD Engaging (wbpipe.doe_fe), e.g. the linear DoE:
###   sbatch --export=ALL,LAW=elastic doe_engaging.sh                 (all 251 rows)
###   sbatch --export=ALL,LAW=elastic,LIMIT=1,SETS=reference -c 8 --mem=16G -t 00:15:00 doe_engaging.sh   (one-design check)
### The geometry DoE without self-weight (wbpipe.doe_geo: a, b, gamma, h, e_x, e_y, n_L; runs/surrogate/doe_geo.csv):
###   sbatch --export=ALL,LAW=elastic,DOE=geo doe_engaging.sh
### On one GPU (the tangents factorised by cuDSS, fesolver/gpu_linsolve.py; the processes share the GPU):
###   sbatch --export=ALL,LAW=elastic,LINSOLVE=cudss -p mit_normal_gpu --gres=gpu:b200:1 -c 16 --mem=120G doe_engaging.sh
### Code and inputs in ~/orcd/pool/PhD (rsync from the Mac), the Python environment ~/orcd/pool/envs/wbpipe (make_wbpipe.sh).
### Results: ~/orcd/pool/PhD/14_Production/runs/surrogate/fe_<law>/results, one JSON per design; a stopped job goes on where it was.
#SBATCH --job-name=doe
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=doe_%j.txt

LAW=${LAW:-elastic}
SETS=${SETS:-reference,screening,validation,fill,test,noise}
LIMIT=${LIMIT:-0}
DOE=${DOE:-main}                                                  # main: runs/surrogate/doe.csv; geo: the geometry DoE without self-weight
LINSOLVE=${LINSOLVE:-direct}                                      # direct: CHOLMOD on the CPU; cudss: cuDSS on the GPU
export FE_LINSOLVE=$LINSOLVE
THREADS=2
PROCESSES=$(( SLURM_CPUS_PER_TASK / THREADS ))
export OMP_NUM_THREADS=$THREADS                                           # cuDSS analysis threads per process (mtlayer)
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$SLURM_JOB_ID          # each worker compiles once into the node's own disk
cd $HOME/orcd/pool/PhD/14_Production
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores: $PROCESSES processes x $THREADS threads, law $LAW, sets $SETS, limit $LIMIT, linear solves $LINSOLVE"
[ "$LINSOLVE" = direct ] || nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
EXTRA=""
[ "$DOE" = geo ] && EXTRA="--doe-csv runs/surrogate/doe_geo.csv --stage runs/surrogate/fe_elastic_geo --no-self-weight"
echo "doe $DOE $EXTRA"
$HOME/orcd/pool/envs/wbpipe/bin/python -m wbpipe doe --law $LAW --sets $SETS --processes $PROCESSES --threads $THREADS --limit $LIMIT $EXTRA
