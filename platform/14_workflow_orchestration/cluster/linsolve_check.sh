#!/bin/bash
### One DoE design (the reference, WB2.0) of the linear DoE (law elastic) twice on one H100 node of a Slurm cluster: the tangents factorised
### by CHOLMOD on the CPU (FE_LINSOLVE=direct, the reference) and by cuDSS on the GPU (FE_LINSOLVE=cudss, NVIDIA plan G1).
###   sbatch linsolve_check.sh
#SBATCH --job-name=lin_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=lin_check_%j.txt

export OMP_NUM_THREADS=2                                            # cuDSS analysis threads per process (mtlayer)
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$SLURM_JOB_ID
TREE=${TREE:-$HOME/geometry-simulation-construction}
cd $TREE/platform/14_workflow_orchestration
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
for LS in direct cudss direct cudss; do                 # twice each: the first pass also compiles the numba cache
  FE_LINSOLVE=$LS ${PY:-python} - <<PY
import json, os, time, pandas as pd
from functools import partial
from wbpipe import doe_fe
from wbpipe.solver import run_design
s = doe_fe.solver_settings(1, "elastic")
row = pd.read_csv("runs/surrogate/doe.csv").query("set == 'reference'").iloc[0].to_dict()
row = {k: v for k, v in row.items() if pd.notna(v)}
work = os.path.expandvars("\$TMPDIR/lin_$LS"); os.makedirs(work, exist_ok=True)
r = run_design(doe_fe._Row(row["uid"]), s, work, 2, None, partial(doe_fe.doe_case, row))
keys = ("ok", "k_kN_mm", "F_cr_kN", "F_ru_kN", "w_ru_mm", "F_kN", "w_mm", "steps_run", "broken_end", "seconds", "linsolve", "error")
print("$LS", json.dumps({k: r.get(k) for k in keys}))
PY
done
