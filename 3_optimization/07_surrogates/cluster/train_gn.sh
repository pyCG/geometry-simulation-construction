#!/usr/bin/zsh
### Graph network (L2) and U-Net (L3) on one H100 of CLAIX-2023 (c23g), on the cached records of a wbpipe run.
### Submit from this folder:   cd <repo>/3_optimization/07_surrogates/cluster && sbatch train_gn.sh          (other run:  sbatch --export=ALL,RUN=<run> train_gn.sh)
### Three trainings of the same data, so the two graph networks and the precision are compared on the same GPU:
###     outputs/h100_own        own GraphNet (global latent), float32
###     outputs/h100_nemo       NVIDIA PhysicsNeMo MeshGraphNet, float32
###     outputs/h100_nemo_amp   NVIDIA PhysicsNeMo MeshGraphNet, bfloat16 forward pass
### Each folder holds gn.pt, unet.pt, metrics.json (device, seconds per epoch, peak GPU memory, errors), curves.png, fields.png.
#SBATCH --job-name=mlsurr_gn
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:30:00
#SBATCH --output=train_gn_%j.txt
##SBATCH --account=<project-id>      # without it the personal default quota is used (10 GPU-h)

RUN=${RUN:-pilot_m7}
EPOCHS=${EPOCHS:-100}
source "$HOME/miniforge3/bin/activate" mlsurr
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/.."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python scripts/run_smoke.py --run $RUN --gn-epochs $EPOCHS --out h100_own
python scripts/run_smoke.py --run $RUN --gn-epochs $EPOCHS --gn-backend physicsnemo --out h100_nemo
python scripts/run_smoke.py --run $RUN --gn-epochs $EPOCHS --gn-backend physicsnemo --amp --out h100_nemo_amp

python - <<'PY'
import json
from pathlib import Path
print("\nbackend / precision      device                                   s per epoch   peak GPU memory   test F_max err   test curve err")
for name in ("h100_own", "h100_nemo", "h100_nemo_amp"):
    f = Path("outputs") / name / "metrics.json"
    if not f.exists():
        print(f"{name:24s} no metrics.json: this training did not finish"); continue
    m = json.loads(f.read_text()); g = m["training"]["gn"]; t = m["summary"]["test"]["gn"]
    mem = "-" if g.get("peak_memory_gb") is None else "%.2f GB" % g["peak_memory_gb"]
    print(f"{name:24s} {g['device'][:40]:40s} {g['seconds_per_epoch']:10.3f} s {mem:>15s} {100 * t['F_max_mape']:14.1f} % {100 * t['curve_err']:14.1f} %")
PY
