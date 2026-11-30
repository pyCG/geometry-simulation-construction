#!/bin/bash
### The MDO's single-module runs (the MDO scripts of stage 08, mdo_fe_check.py) to a Slurm cluster and back. Own tree ~/$REMOTE on the
### cluster, so other trees there stay untouched. HOST (an ~/.ssh/config alias) and REMOTE are placeholders: set them for your cluster.
###   bash platform/14_workflow_orchestration/cluster/mdo_sync.sh up   [ROUND=0]   (from the repository root) the code, the M7 fit caches and the cases of the round
###   bash platform/14_workflow_orchestration/cluster/mdo_sync.sh down [ROUND=0]   the finished runs flat into the solver's simulations/ (the
###                                                              WB-Workflow results page reads only there), without _results.json/_explorer.html
set -e
PHD=$(cd "$(dirname "$0")/../../.." && pwd)                       # the repository root
H=${HOST:-cluster-login}
ROUND=${ROUND:-0}
REMOTE=${REMOTE:-wbpipe_mdo}
DST=$H:$REMOTE
GEO=1_geometry/01_differentiable_geometry
ASM=1_geometry/02_assembly_design
SOL=2_simulation/05_nonlinear_solver
WF=platform/14_workflow_orchestration
R=3_optimization/08_design_optimization/output/MDO_FE/MDO_$ROUND
EX=(--exclude __pycache__ --exclude '*.pyc' --exclude .ipynb_checkpoints)
if [ "$1" = "up" ]; then
  ssh $H "mkdir -p $REMOTE/$SOL/outputs $REMOTE/$GEO $REMOTE/$ASM $REMOTE/$WF/cluster $REMOTE/$R/runs"
  rsync -az "${EX[@]}" $PHD/$GEO/{waterbomb,WB1.0,WB2.0,inputs,presets,pyproject.toml} $DST/$GEO/
  rsync -az "${EX[@]}" $PHD/$ASM/scripts $DST/$ASM/
  rsync -az "${EX[@]}" $PHD/$WF/{wbpipe,config} $DST/$WF/
  rsync -az $PHD/$WF/cluster/mdo_record.sh $DST/$WF/cluster/
  rsync -az "${EX[@]}" $PHD/$SOL/{fesolver,cases} $DST/$SOL/
  rsync -az "${EX[@]}" --include '*.py' --include '*.json' --exclude '*' $PHD/$SOL/outputs/ $DST/$SOL/outputs/   # module_calibration + the M7 fit caches
  rsync -az --delete $PHD/$R/cases $DST/$R/                       # --delete: a case removed here (failed setup) is not run there
  ssh $H "cd $REMOTE && ls $R/cases/*.json | grep -vc _bars; md5sum $SOL/fesolver/nlrun.py $WF/wbpipe/solver.py | cut -c1-8"
elif [ "$1" = "down" ]; then
  rsync -az --exclude '*_results.json' --exclude '*_explorer.html' --exclude 'log.txt' --exclude 'done.txt' \
        --include '*/' --include 'MDO_*' --exclude '*' $H:$REMOTE/$R/runs/ $PHD/$R/runs/
  find $PHD/$R/runs -maxdepth 2 -name 'MDO_*' -type f -exec ln -f {} $PHD/$SOL/simulations/ \;   # flat (hard links, no second copy): the page globs simulations/*_nl_meta.json
  rsync -az --include '*/' --include 'log.txt' --include 'done.txt' --exclude '*' $H:$REMOTE/$R/runs/ $PHD/$R/logs/
  rsync -az "$H:$REMOTE/$SOL/outputs/material_equivalence.json" $PHD/$R/logs/material_equivalence_cluster.json 2>/dev/null || true
  echo "runs with a meta: $(ls $PHD/$SOL/simulations/MDO_${ROUND}_*_nl_meta.json 2>/dev/null | wc -l)"
else
  echo "usage: mdo_sync.sh up|down"; exit 1
fi
