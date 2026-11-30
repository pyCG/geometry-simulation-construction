#!/bin/bash
### The MDO's single-module runs (12_MDO/scripts/mdo_fe_check.py) to MIT Engaging and back. Own tree ~/orcd/pool/PhD_mdo, so the trees of
### the other sessions (~/orcd/pool/PhD, ~/gpu_fe/PhD_pu) stay untouched; the Python environment ~/orcd/pool/envs/wbpipe.
###   bash 14_Production/cluster/mdo_sync.sh up   [ROUND=0]      (from PhD/) the code, the M7 fit caches and the cases of the round
###   bash 14_Production/cluster/mdo_sync.sh down [ROUND=0]      the finished runs flat into 10_Modeling/simulations (the WB-Workflow
###                                                              results page reads only there), without _results.json/_explorer.html
set -e
PHD=$(cd "$(dirname "$0")/../.." && pwd)
H=${HOST:-engaging}
ROUND=${ROUND:-0}
DST=$H:orcd/pool/PhD_mdo
R=12_MDO/output/MDO_FE/MDO_$ROUND
EX=(--exclude __pycache__ --exclude '*.pyc' --exclude .ipynb_checkpoints)
if [ "$1" = "up" ]; then
  ssh $H "mkdir -p orcd/pool/PhD_mdo/10_Modeling/outputs orcd/pool/PhD_mdo/01_Symmetric_Waterbomb orcd/pool/PhD_mdo/14_Production/cluster orcd/pool/PhD_mdo/$R/runs"
  rsync -az "${EX[@]}" $PHD/01_Symmetric_Waterbomb/{waterbomb,scripts,WB1.0,WB2.0,inputs,presets,pyproject.toml} $DST/01_Symmetric_Waterbomb/
  rsync -az "${EX[@]}" $PHD/14_Production/{wbpipe,config} $DST/14_Production/
  rsync -az $PHD/14_Production/cluster/mdo_record_engaging.sh $DST/14_Production/cluster/
  rsync -az "${EX[@]}" $PHD/10_Modeling/{fesolver,cases} $DST/10_Modeling/
  rsync -az "${EX[@]}" --include '*.py' --include '*.json' --exclude '*' $PHD/10_Modeling/outputs/ $DST/10_Modeling/outputs/   # module_calibration + the M7 fit caches
  rsync -az --delete $PHD/$R/cases $DST/$R/                       # --delete: a case removed here (failed setup) is not run there
  ssh $H "cd orcd/pool/PhD_mdo && ls $R/cases/*.json | grep -vc _bars; md5sum 10_Modeling/fesolver/nlrun.py 14_Production/wbpipe/solver.py | cut -c1-8"
elif [ "$1" = "down" ]; then
  rsync -az --exclude '*_results.json' --exclude '*_explorer.html' --exclude 'log.txt' --exclude 'done.txt' \
        --include '*/' --include 'MDO_*' --exclude '*' $H:orcd/pool/PhD_mdo/$R/runs/ $PHD/$R/runs/
  find $PHD/$R/runs -maxdepth 2 -name 'MDO_*' -type f -exec ln -f {} $PHD/10_Modeling/simulations/ \;   # flat (hard links, no second copy): the page globs simulations/*_nl_meta.json
  rsync -az --include '*/' --include 'log.txt' --include 'done.txt' --exclude '*' $H:orcd/pool/PhD_mdo/$R/runs/ $PHD/$R/logs/
  rsync -az "$H:orcd/pool/PhD_mdo/10_Modeling/outputs/material_equivalence.json" $PHD/$R/logs/material_equivalence_engaging.json 2>/dev/null || true
  echo "runs with a meta: $(ls $PHD/10_Modeling/simulations/MDO_${ROUND}_*_nl_meta.json 2>/dev/null | wc -l)"
else
  echo "usage: mdo_sync.sh up|down"; exit 1
fi
