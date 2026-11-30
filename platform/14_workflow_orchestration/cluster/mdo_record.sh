#!/bin/bash
### The single modules of an MDO round (the MDO scripts of stage 08, mdo_fe_check.py build) as full WB-Workflow runs (python -m wbpipe record: skin
### fields, cracks with directions, rovings with the broken ones, the interface, the F-w curve) on one CPU node of a Slurm cluster.
### User, 27 Nov 2026: "run it on the cluster", "extract all fields cracks, rovings, failures, everything, as it I was running them on the
### WB-Workflow", "M7 Hex27", 40 mm (fallback 30 mm). The tree ~/${REMOTE:-wbpipe_mdo} (mdo_sync.sh up), runs in $R/runs/<name>/.
###   sbatch --export=ALL,ROUND=0,NAMES="n1 n2 n3",PAR=3 -t 01:00:00 mdo_record.sh     (the check job: three named cases)
###   sbatch --export=ALL,ROUND=0 mdo_record.sh                                      (the whole round; finished runs skipped)
###   sbatch -p preemptable --requeue --export=ALL,ROUND=0,SHARD=k,NSHARD=4,PAR=16 mdo_record.sh   (shard k of 4: every 4th case, k = 0..3)
###   sbatch -p quicktest -t 00:15:00 -c 32 --mem=96G --export=ALL,ROUND=0,NAMES="...",PAR=3,OUTSUB=quicktest mdo_record.sh  (a 15 min look)
#SBATCH --job-name=mdo_fe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --output=mdo_fe_%j.txt

ROUND=${ROUND:-0}
PAR=${PAR:-16}                                                    # runs at a time
THREADS=$(( SLURM_CPUS_PER_TASK / PAR )); [ $THREADS -lt 1 ] && THREADS=1
ROOT=$HOME/${REMOTE:-wbpipe_mdo}
R=$ROOT/3_optimization/08_design_optimization/output/MDO_FE/MDO_$ROUND
OUTSUB=${OUTSUB:-runs}                                            # the folder of the runs (quicktest: its own, so the batch starts clean)
SHARD=${SHARD:-0}; NSHARD=${NSHARD:-1}                            # this job takes the cases k, k + N, k + 2N, ... (no two jobs share a case)
export OUTSUB
export PY=${PY:-python}
export PYTHONPATH=$ROOT/platform/14_workflow_orchestration:$ROOT/1_geometry/02_assembly_design/scripts:$PYTHONPATH
export OMP_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export FE_LINSOLVE=direct FESOLVER_FIT_PROCS=1                    # the CPU path (CHOLMOD); the M7 fit one process per run
export NUMBA_CACHE_DIR=${TMPDIR:-/tmp}/numba_$SLURM_JOB_ID
export R
unset FE_DEVICE
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores: $PAR runs x $THREADS threads, round $ROUND, shard $SHARD/$NSHARD, out $OUTSUB, $(date)"
one () {                                                          # one case: cd to its folder (bars_file is relative), record, done.txt
  n=$1; D=$R/$OUTSUB/$n
  if [ -f $D/done.txt ]; then echo "== $n done before"; return; fi
  mkdir -p $D
  t0=$(date +%s)
  ( cd $R/cases && $PY -m wbpipe record $n.json --out $D > $D/log.txt 2>&1 )
  rc=$?
  echo "$rc $(( $(date +%s) - t0 ))" > $D/done.txt
  echo "== $n rc $rc $(( $(date +%s) - t0 )) s, max RSS $(grep -o 'peak [0-9.]* GB' $D/log.txt | tail -1)"
}
export -f one
if [ -n "$NAMES" ]; then
  printf "%s\n" $NAMES | xargs -P $PAR -I{} bash -c 'one {}'
else
  ls $R/cases | grep -v _bars | sed 's/\.json$//' | awk -v k=$SHARD -v n=$NSHARD '(NR - 1) % n == k' | xargs -P $PAR -I{} bash -c 'one {}'
fi
echo "finished $(date): $(ls $R/$OUTSUB/*/done.txt 2>/dev/null | wc -l) done, $(grep -l '^0 ' $R/$OUTSUB/*/done.txt 2>/dev/null | wc -l) with rc 0"
