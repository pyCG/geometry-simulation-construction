#!/bin/zsh
# Run the CPU twins (bench_cpu_twins.py) part by part, each only when the Mac is quiet: the 1-minute load average
# below LIMIT on two readings 60 s apart. Gives up after MAX_WAIT_H hours without a quiet window (written to the log).
#   zsh benchmarks/run_when_quiet.sh            (from 15_GPU_FEM)
LIMIT=${LIMIT:-3}
MAX_WAIT_H=${MAX_WAIT_H:-8}
cd "$(dirname $0)"
PY=../../../Parametrization/bin/python
LOG=../results/mac_m1/run.log
mkdir -p ../results/mac_m1
deadline=$(( $(date +%s) + MAX_WAIT_H * 3600 ))

load1() { sysctl -n vm.loadavg | awk '{print $2}' }

wait_quiet() {
  local quiet=0
  while true; do
    local l=$(load1)
    if (( $(echo "$l < $LIMIT" | bc -l) )); then
      quiet=$(( quiet + 1 ))
      [[ $quiet -ge 2 ]] && { echo "$(date '+%H:%M:%S') quiet (load $l)" >> $LOG; return 0 }
    else
      quiet=0
    fi
    if (( $(date +%s) > deadline )); then
      echo "$(date '+%H:%M:%S') GAVE UP: no quiet window (load < $LIMIT) in $MAX_WAIT_H h; last load $l" >> $LOG
      return 1
    fi
    sleep 60
  done
}

echo "$(date '+%F %H:%M:%S') start, waiting for load < $LIMIT" >> $LOG
for part in pcg mf mg methods; do
  wait_quiet || exit 1
  echo "$(date '+%H:%M:%S') part $part" >> $LOG
  PYTHONPATH=../src $PY bench_cpu_twins.py --parts $part >> $LOG 2>&1
  echo "$(date '+%H:%M:%S') part $part done (exit $?), load $(load1)" >> $LOG
done
echo "$(date '+%H:%M:%S') all parts done" >> $LOG
