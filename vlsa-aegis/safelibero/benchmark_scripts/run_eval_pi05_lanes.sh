#!/usr/bin/bash
# Runs all 1,600 SafeLIBERO episodes of eval_pi05.py in parallel lanes over several policy servers on localhost.
# The 32 (suite, level, task) units are dealt to the lanes in turn, Long ones first (a Long episode runs up to 550 steps,
# the others 300), so the lanes take about as long. Lane i uses the ports round robin. Finished episodes are skipped,
# so the script can be rerun after a stop.
# One eval process takes about 3 GB of RAM: 8 lanes ran a 32 GB PC out of memory and the OOM killer hit VSCode.
# So run it in a memory-capped scope, where only the lanes can be killed:
#     conda activate safelibero
#     systemd-run --user --scope -p MemoryMax=18G -p MemorySwapMax=0 bash benchmark_scripts/run_eval_pi05_lanes.sh 5 8000 8001 8002
# Arguments: the number of lanes, then the server ports. Output: logs/eval_pi05/ (see eval_pi05.py), lane<i>.log per lane
set -u
cd "$(dirname "$0")/.."
OUT=logs/eval_pi05
LANES=$1
shift
PORTS=("$@")
mkdir -p $OUT

units=()
for l in I II; do for t in 0 1 2 3; do units+=("safelibero_long $l $t"); done; done
for s in spatial goal object; do for l in I II; do for t in 0 1 2 3; do units+=("safelibero_$s $l $t"); done; done; done

for ((i = 0; i < LANES; i++)); do
  port=${PORTS[$((i % ${#PORTS[@]}))]}
  (
    for ((u = i; u < ${#units[@]}; u += LANES)); do
      set -- ${units[$u]}
      python benchmark_scripts/eval_pi05.py --suites $1 --levels $2 --tasks $3 --port $port --out $OUT
    done
  ) > $OUT/lane$i.log 2>&1 &
done
wait
