#!/bin/bash
# sam3d_shapes_safelibero.py reconstruct를 trellis env에서 돌린다. LIBERO-Safety/vlm_risk/run_sam3d_shapes.sh와 같은 설정:
# SPCONV_ALGO=native(없으면 spconv가 SIGFPE로 죽는다), CPU 스레드 2개, nice 10, MemAvailable이 1500 MB 밑이면 멈춘다.
cd "$(dirname "$0")/.." || exit 1
source ~/anaconda3/etc/profile.d/conda.sh && conda activate trellis || exit 1
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda LIDRA_SKIP_INIT=1 SPCONV_ALGO=native
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
(while sleep 5; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$a" -lt 1500 ] && pkill -f "sam3d_shapes_safelibero.py reconstruct" && echo "메모리 부족($a MB)으로 멈춤"; done) &
trap "kill $! 2>/dev/null" EXIT
nice -n 10 python benchmark_scripts/sam3d_shapes_safelibero.py reconstruct "$@"
