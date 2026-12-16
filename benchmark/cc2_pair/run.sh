#!/usr/bin/env bash
# Native MaaS SM120 dependencies, Python source from the f15a9c49 checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
model=${MODEL:-/raid/sharedspace/models/DeepSeek-V4.1-Flash-1017}
image=${IMAGE:-maas/v41m-prefill:sglccc604d-dg2e86c3-fi0a9f22c-native}
mode=${1:-all}
case "$mode" in smoke|all|verify) ;; *) echo "Usage: $0 [smoke|verify|all]" >&2; exit 2;; esac
test -f "$model/model.safetensors.index.json"
test -f python/sglang/srt/layers/cp/pair.py
exec 9>/tmp/km-cc2-cp8.lock
flock -n 9 || { echo "CC2 job already active" >&2; exit 1; }
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader)
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ $(wc -l <<< "$gpus") == 8 && -z "$busy" ]] || { echo "Need eight idle GPUs" >&2; exit 1; }
out=$(mktemp -d "$PWD/cc2-results.XXXXXXXX")
echo "Output $out"
docker run -i --rm --gpus all --ipc=host --network=host \
  -v "$PWD:/probe:ro" -v "$model:/model:ro" -v "$out:/results" -w /probe \
  -e PYTHONPATH=/probe/python:/probe/benchmark/cc2_pair -e PYTHONDONTWRITEBYTECODE=1 \
  -e SGLANG_HUMMING_MOE_BATCH_INVARIANT="${SGLANG_HUMMING_MOE_BATCH_INVARIANT:-1}" \
  -e SGLANG_HUMMING_MOE_GEMM_TYPE="${SGLANG_HUMMING_MOE_GEMM_TYPE:-indexed}" \
  -e SGLANG_TOPK_V2_MODE="${SGLANG_TOPK_V2_MODE:-2}" \
  -e SGLANG_SM120_PIN_MXFP8_CUTLASS="${SGLANG_SM120_PIN_MXFP8_CUTLASS:-1}" \
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=2 -e SGLANG_C2_SHADOW=0 \
  -e SGLANG_V41_CP8_SWA="${SGLANG_V41_CP8_SWA:-off}" -e SGLANG_DSV41_PAIR_CP=0 \
  --entrypoint bash "$image" -se -- "$mode" <<'INNER'
set -euo pipefail
cd benchmark/cc2_pair
python3 -c 'import sglang.srt.layers.cp.pair as p; assert p.__file__.startswith("/probe/python/"), p.__file__'
if [[ $1 == smoke ]]; then
    python3 full_model.py --preflight 2>&1 | tee /results/preflight.log
    python3 full_model.py --startup 2>&1 | tee /results/startup.log
    torchrun --standalone --nproc-per-node=8 check_and_bench.py --check-only --checkpoint /model \
        --lengths 4096 4097 4108 4133 8191 8192 8193 16384 32768 2>&1 | tee /results/components.log
    exit 0
fi
python3 full_model.py --verify 2>&1 | tee /results/verify.log
grep -qx ALL_MODEL_CHECKS_PASSED /results/verify.log
[[ $1 == all ]] || exit 0
for arm in 0 1; do
    SGLANG_DSV41_PAIR_CP=$arm python3 engine_bench.py "/results/$arm.jsonl" 2>&1 | tee "/results/$arm.log"
done
if grep -q CC2_PAIR_ACTIVE /results/0.log; then echo "Baseline used CC2 pair transport" >&2; exit 1; fi
for n in 4096 8192 16384 32768; do
    for layer in 2 8 14; do
        grep -q "CC2_PAIR_ACTIVE layer=$layer rows=$n " /results/1.log || {
            echo "Missing CC2 transport for layer $layer at $n" >&2; exit 1;
        }
    done
done
python3 engine_bench.py compare /results/{0,1}.jsonl | tee /results/comparison.jsonl
INNER
