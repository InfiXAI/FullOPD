#!/usr/bin/env bash
# One dedicated 8-GPU node; no pre-existing Ray or Mooncake services required.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
work_dir=${1:?Usage: run_1n8g_2teachers_mooncake.sh WORK_DIR [RUN_DIR]}
work_dir=$(cd -- "$work_dir" && pwd)
STUDENT_HF="$work_dir/Qwen3-0.6B"
STUDENT_MEGATRON="$work_dir/student_torch_dist"
DATA_PATH="$work_dir/prompts.jsonl"
export TEACHER_A_HF="$STUDENT_HF" TEACHER_B_HF="$work_dir/Qwen3-4B"
run_dir=${2:-"$work_dir/runs/$(date +%Y%m%d-%H%M%S)-$$"}
mkdir -p "$run_dir"
run_dir=$(cd -- "$run_dir" && pwd)
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
sed -e "s|\${TEACHER_A_HF}|${TEACHER_A_HF}|g" -e "s|\${TEACHER_B_HF}|${TEACHER_B_HF}|g" \
    "$script_dir/serving_mooncake_1n.yaml" > "$run_dir/serving.yaml"

source "$script_dir/services.sh"
node_ip=$(hostname -I | awk '{print $1}')
start_mooncake "$node_ip" "$node_ip" "$run_dir" tcp "" 4gb
export RAY_ADDRESS="$node_ip:6379"
ray start --head --node-ip-address="$node_ip" --port=6379 \
    --num-gpus=8 --num-cpus=32 --object-store-memory=4294967296 \
    --include-dashboard=false --disable-usage-stats --temp-dir="/tmp/fullopd-ray-$$" \
    --block > "$run_dir/ray.log" 2>&1 &
service_pids+=("$!")
wait_service "$node_ip" 6379 "$!"

cd "$repo_root"
source scripts/models/qwen3-0.6B.sh
python train.py \
    --actor-num-nodes 1 --actor-num-gpus-per-node 4 --num-gpus-per-node 8 \
    --rollout-num-gpus 4 --sglang-config "$run_dir/serving.yaml" \
    --rollout-data-transport object-store \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$STUDENT_HF" --ref-load "$STUDENT_MEGATRON" \
    --save "$run_dir/checkpoint" --save-interval 2 \
    --prompt-data "$DATA_PATH" --input-key prompt --metadata-key metadata --apply-chat-template \
    --apply-chat-template-kwargs '{"enable_thinking":false}' \
    --num-rollout 2 --rollout-batch-size 8 --n-samples-per-prompt 1 --global-batch-size 8 \
    --rollout-max-response-len 256 --rollout-max-context-len 2048 --rollout-temperature 1.0 \
    --tensor-model-parallel-size 2 --pipeline-model-parallel-size 1 --context-parallel-size 2 \
    --sequence-parallel --micro-batch-size 1 --use-dynamic-batch-size --max-tokens-per-gpu 1024 \
    --bf16 --use-distributed-optimizer --advantage-estimator grpo \
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.01 \
    --adam-beta1 0.9 --adam-beta2 0.95 --clip-grad 1.0 \
    --attention-dropout 0 --hidden-dropout 0 --attention-backend fused \
    --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 \
    --sglang-mem-fraction-static 0.5 --sglang-context-length 2048 \
    --sglang-max-running-requests 8 --sglang-disable-cuda-graph \
    2>&1 | tee "$run_dir/train.log"
echo "Two-step run completed. Logs and checkpoint: $run_dir"
