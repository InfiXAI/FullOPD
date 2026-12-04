#!/bin/bash
# 2 nodes / 16 GPUs: 8 learner + 4 student rollout + 2 per teacher (two teachers).
# Full-vocab reverse KL; pipelined scoring over Mooncake; separate GPU pools.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

: "${STUDENT_HF:?Set STUDENT_HF to the HuggingFace student checkpoint directory}"
: "${STUDENT_MEGATRON:?Set STUDENT_MEGATRON to the Megatron student checkpoint directory}"
: "${TEACHER_A_HF:?Set TEACHER_A_HF to teacher A HuggingFace checkpoint}"
: "${TEACHER_B_HF:?Set TEACHER_B_HF to teacher B HuggingFace checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to the multi-teacher JSONL prompt dataset}"
MODEL_SCRIPT="${MODEL_SCRIPT:-${REPO_ROOT}/scripts/models/qwen3-4B.sh}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/full_vocab_mopd_2n}"
mkdir -p "${OUTPUT_DIR}"

RENDERED_YAML="${OUTPUT_DIR}/serving_mooncake_2n.yaml"
sed -e "s|\${TEACHER_A_HF}|${TEACHER_A_HF}|g" -e "s|\${TEACHER_B_HF}|${TEACHER_B_HF}|g" \
    "${SCRIPT_DIR}/serving_mooncake_2n.yaml" > "${RENDERED_YAML}"

source "${MODEL_SCRIPT}"

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
ray job submit --address="${RAY_ADDRESS:-http://127.0.0.1:8265}" \
  -- python3 "${REPO_ROOT}/train.py" \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node 8 \
  --rollout-num-gpus 8 \
  --sglang-config "${RENDERED_YAML}" \
  --rollout-data-transport object-store \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "${STUDENT_HF}" \
  --ref-load "${STUDENT_MEGATRON}" \
  --save "${OUTPUT_DIR}/ckpt" \
  --save-interval 50 \
  --prompt-data "${DATA_PATH}" \
  --input-key prompt \
  --apply-chat-template \
  --rollout-shuffle \
  --num-rollout "${NUM_ROLLOUT:-100}" \
  --rollout-batch-size 64 \
  --n-samples-per-prompt 1 \
  --global-batch-size 64 \
  --rollout-max-response-len 8192 \
  --rollout-max-context-len 12288 \
  --rollout-temperature 1.0 \
  --tensor-model-parallel-size 2 \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 2 \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu 16384 \
  --bf16 --use-distributed-optimizer \
  --attention-dropout 0 --hidden-dropout 0 \
  --advantage-estimator grpo \
  --optimizer adam \
  --lr 1e-6 \
  --lr-decay-style constant \
  --weight-decay 0.01 \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --sglang-mem-fraction-static 0.75
