# FullOPD Examples

Run these commands from a patched Slime checkout (see [Quick Start](../../README.md#quick-start)).

## Single Node (8 GPUs, 2 Teachers)

Layout: `4` learner GPUs (TP2 / CP2) + `2` student rollout GPUs (2× TP1) + `1` GPU per teacher (`Qwen3-0.6B` and `Qwen3-4B`).

Download the models and prepare a small 16-prompt math/code JSONL:

```bash
hf download Qwen/Qwen3-0.6B --local-dir /data/fullopd/Qwen3-0.6B
hf download Qwen/Qwen3-4B --local-dir /data/fullopd/Qwen3-4B
python examples/full_vocab_mopd/prepare_prompts.py /data/fullopd
```

Convert the student checkpoint to Megatron `torch_dist` format:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
source scripts/models/qwen3-0.6B.sh
torchrun --standalone --nnodes=1 --nproc-per-node=1 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint /data/fullopd/Qwen3-0.6B \
  --save /data/fullopd/student_torch_dist --bf16 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
```

Launch the 2-step example (starts local Mooncake over TCP + Ray automatically, and cleans them up on exit):

```bash
bash examples/full_vocab_mopd/run_1n8g_2teachers_mooncake.sh /data/fullopd
```

An optional second argument sets the output directory (default: `/data/fullopd/runs/<timestamp>-<pid>`).

## Two Nodes (16 GPUs, 2 Teachers)

`run_2n16g_2teachers_mooncake.sh` runs a `Qwen3-4B` student on `8` learner GPUs (TP2 / CP2 / DP2) + `4` student rollout GPUs (4× TP1) + `2` TP2 teacher groups (batch 64, 8K response limit). Paths must be shared across both nodes.

1. Convert the student checkpoint:

```bash
source scripts/models/qwen3-4B.sh
torchrun --standalone --nnodes=1 --nproc-per-node=1 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint /data/Qwen3-4B \
  --save /data/Qwen3-4B_torch_dist --bf16 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
```

2. Start Mooncake on each node (replace IPs / RDMA device, or pass `tcp ""` if RDMA is unavailable):

```bash
# Head node
bash examples/full_vocab_mopd/services.sh HEAD_IP HEAD_IP /data/fullopd-services/head rdma mlx5_0 32gb
# Worker node
bash examples/full_vocab_mopd/services.sh HEAD_IP WORKER_IP /data/fullopd-services/worker rdma mlx5_0 32gb
```

3. Start Ray on each node in the Slime checkout:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Head node
source /data/fullopd-services/head/mooncake.env
ray start --head --node-ip-address=HEAD_IP --port=6379 --dashboard-host=0.0.0.0 --dashboard-port=8265 --num-gpus=8 --disable-usage-stats

# Worker node
source /data/fullopd-services/worker/mooncake.env
ray start --address=HEAD_IP:6379 --node-ip-address=WORKER_IP --num-gpus=8 --disable-usage-stats
```

4. Submit training from the head node:

```bash
export STUDENT_HF=/data/Qwen3-4B
export STUDENT_MEGATRON=/data/Qwen3-4B_torch_dist
export TEACHER_A_HF=/data/teacher-math
export TEACHER_B_HF=/data/teacher-code
export DATA_PATH=/data/prompts.jsonl
export RAY_ADDRESS=http://HEAD_IP:8265
bash examples/full_vocab_mopd/run_2n16g_2teachers_mooncake.sh
```

## Prompt JSONL Format

Each line sets `metadata.teacher` matching a key under `distillation.teachers` in the serving YAML:

```json
{"prompt": [{"role": "user", "content": "Solve 2x + 3 = 11."}], "metadata": {"teacher": "math"}}
```

## Kernel Numerical Probe

Compare the chunked Triton reverse-KL kernel against an exact FP32 PyTorch reference on GPU:

```bash
python examples/full_vocab_mopd/kl_probe.py
```
