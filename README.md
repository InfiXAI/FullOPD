<div align="center">

# FullOPD

**Production-Scale Full-Vocabulary Multi-Teacher On-Policy Distillation**

[English](./README.md) | [简体中文](./README_zh.md)

[![Training](https://img.shields.io/badge/Training-Slime-16797B.svg)](https://github.com/THUDM/slime)
[![Inference](https://img.shields.io/badge/SGLang-v0.5.21-4E79A7.svg)](https://github.com/sgl-project/sglang)
[![Model](https://img.shields.io/badge/Hugging%20Face-InfiX--V1--base-FF5500.svg)](https://huggingface.co/InfiX-ai/InfiX-V1-base)
[![License](https://img.shields.io/badge/License-Apache--2.0-slate.svg)](./LICENSE)

[Architecture](#architecture) · [Benchmarks](#benchmarks) · [Quick Start](#quick-start) · [Documentation](./docs/en/advanced/full-vocab-mopd.md) · [Examples](./examples/full_vocab_mopd/) · [Citation](#citation)

</div>

---

**FullOPD** brings **Full-Vocabulary Multi-Teacher On-Policy Distillation (Full-Vocab MOPD)** to [`THUDM/slime`](https://github.com/THUDM/slime) and [SGLang](https://github.com/sgl-project/sglang), with Megatron-LM for training and Mooncake for hidden-state transport.

Our open base model: [InfiX-V1-base](https://huggingface.co/InfiX-ai/InfiX-V1-base).

FullOPD computes exact full-vocabulary reverse KL without top-K truncation, supports teachers with different hidden sizes, and streams teacher hidden states into chunked learner-side projections:

- **Faster than sampled OPD:** On a matched `8+8` H800 setup with 1 teacher, FullOPD runs at `40.8 s/step` for 4K and `269.5 s/step` for 32K, faster than both Slime and verl sampled OPD. It computes full-vocabulary reverse KL without an extra old-logprob recomputation pass.
- **Lower peak memory at 32K:** Peak learner memory is `33.8 GiB`, **18.2% lower** than Slime sampled OPD (`41.3 GiB`) on the same Megatron backend.
- **Near-flat multi-teacher scaling:** Scaling from 1 to 4 teachers on the same 16 GPUs changes 32K step time by only **+0.6%** (`269.5 → 271.1 s`), with learner memory staying flat at `33.8 GiB`.

<p align="center">
  <img src="./imgs/fullopd/01_architecture.png" alt="FullOPD End-to-End Architecture" width="96%" />
</p>

---

## Architecture

FullOPD integrates three mechanisms into Slime's rollout and learner paths, with full-vocabulary distillation enabled through YAML configuration:

### 1. Decoupled Hidden-State Transport & Streaming Scoring

- **~37× smaller payloads**: Teacher SGLang prefill exports response-aligned last-layer hidden states of shape `[T_resp, H_t]` instead of `[T, V]` logits.
- **Control / data plane split**: Ray sample metadata carries ~100-byte references. Tensors travel over Mooncake RDMA/TCP with `hard_pin` protection until training completes.
- **Backpressure-bounded `TeacherPipeline`**: Completed student trajectories stream immediately to their routed domain teacher while rollout is still running, hiding long-tail decode latency under dual sample/token watermarks.

### 2. Chunked Triton reverse KL with Vocabulary Parallelism

<p align="center">
  <img src="./imgs/fullopd/02_triton_kl.png" alt="Vocab-Parallel Chunked Fused Triton reverse KL" width="96%" />
</p>

- **Never allocates full `[T, V]` logits**: Student and teacher project token chunks through their TP-sharded `LM-head` weights to produce `[C, V/P]` logits. The default chunk size is `C = 256`; student and teacher hidden sizes can differ.
- **One TP `All-Gather` per forward call**: Each rank computes 5 FP32 statistics per token, excluding vocabulary padding. After all token chunks, one `All-Gather` collects `[P, T, 5]` statistics to reconstruct global reverse KL.
- **Recompute backward without a KL collective**: Retains `[T, 3]` global statistics alongside hidden states and head weights, then recomputes local gradients. Megatron handles hidden-state gradient reduction. Compatible parameters accumulate `dW_s` directly into FP32 `main_grad`.

See [Kernel and Tensor Parallelism](./docs/en/advanced/full-vocab-mopd.md#kernel-and-tensor-parallelism) for the forward and backward derivations, TP communication boundaries, and memory costs.

### 3. Teacher-Aware Microbatch Packing & Dual-Bank Head Prefetch

<p align="center">
  <img src="./imgs/fullopd/03_lmhead_packing_prefetch.png" alt="Teacher-Aware Packing and Dual-Bank Prefetch" width="96%" />
</p>

- **Teacher-aware FFD packing**: Each microbatch contains at most `K = 1` or `2` teachers. Microbatches are ordered by teacher affinity to improve head reuse, preserving the global batch and loss denominator.
- **Pinned LRU cache and dual-bank prefetch**: Host pinned memory caches each teacher's local TP head shard. Two fixed GPU banks reuse resident heads and prefetch the next microbatch's heads on a dedicated H2D stream. CUDA events coordinate copies and compute, keeping head memory independent of the total teacher count.

---

## Benchmarks

All runtime benchmarks run on **2×8 H800 80GB** nodes in BF16 using `Qwen/Qwen3-4B` as the student, `Qwen/Qwen3-8B` as the teacher(s), and fixed prompts from OpenR1-Math-220k and Magicoder-OSS-Instruct-75K.

**4K / 32K** denote exact generated response lengths: `4,096` tokens at batch 64 and `32,768` tokens at batch 32, with EOS ignored.

[Benchmark details](./experiments/full_vocab_benchmarks/) · [Summary CSV](./experiments/full_vocab_benchmarks/data/summary.csv) · [Loss CSV](./experiments/full_vocab_benchmarks/data/loss_history.csv)

### End-to-end speed

Comparison across **FullOPD**, **verl**, **Slime**, and **KDFlow** for `N = 1, 2, 4` teacher services on 16 GPUs. Samples are distributed evenly, with each sample routed to one teacher. FullOPD and KDFlow run full-vocabulary distillation; Slime and verl run sampled OPD.

- **FullOPD, Slime, verl — matched `8+8` layout**: 8 GPUs for the learner and 4 TP2 student replicas; 8 dedicated GPUs for 4 TP2 teacher replicas, split `4 / 2 / 1` per teacher as `N` grows.
- **KDFlow — native shared-16 layout**: all 16 GPUs are reused sequentially by 8 TP2 student replicas, 8 TP2 replicas of each teacher, and the learner. Teachers wake, score, and sleep in turn.

<p align="center">
  <img src="./imgs/fullopd/05_speed_4k.png" alt="4K step-time comparison across FullOPD, verl, Slime, and KDFlow" width="96%" />
</p>

<p align="center">
  <img src="./imgs/fullopd/06_speed_32k.png" alt="32K step-time comparison across FullOPD, verl, Slime, and KDFlow" width="96%" />
</p>

### Single-teacher step breakdown

Single-teacher breakdown for 4K and 32K: the left panel shows the full step; the right shows non-generation phases. Transfer/IO is included in each framework's native phase. `Learner` covers backbone, communication, optimizer, and orchestration.

<p align="center">
  <img src="./imgs/fullopd/07_breakdown_4k.png" alt="4K single-teacher step-time breakdown" width="96%" />
</p>

<p align="center">
  <img src="./imgs/fullopd/08_breakdown_32k.png" alt="32K single-teacher step-time breakdown" width="96%" />
</p>

### InfiX MOPD training loss

These curves come from **production MOPD training of InfiX models** ([technical report](https://arxiv.org/abs/2611.41324)): 95 logged steps, with total reverse KL decreasing from `0.0688` to `0.0440`. `T1–T9` are anonymized model labels for the weighted KL curves; **T7 is the student model**. Source data is available in [loss_history.csv](./experiments/full_vocab_benchmarks/data/loss_history.csv).

<p align="center">
  <img src="./imgs/fullopd/04_training_loss.png" alt="InfiX production MOPD training: total and weighted KL curves, with T7 denoting the student model" width="96%" />
</p>

---

## Quick Start

### 1. Apply the Slime Patch

Apply [slime-fullopd.patch](./patches/slime-fullopd.patch) on top of upstream Slime [`e3b669fd`](https://github.com/THUDM/slime/commit/e3b669fd1919b12e9c30749cbb11becfd6a271ce) (see [patches/README.md](./patches/README.md) for details):

```bash
git clone https://github.com/THUDM/slime.git
git -C slime checkout e3b669fd1919b12e9c30749cbb11becfd6a271ce
curl -fL https://raw.githubusercontent.com/InfiXAI/FullOPD/main/patches/slime-fullopd.patch -o slime-fullopd.patch
git -C slime apply --check --whitespace=nowarn ../slime-fullopd.patch
git -C slime apply --whitespace=nowarn ../slime-fullopd.patch
cd slime
```

### 2. Apply the SGLang Patch

The Slime patch bundles `docker/patch/v0.5.21/sglang-mopd-full-vocab.patch` and wires it into Slime's Docker build automatically, enabling response-aligned hidden-state export and Mooncake `hard_pin` transport on teacher engines. If you already have a Slime environment, apply [sglang-fullopd.patch](./patches/sglang-fullopd.patch) directly to your SGLang `v0.5.21` checkout after Slime's standard patches.

### 3. Enable via Configuration

Add a `distillation` block to your serving YAML—no training-loop modifications required:

```yaml
distillation:
  metadata_key: teacher
  transport: mooncake
  schedule: pipeline               # pipeline | batch
  kernel: triton                   # triton | torch
  token_chunk_size: 256
  hidden_prefetch: true
  head:
    prefetch: true
    max_teachers_per_microbatch: 2
  teachers:
    math: { model: teacher_math }
    code: { model: teacher_code }
```

### 4. Launch

Prepare the models and prompts using the [single-node example](./examples/full_vocab_mopd/#single-node-8-gpus-2-teachers), then launch on eight GPUs:

```bash
bash examples/full_vocab_mopd/run_1n8g_2teachers_mooncake.sh /data/fullopd
```

See the [example guide](./examples/full_vocab_mopd/) for the environment requirements, model/data revisions, output paths, and the two-node recipe.

---

## Citation

If you use FullOPD, please cite this repository:

```bibtex
@misc{fullopd2026,
  title        = {{FullOPD}: Production-Scale Full-Vocabulary Multi-Teacher On-Policy Distillation},
  author       = {Ouxiang Zhou and Congkai Xie and Yuzhe Li and Jianmin Wu and Youhui Bai and Cheng Li},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/InfiXAI/FullOPD}
}
```

## Acknowledgements

We thank the DeepSeek team for the full-vocabulary OPD and multi-teacher scheduling designs described in [DeepSeek-V4](https://arxiv.org/abs/2606.19348), which inspired FullOPD.

FullOPD is built on top of [`THUDM/slime`](https://github.com/THUDM/slime) and integrates with [SGLang](https://github.com/sgl-project/sglang), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), and [Mooncake](https://github.com/kvcache-ai/Mooncake). We thank the upstream communities for their foundational open-source infrastructure.

Copyright 2026 Infix AI.
