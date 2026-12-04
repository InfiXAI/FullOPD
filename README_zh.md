<div align="center">

# FullOPD

**生产级全词表多教师在线蒸馏系统**

[English](./README.md) | [简体中文](./README_zh.md)

[![Training](https://img.shields.io/badge/Training-Slime-16797B.svg)](https://github.com/THUDM/slime)
[![Inference](https://img.shields.io/badge/SGLang-v0.5.21-4E79A7.svg)](https://github.com/sgl-project/sglang)
[![Model](https://img.shields.io/badge/Hugging%20Face-InfiX--V1--base-FF5500.svg)](https://huggingface.co/InfiX-ai/InfiX-V1-base)
[![License](https://img.shields.io/badge/License-Apache--2.0-slate.svg)](./LICENSE)

[核心架构](#核心架构) · [性能基准](#性能基准) · [快速上手](#快速上手) · [完整文档](./docs/zh/advanced/full-vocab-mopd.md) · [示例配置](./examples/full_vocab_mopd/) · [引用](#引用)

</div>

---

**FullOPD** 为 [`THUDM/slime`](https://github.com/THUDM/slime) 和 [SGLang](https://github.com/sgl-project/sglang) 提供 **全词表多教师在线策略蒸馏（Full-Vocab MOPD）** 能力，基于 Megatron-LM 执行训练，并通过 Mooncake 传输教师 hidden states。

开源基座模型：[InfiX-V1-base](https://huggingface.co/InfiX-ai/InfiX-V1-base)。

FullOPD 直接计算无 top-K 截断的全词表 reverse KL，支持不同 hidden size 的多领域教师，通过流式传输教师 hidden states 与训练侧分块投影完成损失计算：

- **速度优于 Sampled OPD：** 在对齐的 `8+8` H800 单教师配置下，FullOPD 的 4K 单步耗时为 `40.8 s`，32K 为 `269.5 s`，快于 Slime 与 verl 的 sampled OPD，并省去了额外的 old-logprob 重算。
- **32K 峰值显存更低：** Learner 峰值显存为 `33.8 GiB`，较同 Megatron 后端的 Slime sampled OPD（`41.3 GiB`） **降低 18.2%**。
- **多教师扩展近乎无额外开销：** 同 16 卡预算下由 1 个扩展至 4 个教师服务，32K 单步耗时仅增加 **0.6%**（`269.5 → 271.1 s`），learner 峰值显存保持在 `33.8 GiB`。

<p align="center">
  <img src="./imgs/fullopd/01_architecture.png" alt="FullOPD 端到端系统架构" width="96%" />
</p>

---

## 核心架构

FullOPD 将以下三项机制接入 Slime 的 rollout 与训练链路，通过 YAML 配置即可启用全词表蒸馏：

### 1. Hidden states 传输与流式 teacher scoring

- **传输量缩减约 37 倍**：教师侧 SGLang 仅执行 prefill，导出形状为 `[T_resp, H_t]` 的回答位置 hidden states，避免跨节点传输完整的 `[T, V]` logits。
- **控制面与数据面分离**：Ray 元数据仅携带约百字节的引用；张量经 Mooncake RDMA/TCP 直传，由 `hard_pin` 保留至本轮训练完成后释放。
- **流式 scoring 与 backpressure**：学生每完成一条样本即路由至对应教师，scoring 与剩余 rollout 重叠。队列通过样本数与 token 水位限制内存占用。

### 2. 支持词表并行的 Chunked Triton reverse KL

<p align="center">
  <img src="./imgs/fullopd/02_triton_kl.png" alt="词表并行分块融合 Triton reverse KL 算子" width="96%" />
</p>

- **不分配完整 `[T, V]` logits**：学生与教师按 token chunk 通过本地 TP `LM-head` 投影，得到 `[C, V/P]` logits。默认 `C = 256`，两端的 hidden size 可以不同。
- **每次前向调用仅 1 次 TP `All-Gather`**：每个 rank 计算每 token 的 5 个 FP32 统计量，跳过词表 padding。全部 token chunk 完成后，一次 `All-Gather` 汇聚 `[P, T, 5]` 统计量，还原全局 reverse KL。
- **反向重算，KL kernel 内无额外通信**：保留 `[T, 3]` 全局统计量及 hidden states、head 权重，反向逐块重算局部梯度。Megatron 负责 hidden states 梯度归约；兼容的参数将 `dW_s` 直接累加至 FP32 `main_grad`。

前向与反向推导、TP 通信边界及显存分析详见 [Kernel 与 TP](./docs/zh/advanced/full-vocab-mopd.md#kernel-and-tensor-parallelism)。

### 3. Teacher-aware microbatch packing 与 dual-bank prefetch

<p align="center">
  <img src="./imgs/fullopd/03_lmhead_packing_prefetch.png" alt="Teacher-Aware Packing 与 Dual-Bank 异步预取" width="96%" />
</p>

- **Teacher-aware FFD packing**：每个 microbatch 最多包含 `K = 1` 或 `2` 个教师，并按教师集合重排以提高 head 复用率，保持全局 batch 与 loss 归一化分母不变。
- **Pinned LRU cache 与 dual-bank prefetch**：主机 pinned memory 缓存教师 head 的本地 TP 分片。GPU 固定分配两个 bank，复用已驻留的 head，并通过独立 H2D stream 预取下一 microbatch 的 head。CUDA Event 协调拷贝与计算，使 head 显存占用不随教师总数增长。

---

## 性能基准

以下测速均在 **2×8 H800 80GB** 节点、BF16 精度下完成，采用 `Qwen/Qwen3-4B` 作为学生、`Qwen/Qwen3-8B` 作为教师，输入为 OpenR1-Math-220k 与 Magicoder-OSS-Instruct-75K 的固定 prompt 集。

**4K / 32K** 指固定生成的回答长度：4K 为 `4,096` tokens、batch 64；32K 为 `32,768` tokens、batch 32，均忽略 EOS。

[实验详情](./experiments/full_vocab_benchmarks/) · [汇总 CSV](./experiments/full_vocab_benchmarks/data/summary.csv) · [Loss CSV](./experiments/full_vocab_benchmarks/data/loss_history.csv)

### 端到端速度对比

同 16 卡下对比 **FullOPD**、**verl**、**Slime** 和 **KDFlow** 在 `N = 1, 2, 4` 个教师服务时的单步耗时。每条样本只路由到一个教师，样本在教师间均匀分配。FullOPD 与 KDFlow 为全词表蒸馏，Slime 与 verl 为 sampled OPD。

- **FullOPD / Slime / verl — 对齐 `8+8` 布局**：8 卡用于 learner 与 4 个 TP2 student 副本；8 卡专用于 4 个 TP2 teacher 副本，随 `N` 增长，每个教师分别获得 `4 / 2 / 1` 个副本。
- **KDFlow — 原生 16 卡共享布局**：8 个 TP2 student 副本、每个教师的 8 个 TP2 副本与 learner 分阶段复用全部 16 卡，教师依次 wake → score → sleep。

<p align="center">
  <img src="./imgs/fullopd/05_speed_4k.png" alt="4K 下 FullOPD、verl、Slime、KDFlow 单步耗时对比" width="96%" />
</p>

<p align="center">
  <img src="./imgs/fullopd/06_speed_32k.png" alt="32K 下 FullOPD、verl、Slime、KDFlow 单步耗时对比" width="96%" />
</p>

### 单教师耗时拆分

4K 与 32K 的单教师 step breakdown：左图为完整单步，右图为非生成阶段。通信与数据传输计入各框架原生阶段，`Learner` 包含 backbone、通信、optimizer 与调度。

<p align="center">
  <img src="./imgs/fullopd/07_breakdown_4k.png" alt="4K 单教师耗时拆分" width="96%" />
</p>

<p align="center">
  <img src="./imgs/fullopd/08_breakdown_32k.png" alt="32K 单教师耗时拆分" width="96%" />
</p>

### InfiX MOPD 训练 Loss 曲线

下图来自 **[InfiX 模型](https://arxiv.org/abs/2611.41324)的生产 MOPD 训练**，包含 95 个记录步，总 reverse KL 从 `0.0688` 降至 `0.0440`。各条加权 KL 曲线使用脱敏标签 `T1–T9`，其中 **T7 对应 student model**。曲线数据见 [loss_history.csv](./experiments/full_vocab_benchmarks/data/loss_history.csv)。

<p align="center">
  <img src="./imgs/fullopd/04_training_loss.png" alt="InfiX 生产 MOPD 训练的总 KL 与加权 KL 曲线，T7 对应学生模型" width="96%" />
</p>

---

## 快速上手

### 1. 应用 Slime 补丁

在上游 Slime [`e3b669fd`](https://github.com/THUDM/slime/commit/e3b669fd1919b12e9c30749cbb11becfd6a271ce) 上应用 [slime-fullopd.patch](./patches/slime-fullopd.patch)：

```bash
git clone https://github.com/THUDM/slime.git
git -C slime checkout e3b669fd1919b12e9c30749cbb11becfd6a271ce
curl -fL https://raw.githubusercontent.com/InfiXAI/FullOPD/main/patches/slime-fullopd.patch -o slime-fullopd.patch
git -C slime apply --check --whitespace=nowarn ../slime-fullopd.patch
git -C slime apply --whitespace=nowarn ../slime-fullopd.patch
cd slime
```

### 2. 应用 SGLang 补丁

Slime Docker 构建会自动应用 `docker/patch/v0.5.21/sglang-mopd-full-vocab.patch`，启用教师端 hidden states 导出与 Mooncake `hard_pin` 传输。已有 Slime 环境则在应用标准补丁后，将 [sglang-fullopd.patch](./patches/sglang-fullopd.patch) 应用于 SGLang `v0.5.21`。

### 3. 通过 YAML 配置启用

在服务配置中添加 `distillation` 配置段，无需修改训练主循环：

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

### 4. 启动训练

按[单机示例](./examples/full_vocab_mopd/#single-node-8-gpus-2-teachers)下载模型、准备 prompt 并转换权重，然后在八张 GPU 上启动：

```bash
bash examples/full_vocab_mopd/run_1n8g_2teachers_mooncake.sh /data/fullopd
```

环境要求、模型与数据版本、输出位置及双机配置见[示例说明](./examples/full_vocab_mopd/)。

---

## 引用

如果使用了 FullOPD，可引用本代码仓库：

```bibtex
@misc{fullopd2026,
  title        = {{FullOPD}: Production-Scale Full-Vocabulary Multi-Teacher On-Policy Distillation},
  author       = {Ouxiang Zhou and Congkai Xie and Yuzhe Li and Jianmin Wu and Youhui Bai and Cheng Li},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/InfiXAI/FullOPD}
}
```

## 致谢

感谢 DeepSeek 团队在 [DeepSeek-V4](https://arxiv.org/abs/2606.19348) 中分享的全词表 OPD 与多教师调度设计，为 FullOPD 提供了启发。

FullOPD 基于 [`THUDM/slime`](https://github.com/THUDM/slime) 构建，集成了 [SGLang](https://github.com/sgl-project/sglang)、[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 和 [Mooncake](https://github.com/kvcache-ai/Mooncake)，感谢这些上游开源项目的贡献。

Copyright 2026 Infix AI.
