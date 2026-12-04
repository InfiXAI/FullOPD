# Full-Vocab MOPD

Full-Vocab MOPD 将学生生成的回答按样本元数据路由至对应教师，在完整词表 $`V`$ 上计算 token 级 reverse KL。

Sampled OPD 使用采样 token $`a_t`$ 上的 $`\log \pi_\theta(a_t \mid h_t) - \log \pi_T(a_t \mid h_t)`$；Full-Vocab MOPD 直接计算完整分布的 reverse KL：

```math
\mathcal{L}_{\text{KL}}(h_t) = \sum_{v \in V} \pi_\theta(v \mid h_t)\left(\log \pi_\theta(v \mid h_t) - \log \pi_T(v \mid h_t)\right)
```

前向与反向均直接基于学生与教师的末层 hidden states 在分块 Triton 算子中完成，无需跨节点传输或在显存中分配 `[T, V]` 规模的全词表 logits。

## 核心设计

1. **Hidden states 传输**：教师 SGLang 执行 prefill，使用 `max_new_tokens=0`、`return_hidden_states=True` 和 `hidden_states_start_len=prompt_len - 1`，返回回答位置的末层 hidden states。传输量相对 logits 缩减约 $`V / d_T`$。`transport: mooncake` 通过 `TransferEngine` 传输，`hard_pin` 保留输出至 `release_teacher_outputs` 在本轮训练后释放。
2. **Pipeline scoring**：`schedule: pipeline` 让 `TeacherPipeline` 在每条 rollout 完成后，按 `sample.metadata[metadata_key]` 异步派发至对应教师。队列依据 `rollout_max_context_len` 限制在途 token 总量。
3. **Chunked Triton reverse KL**：在 learner 的最后一个 PP stage 计算，每次前向调用仅执行一次 TP gather，反向逐块重算。推导与通信边界见下文。
4. **Teacher-aware packing 与 prefetch**：
   - `head.max_teachers_per_microbatch: 1` 或 `2`：使用 FFD packing 限制每个 microbatch 的教师数，并在各 DP rank 内按教师集合重排，减少 head 切换。
   - `head.prefetch: true`：主机 pinned LRU cache 缓存教师 head 的本地 TP 分片，容量由 `head.host_cache_bytes` 控制。GPU dual-bank 通过独立 copy stream 实现 H2D 与计算重叠。
   - `hidden_prefetch: true`：按当前 Zigzag CP rank 切分教师 hidden states，提前一个 microbatch 预取至 GPU。

<a id="kernel-and-tensor-parallelism"></a>

## Kernel 与 TP

<p align="center">
  <img src="../../../imgs/fullopd/02_triton_kl.png" alt="词表并行分块融合 Triton reverse KL 算子" width="96%" />
</p>

### 输入、词表分片与目标函数

记 $`T`$ 为本次调用的回答预测位置数，$`C`$ 为 token chunk size，$`P`$ 为 learner TP size，$`V_p`$ 为每个 rank 含 padding 的词表行数。开启 CP 时，$`T`$ 仅包含当前 CP rank 的回答位置。每条 response 单独调用一次 kernel，一个 microbatch 可包含多次调用。

Learner 的 TP rank $`r`$ 接收以下输入：

| 张量 | 形状 | 用途 |
|---|---|---|
| 学生 hidden states $`H_s`$ | `[T, d_s]` | 可训练的 backbone 输出 |
| 教师 hidden states $`H_t`$ | `[T, d_t]` | 冻结，与学生对齐至相同预测位置 |
| 学生 head $`W_{s,r}`$ | `[V_p, d_s]` | 可训练的本地词表分片 |
| 教师 head $`W_{t,r}`$ | `[V_p, d_t]` | 对应相同 token ID 的冻结词表分片 |

同一 TP 组内各 rank 接收相同的 hidden states，head 仅沿词表维切分。Rank $`r`$ 负责自 token ID $`rV_p`$ 起的词表行，有效行数为 `valid_local_vocab_size = max(0, min(V_p, V - r * V_p))`。Padding 不参与归一化，也不产生梯度。学生与教师可使用不同的 hidden size，但 token-to-ID 映射必须一致。教师服务的 TP 配置独立于 learner；教师 head 加载时按 learner 的词表分片切分。

对单个 token，记原始 logits 为 $`z_{s,v}`$、$`z_{t,v}`$，温度为 $`\tau>0`$：

```math
a_v = z_{s,v}/\tau,\qquad b_v = z_{t,v}/\tau,\qquad
p_v = \frac{e^{a_v}}{Z_s},\qquad q_v = \frac{e^{b_v}}{Z_t}.
```

其中 $`Z_s`$、$`Z_t`$ 均在完整有效词表 $`V`$ 上求和。算子为每个 token 返回：

```math
\ell = \tau^2 K,\qquad K = \sum_{v\in V} p_v(\log p_v-\log q_v).
```

调用方施加 response loss mask 与 loss 归一化。

### 前向：5 个局部统计量 + 1 次 TP gather

每个 token 块先通过两次常规 `F.linear` 计算本地分片上的 `[C, V_p]` logits，再由 Triton 在 FP32 下将温度缩放后的 logits 归约为每 token 5 个局部统计量：

```math
\begin{aligned}
m_{s,r} &= \max_{v\in V_r} a_v,
& S_{s,r} &= \sum_{v\in V_r} e^{a_v-m_{s,r}},\\
m_{t,r} &= \max_{v\in V_r} b_v,
& S_{t,r} &= \sum_{v\in V_r} e^{b_v-m_{t,r}},\\
B_r &= \sum_{v\in V_r} e^{a_v-m_{s,r}}(a_v-b_v).
\end{aligned}
```

前 4 个量还原两侧 softmax 的全局归一化项，$`B_r`$ 还原学生分布加权的 logit 差。没有有效词表行的 rank 使用 `[-inf, 0, -inf, 0, 0]`。

全部 token chunk 写入本地 `[T, 5]` buffer 后，当 $`P>1`$ 时执行 **1 次** `all_gather_into_tensor`，得到 `[P, T, 5]` 统计量；TP1 跳过通信。随后各 rank 基于全局最大值重新缩放并合并：

```math
M_s=\max_r m_{s,r},\qquad M_t=\max_r m_{t,r},\qquad
\alpha_{s,r}=e^{m_{s,r}-M_s},\qquad \alpha_{t,r}=e^{m_{t,r}-M_t}.
```

```math
S_s=\sum_r\alpha_{s,r}S_{s,r},\qquad
S_t=\sum_r\alpha_{t,r}S_{t,r},\qquad
\mu=\frac{\sum_r\alpha_{s,r}B_r}{S_s}.
```

由此可得 $`\log Z_s=M_s+\log S_s`$、$`\log Z_t=M_t+\log S_t`$ 与 $`\mu=\mathbb{E}_{p}[a-b]`$，全词表 reverse KL 为：

```math
K=\mu-M_s-\log S_s+M_t+\log S_t.
```

各 rank 的局部最大值不同，必须先重新缩放再求和。这样一次 `all_gather` 就能恢复全局归一化项与 $`\mu`$，无需分别通信计算 max 和 sum。

### 反向：缓存 3 个全局标量，逐块重算

除输入 hidden states 与 head 权重外，前向为 backward 保留 `[T, 3]` 全局统计量：

```text
student_max                 = M_s
student_sum_exp             = S_s
student_expected_difference = mu
```

不保存整条回答的 logits、概率或 log-prob。反向按块重算学生与教师的局部投影；记上游 token 梯度为 $`g=\partial\mathcal{L}/\partial\ell`$，学生原始 logit 的梯度为：

```math
G_v=\frac{\partial\mathcal{L}}{\partial z_{s,v}}
=g\,\tau\,p_v\bigl[(a_v-b_v)-\mu\bigr],\qquad
p_v=\frac{e^{a_v-M_s}}{S_s}.
```

将前向表达式代入 $`\partial K/\partial a_v=p_v[(\log p_v-\log q_v)-K]`$ 后，两侧的 log-normalizer 项相互抵消，仅余 $`(a_v-b_v)-\mu`$。因此教师的归一化项仅在前向计算 KL 时使用，反向无需保留。

计算 $`G_v`$ 所需的量均来自本地分片或前向缓存，因此 KL 算子内部反向不发起任何 TP 通信。每个分块在 rank $`r`$ 上执行两次 GEMM：

```math
dH_{s,r}=G_rW_{s,r},\qquad dW_{s,r}=G_r^{\mathsf T}H_s.
```

Head 梯度跨分块累加：对带有 FP32 `main_grad` 的 Megatron 参数，直接通过 `wgrad_gemm_accum_fp32` 累加至 `main_grad` 并触发 DDP hook；其余情况返回常规权重梯度。教师 hidden states 与教师 head 不求梯度，预取的教师 head 在 backward 完成后释放。

### TP / CP 通信边界

每个词表分片仅贡献学生 hidden states 梯度的一部分，回传至 backbone 时需按 TP 汇总 $`dH_s=\sum_{r=0}^{P-1}dH_{s,r}`$。接入层在进入 KL 算子前通过 Megatron 的标准 autograd mapping 处理该步归约：

| Learner 配置 | 进入 KL 算子前 | 反向回传至 backbone |
|---|---|---|
| TP = 1 | 无额外映射 | 直接使用本地 $`dH_s`$ |
| TP > 1，关闭 SP | `copy_to_tensor_model_parallel_region` | 对局部 $`dH_{s,r}`$ 执行 TP all-reduce |
| TP > 1，开启 SP | `gather_from_sequence_parallel_region(..., tensor_parallel_output_grad=True)` | 对局部梯度执行 reduce-scatter 回到序列分片 |

KL kernel 不发起 backward collective；hidden states 梯度归约、backbone 的 TP/CP/PP 通信及 DP 梯度同步仍由 Megatron 执行。每个 TP rank 返回相同的全局逐 token KL，调用方不再跨 TP 求和。

CP 沿序列切分 token，TP 沿词表切分 head，二者正交。接入层按 Zigzag CP 将教师 hidden states 切分至当前 CP rank 对应的回答位置；若某个 CP rank 不含回答 token，则走空张量路径并保留对 backbone 的零值依赖，以维持分布式反向一致。KL 统计量 gather 仅发生在 learner 的 TP 组内，不跨 CP，也不与教师推理服务通信。

### Triton 实现与显存开销

`kernel: triton` 的线性投影与梯度矩阵乘采用常规 GEMM，Triton 负责分块后的归约与梯度计算，包含 4 个 kernel：

1. `_partial_reverse_kl_stats_kernel`：每个 program 处理 1 个 token 与 1,024 个词表项，按温度缩放后在 FP32 下计算 5 个块内统计量。
2. `_merge_local_reverse_kl_stats_kernel`：合并当前 rank 的所有词表块，得到本地 `[T, 5]` 统计量。
3. `_merge_global_reverse_kl_stats_kernel`：TP gather 完成后合并各 rank，输出逐 token KL 及供反向使用的 `[T, 3]` 统计量。
4. `_reverse_kl_grad_kernel`：以 256 个词表项为块重算概率与学生 logit 梯度，padding 置零，输出使用学生投影的 dtype。

这里的 1,024 / 256 为 kernel 内部沿词表维度的切块大小，与沿序列维度控制 $`C`$ 的 `token_chunk_size` 相互独立。统计归约全程采用 FP32；`kernel: torch` 实现相同算法，并额外支持 FP64 数值验证。

每个 rank 的临时 logits 与 logit 梯度占用 $`O(CV_p)`$ 显存。前向统计量为本地 `[T, 5]` 和 gather 后的 `[P, T, 5]`，backward 保留 `[T, 3]`；hidden states、head 权重及梯度另计。增大 `token_chunk_size` 可提升 GEMM 利用率，但增加临时显存；减小它则降低显存、增加 kernel launch 次数，不改变通信次数。

### 核心实现

- `slime/backends/megatron_utils/full_vocab_kl.py`：统计量归约、单次 TP gather、自定义 autograd 与 FP32 `main_grad` 累加。
- `slime/backends/megatron_utils/kernels/full_vocab_distillation.py`：Triton 归约与梯度 kernel。
- `slime/backends/megatron_utils/distillation.py`：教师 head 分片加载、response/CP 对齐、Megatron TP mapping 与 loss 汇总。

## 前置要求

- **环境**：按 [快速上手](../../../README_zh.md#快速上手) 配置 Slime 与 SGLang。教师服务须启用 `--enable-return-hidden-states`。
- **词表一致**：教师与学生的 token-to-ID 映射必须一致，`TeacherScorer` 在初始化时校验。
- **训练侧约束**：
  - `--rollout-data-transport` 使用 `object-store` 或 `nixl`，不支持 `straw`。
  - `--virtual-pipeline-model-parallel-size` 留空或设为 `1`，不支持 VPP。
  - `--context-parallel-size > 1` 时使用 Zigzag CP，不支持 `--allgather-cp`。
  - 需关闭 `--use-opd`、`--use-critic`、`--use-kl-loss`、`--kl-coef`、`--entropy-coef`、`--recompute-loss-function`、`--enable-mtp-training` 与 `--use-tis`。

## 配置

在 `--sglang-config` 指定的 YAML 中添加顶层 `distillation:` 字段即可启用全词表 MOPD：

```yaml
sglang:
  - name: student
    update_weights: true
    server_groups:
      - worker_type: regular
        num_gpus: 4
        num_gpus_per_engine: 1
  - name: teacher_math
    update_weights: false
    server_groups:
      - worker_type: regular
        num_gpus: 4
        num_gpus_per_engine: 2
        overrides:
          model_path: /path/to/teacher-math

distillation:
  metadata_key: teacher
  transport: mooncake
  schedule: pipeline         # batch | pipeline
  parallelism: auto          # auto | sequential
  temperature: 1.0
  token_chunk_size: 256
  concurrency: 16
  kernel: triton             # triton | torch
  hidden_prefetch: true
  head:
    prefetch: true
    max_teachers_per_microbatch: 1   # 0 (关闭) | 1 | 2
    host_cache_bytes: 0              # 0 = 自动预算
  teachers:
    math:
      model: teacher_math
    # 也支持连接外部独立部署的 SGLang 教师服务：
    # code:
    #   url: http://10.0.0.12:30000
    #   checkpoint: /path/to/teacher-code
```

### 命令行覆盖项

- `--opd-rollout-schedule {batch,pipeline}`：设置 `distillation.schedule`，与 YAML 显式值冲突时报错。
- `--opd-teacher-parallelism {auto,sequential}`：覆盖 `distillation.parallelism`。
- `--dist-ckpt-save-thread-count N`：设置分布式 checkpoint 异步保存线程数。

## 运行示例

双机 16 卡、双教师的 Mooncake pipeline 配置见 [运行示例](../../../examples/full_vocab_mopd/README.md)。
