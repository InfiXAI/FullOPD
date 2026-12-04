# Full-Vocab MOPD

Full-Vocab MOPD routes student-generated responses to domain teachers and computes token-level reverse KL over the full vocabulary $`V`$.

Sampled OPD uses $`\log \pi_\theta(a_t \mid h_t) - \log \pi_T(a_t \mid h_t)`$ at the sampled token $`a_t`$. Full-Vocab MOPD computes:

```math
\mathcal{L}_{\text{KL}}(h_t) = \sum_{v \in V} \pi_\theta(v \mid h_t)\left(\log \pi_\theta(v \mid h_t) - \log \pi_T(v \mid h_t)\right)
```

The chunked Triton kernel computes the loss and gradients from student and teacher final-layer hidden states, without transferring or allocating full `[T, V]` logits.

## Architecture Overview

1. **Hidden-state transport**: Teacher SGLang runs prefill with `max_new_tokens=0`, `return_hidden_states=True`, and `hidden_states_start_len=prompt_len - 1`, returning response-aligned hidden states. Payloads shrink by approximately $`V / d_T`$. With `transport: mooncake`, `TransferEngine` transfers the tensors and `hard_pin` retains them until `release_teacher_outputs` runs after training.
2. **Pipeline scoring**: With `schedule: pipeline`, `TeacherPipeline` dispatches each completed rollout to the teacher selected by `sample.metadata[metadata_key]`. The queue bounds in-flight tokens using `rollout_max_context_len`.
3. **Chunked Triton reverse KL**: Runs on the learner's last PP stage, with one TP gather per forward call and chunked backward recomputation. The derivation and communication boundaries are described below.
4. **Teacher-aware packing and prefetch**:
   - `head.max_teachers_per_microbatch: 1` or `2`: FFD packing limits the teacher count per microbatch, then orders microbatches within each DP rank by teacher set to reduce head switches.
   - `head.prefetch: true`: A host pinned LRU cache holds local TP head shards within the `head.host_cache_bytes` budget. Dual GPU banks use a dedicated copy stream to overlap H2D transfers with compute.
   - `hidden_prefetch: true`: Slices teacher hidden states for the current Zigzag CP rank and prefetches them to the GPU one microbatch ahead.

<a id="kernel-and-tensor-parallelism"></a>

## Kernel and Tensor Parallelism

<p align="center">
  <img src="../../../imgs/fullopd/02_triton_kl.png" alt="Vocab-Parallel Chunked Fused Triton reverse KL" width="96%" />
</p>

### Inputs, vocabulary shards, and objective

Let $`T`$ be the response prediction positions in one call, $`C`$ the token chunk size, $`P`$ the learner TP size, and $`V_p`$ the vocabulary rows per rank including padding. With CP enabled, $`T`$ counts only positions assigned to the current CP rank. Each response has a separate kernel call, so a microbatch can contain several calls.

On learner TP rank $`r`$, the inputs are:

| Tensor | Shape | Role |
|---|---|---|
| Student hidden states $`H_s`$ | `[T, d_s]` | Trainable backbone output |
| Teacher hidden states $`H_t`$ | `[T, d_t]` | Frozen, aligned to the same prediction positions |
| Student head $`W_{s,r}`$ | `[V_p, d_s]` | Trainable vocabulary shard |
| Teacher head $`W_{t,r}`$ | `[V_p, d_t]` | Frozen shard for the same token IDs |

Each TP rank receives the same hidden states; heads are sharded along the vocabulary dimension. Rank $`r`$ owns token IDs starting at $`rV_p`$, with `valid_local_vocab_size = max(0, min(V_p, V - r * V_p))`. Padding contributes neither probability mass nor gradient. Student and teacher hidden sizes may differ, but their token-to-ID mappings must match. Teacher serving TP is independent of learner TP; teacher heads are loaded to match the learner's vocabulary shards.

For one token, write raw logits as $`z_{s,v}`$ and $`z_{t,v}`$. With temperature $`\tau > 0`$:

```math
a_v = z_{s,v}/\tau,\qquad b_v = z_{t,v}/\tau,\qquad
p_v = \frac{e^{a_v}}{Z_s},\qquad q_v = \frac{e^{b_v}}{Z_t}.
```

Here $`Z_s`$ and $`Z_t`$ sum over the **entire valid vocabulary**, not one rank's shard. The primitive returns one loss per token:

```math
\ell = \tau^2 K,\qquad K = \sum_{v\in V} p_v(\log p_v-\log q_v).
```

The caller applies response loss masks and loss normalization.

### Forward: five local statistics and one TP gather

For each token chunk, two `F.linear` GEMMs compute $`H_sW_{s,r}^{\mathsf T}`$ and $`H_tW_{t,r}^{\mathsf T}`$. Only chunk-local `[C, V_p]` logits are needed. Triton then reduces the temperature-scaled logits to five statistics for every token on rank $`r`$:

```math
\begin{aligned}
m_{s,r} &= \max_{v\in V_r} a_v,
& S_{s,r} &= \sum_{v\in V_r} e^{a_v-m_{s,r}},\\
m_{t,r} &= \max_{v\in V_r} b_v,
& S_{t,r} &= \sum_{v\in V_r} e^{b_v-m_{t,r}},\\
B_r &= \sum_{v\in V_r} e^{a_v-m_{s,r}}(a_v-b_v).
\end{aligned}
```

The first four statistics recover both softmax normalizers. The fifth recovers the student-weighted logit difference needed by reverse KL. An empty vocabulary shard contributes `[-inf, 0, -inf, 0, 0]`.

All token chunks write into the local `[T, 5]` buffer. For $`P>1`$, one `all_gather_into_tensor` per call collects `[P, T, 5]` statistics on each rank. TP1 skips the collective.

Each rank then merges the gathered statistics using global maxima:

```math
M_s=\max_r m_{s,r},\qquad M_t=\max_r m_{t,r},\qquad
\alpha_{s,r}=e^{m_{s,r}-M_s},\qquad \alpha_{t,r}=e^{m_{t,r}-M_t}.
```

```math
S_s=\sum_r\alpha_{s,r}S_{s,r},\qquad
S_t=\sum_r\alpha_{t,r}S_{t,r},\qquad
\mu=\frac{\sum_r\alpha_{s,r}B_r}{S_s}.
```

Thus $`\log Z_s=M_s+\log S_s`$, $`\log Z_t=M_t+\log S_t`$, and $`\mu=\mathbb{E}_{p}[a-b]`$. The result is:

```math
K=\mu-M_s-\log S_s+M_t+\log S_t.
```

Each rank uses a different local maximum, so the sums must be rescaled before merging. The five gathered statistics recover both global normalizers and $`\mu`$ in one collective, avoiding separate max and sum collectives.

### Backward: three saved statistics and local recomputation

In addition to references to the input hidden states and head weights, autograd retains only three global scalars per token for the KL computation:

```text
student_max                  = M_s
student_sum_exp              = S_s
student_expected_difference  = mu
```

No full-response logits, probabilities, or log-probabilities are retained. Backward recomputes both local projections chunk by chunk. For upstream token gradient $`g=\partial\mathcal{L}/\partial\ell`$, the student raw-logit gradient is:

```math
G_v=\frac{\partial\mathcal{L}}{\partial z_{s,v}}
=g\,\tau\,p_v\bigl[(a_v-b_v)-\mu\bigr],\qquad
p_v=\frac{e^{a_v-M_s}}{S_s}.
```

This follows from $`\partial K/\partial a_v=p_v[(\log p_v-\log q_v)-K]`$. Substituting the forward expression cancels both log-normalizer terms, leaving $`(a_v-b_v)-\mu`$. Consequently, **teacher normalization is needed to report the forward KL but need not be saved for backward**. The factor $`\tau`$ accounts for both the $`\tau^2`$ loss scaling and the $`1/\tau`$ logit scaling.

Every quantity in $`G_v`$ is either local to the shard or saved from forward, so the KL primitive launches no backward TP collective. For each chunk, rank $`r`$ computes:

```math
dH_{s,r}=G_rW_{s,r},\qquad dW_{s,r}=G_r^{\mathsf T}H_s.
```

Head gradients accumulate across token chunks. With a compatible Megatron BF16/FP16 parameter and FP32 `main_grad` buffer, the implementation uses `wgrad_gemm_accum_fp32`, marks `grad_added_to_main_grad`, and returns a dummy gradient to trigger Megatron's DDP hook. Otherwise it accumulates and returns an ordinary weight gradient. No gradient is returned for teacher hidden states or teacher head weights. A prefetched teacher head stays leased until backward completes, since recomputation still needs it.

### Where TP communication still happens

Each vocabulary shard produces only a **partial** hidden-state gradient. The gradient entering the student backbone must be:

```math
dH_s=\sum_{r=0}^{P-1}dH_{s,r}.
```

The adapter delegates this to Megatron's autograd mappings before calling the primitive:

| Learner mode | Before the KL primitive | Backward into the backbone |
|---|---|---|
| TP1 | No TP mapping | Local $`dH_s`$ |
| TP > 1, sequence parallelism off | `copy_to_tensor_model_parallel_region` | All-reduce partial $`dH_{s,r}`$ across TP |
| TP > 1, sequence parallelism on | `gather_from_sequence_parallel_region(..., tensor_parallel_output_grad=True)` gathers token rows | Reduce-scatter partial gradients to the sequence shards |

The KL primitive launches no backward collective. Megatron still handles hidden-state gradient reduction, backbone TP/CP/PP communication, and DP gradient synchronization. Each TP rank returns the same global per-token KL without another sum across TP, and keeps its local head gradient.

CP partitions token positions independently of TP's vocabulary partition. The adapter selects the corresponding teacher rows using Zigzag CP slicing and aligns them with the student's response prediction positions. A CP rank with no response rows takes the empty-tensor path; the adapter preserves a zero-valued dependency on the backbone so distributed backward still runs. The statistics gather is only within the current learner TP group, not across CP ranks or teacher servers.

### Triton stages and memory cost

`kernel: triton` uses GEMMs for projections and gradient matrix products, Triton reductions, and a custom autograd backward. The four kernels are:

1. `_partial_reverse_kl_stats_kernel`: one program per token and 1,024-entry vocabulary block; load logits, apply temperature, and compute five FP32 partial statistics.
2. `_merge_local_reverse_kl_stats_kernel`: merge those vocabulary blocks into five statistics per token on the current rank.
3. After all token chunks and the TP gather, `_merge_global_reverse_kl_stats_kernel`: merge ranks and write the per-token KL plus the three backward statistics.
4. `_reverse_kl_grad_kernel`: recompute probabilities and produce student-logit gradients in 256-entry vocabulary blocks; padded entries get zero gradient. The gradient buffer uses the student projection dtype for the subsequent GEMMs.

The 1,024/256 vocabulary block sizes are internal kernel launch choices. They are separate from `token_chunk_size`, which controls $`C`$. Reductions use FP32 for FP16/BF16/FP32 inputs; `kernel: torch` follows the same statistics and recompute algorithm and also supports FP64 reference checks.

Per rank, temporary logits and logit gradients scale as $`O(CV_p)`$ rather than $`O(TV)`$. The forward statistics require `[T, 5]` locally and `[P, T, 5]` after gathering, plus chunk-local partial statistics. KL-specific state retained for backward is `[T, 3]`; input hidden states, head weights, and their gradient buffers are additional memory. Increasing $`C`$ makes the projection GEMMs larger but increases temporary memory. Reducing $`C`$ lowers that workspace at the cost of more GEMM/kernel launches; the number of KL statistics collectives stays unchanged. Recomputing the two projections in backward trades extra GEMMs for avoiding saved full-response logits.

### Implementation

- `slime/backends/megatron_utils/full_vocab_kl.py`: sufficient statistics, the single gather, custom autograd, and FP32 head-gradient accumulation.
- `slime/backends/megatron_utils/kernels/full_vocab_distillation.py`: Triton local/global reductions and logit-gradient kernel.
- `slime/backends/megatron_utils/distillation.py`: vocabulary-aligned teacher head loading, response/CP alignment, Megatron TP mappings, and loss reduction.

## Prerequisites

- **Environment**: Set up Slime and SGLang using the [quick start](../../../README.md#quick-start). Teacher servers must enable `--enable-return-hidden-states`.
- **Shared vocabulary**: Teacher and student token-to-ID mappings must match; `TeacherScorer` checks this at startup.
- **Supported learner settings**:
  - Set `--rollout-data-transport` to `object-store` or `nixl`; `straw` is unsupported.
  - Leave `--virtual-pipeline-model-parallel-size` unset or set it to `1`; VPP is unsupported.
  - With `--context-parallel-size > 1`, use Zigzag CP; `--allgather-cp` is unsupported.
  - Disable `--use-opd`, `--use-critic`, `--use-kl-loss`, `--kl-coef`, `--entropy-coef`, `--recompute-loss-function`, `--enable-mtp-training`, and `--use-tis`.

## Configuration

Add a top-level `distillation:` block to the YAML passed to `--sglang-config`:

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
    max_teachers_per_microbatch: 1   # 0 (disabled) | 1 | 2
    host_cache_bytes: 0              # 0 = auto budget
  teachers:
    math:
      model: teacher_math
    # Or point to an externally managed SGLang server:
    # code:
    #   url: http://10.0.0.12:30000
    #   checkpoint: /path/to/teacher-code
```

### CLI Overrides

- `--opd-rollout-schedule {batch,pipeline}`: Set `distillation.schedule`; conflicts with an explicit YAML value are rejected.
- `--opd-teacher-parallelism {auto,sequential}`: Override `distillation.parallelism`.
- `--dist-ckpt-save-thread-count N`: Set the async distributed checkpoint save thread count.

## Examples

See the [two-node, two-teacher example](../../../examples/full_vocab_mopd/README.md) for a Mooncake pipeline configuration.
