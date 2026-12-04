# Full-Vocabulary OPD Benchmarks

Results from 24 cases across four frameworks, plus InfiX production MOPD loss history.

## Files

- [data/summary.csv](data/summary.csv): 24-case step-time, phase breakdown, and peak learner memory summary.
- [data/loss_history.csv](data/loss_history.csv): 95-step total and weighted reverse KL history from production MOPD training of InfiX models ([technical report](https://arxiv.org/abs/2611.41324)). `T1–T9` are anonymized model labels; **T7 is the student model**.
- [plot_results.py](plot_results.py): writes loss, speed, and breakdown figures to [`imgs/fullopd/`](../../imgs/fullopd/).
- [verify_results.py](verify_results.py): validates CSV completeness, phase sums, and anonymization.

Run from the repository root:

```bash
python experiments/full_vocab_benchmarks/verify_results.py
python experiments/full_vocab_benchmarks/plot_results.py
```

## Setup

- **Hardware:** 2 nodes × 8× NVIDIA H800 80GB GPUs.
- **Models & precision:** `Qwen/Qwen3-4B` student, `Qwen/Qwen3-8B` teachers, BF16.
- **Prompts:** fixed prompts from OpenR1-Math-220k and Magicoder-OSS-Instruct-75K.
- **Lengths & batches:** 4K = `4,096` generated tokens at batch 64; 32K = `32,768` tokens at batch 32. EOS ignored.
- **Training:** static microbatch 1, sequence parallel 2 for 4K and 4 for 32K; LR = 0 with forward/backward, optimizer step, and weight sync.
- **Serving:** TP2, BF16, memory fraction 0.4, max running requests 32, student decode graph max batch 32.

## Layouts

- **Matched `8+8`** (FullOPD, Slime sampled, verl sampled): 8 learner/student GPUs (4× TP2 student replicas) + 8 dedicated teacher GPUs (4 TP2 replicas total, split `4 / 2 / 1` per teacher at `N = 1 / 2 / 4`). FullOPD and Slime use Megatron/CP; verl uses FSDP2/Ulysses.
- **Native shared-16** (KDFlow): all 16 GPUs shared across phases—8× TP2 student replicas, 8× TP2 replicas per teacher (sequential wake → score → sleep), and 16-GPU FSDP2/Ring learner.
- **Multi-teacher routing:** each sample routes evenly to one teacher (`row_idx % N`); all teacher services serve the same 8B checkpoint.
