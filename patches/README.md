# Patches

This directory contains the two patches that add FullOPD to upstream Slime and SGLang.

## Slime (`slime-fullopd.patch`)

[`slime-fullopd.patch`](slime-fullopd.patch) applies cleanly on top of upstream [`THUDM/slime`](https://github.com/THUDM/slime) commit [`e3b669fd`](https://github.com/THUDM/slime/commit/e3b669fd1919b12e9c30749cbb11becfd6a271ce) and brings in:

- Learner and rollout integration for Full-Vocab MOPD
- Unit tests (`tests/test_full_vocab_kl.py`, etc.) and runnable recipes (`examples/full_vocab_mopd/`)
- Configuration docs and Docker build wiring for the companion SGLang patch

To use with a newer Slime revision, check for API changes and rebase as needed.

## SGLang (`sglang-fullopd.patch`)

[`sglang-fullopd.patch`](sglang-fullopd.patch) targets SGLang `v0.5.21` and adds response-aligned hidden-state export plus Mooncake `hard_pin` transport for teacher engines.

- **Docker builds:** already bundled inside `slime-fullopd.patch` at `docker/patch/v0.5.21/sglang-mopd-full-vocab.patch` and applied automatically after Slime's standard SGLang patches.
- **Existing environments:** apply `sglang-fullopd.patch` directly to your SGLang `v0.5.21` checkout after Slime's standard patches.
