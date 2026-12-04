#!/usr/bin/env python3
"""Numerical verification probe for chunked full-vocabulary reverse KL.

Compares forward KL values and gradients (dL/dH_s, dL/dW_s) against a full FP32
PyTorch reference across heterogeneous student/teacher hidden dimensions and
padded vocabularies.
"""

import argparse

import torch
import torch.nn.functional as F

from slime.backends.megatron_utils.full_vocab_kl import _vocab_parallel_fused_linear_reverse_kl


def reference_reverse_kl(h_s, h_t, w_s, w_t, valid_vocab, temperature):
    s_logits = F.linear(h_s.float(), w_s[:valid_vocab].float()) / temperature
    t_logits = F.linear(h_t.float(), w_t[:valid_vocab].float()) / temperature
    s_logp = F.log_softmax(s_logits, dim=-1)
    t_logp = F.log_softmax(t_logits, dim=-1)
    kl = (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)
    return kl * (temperature * temperature)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--student-hidden", type=int, default=2560)
    parser.add_argument("--teacher-hidden", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--padded-vocab-size", type=int, default=152064)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (args.dtype == "bf16" and device.type == "cuda") else torch.float32
    torch.manual_seed(0)

    h_s_base = torch.randn(args.tokens, args.student_hidden, device=device, dtype=dtype) * 0.2
    h_t = torch.randn(args.tokens, args.teacher_hidden, device=device, dtype=dtype) * 0.2
    w_s_base = torch.randn(args.padded_vocab_size, args.student_hidden, device=device, dtype=dtype) * 0.05
    w_t = torch.randn(args.padded_vocab_size, args.teacher_hidden, device=device, dtype=dtype) * 0.05

    h_s_ref = h_s_base.detach().clone().requires_grad_(True)
    w_s_ref = w_s_base.detach().clone().requires_grad_(True)
    kl_ref = reference_reverse_kl(h_s_ref, h_t, w_s_ref, w_t, args.vocab_size, args.temperature)
    kl_ref.mean().backward()

    impls = ["torch", "triton"] if device.type == "cuda" else ["torch"]
    for impl in impls:
        h_s = h_s_base.detach().clone().requires_grad_(True)
        w_s = w_s_base.detach().clone().requires_grad_(True)
        kl = _vocab_parallel_fused_linear_reverse_kl(
            h_s, h_t, w_s, w_t, args.temperature, args.vocab_size, args.chunk_size, None, 1, implementation=impl
        )
        kl.mean().backward()
        kl_err = (kl.float() - kl_ref.float()).abs().max().item()
        dh_err = (h_s.grad.float() - h_s_ref.grad.float()).abs().max().item()
        dw_err = (w_s.grad.float() - w_s_ref.grad.float()).abs().max().item()
        print(f"[{impl}] device={device.type} dtype={dtype} max_abs_err: kl={kl_err:.3e} dH={dh_err:.3e} dW={dw_err:.3e}")


if __name__ == "__main__":
    main()
