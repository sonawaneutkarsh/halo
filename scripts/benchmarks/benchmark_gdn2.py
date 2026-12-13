#!/usr/bin/env python
"""Measure native 16→48 GVA on the GDN-2 scalar-collapse case against stock FLA 0.6.0."""

import argparse
import json
import statistics
from importlib.metadata import version

import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from halo.kernels.gdn2 import chunk_gdn2, fused_recurrent_gdn2, warm_gdn2_kernels

HK, HV, DK, DV = 16, 48, 128, 128
LENGTHS = (2048, 8192, 32768)


def _measure(call, repeats):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    peak = torch.cuda.max_memory_allocated()
    return {
        "milliseconds_median": statistics.median(samples),
        "milliseconds_samples": samples,
        "vram_peak_allocated_bytes": peak,
        "vram_peak_above_live_inputs_bytes": peak - base,
    }


def _leaves(xs):
    return tuple(x.detach().requires_grad_() for x in xs)


def _training_point(device, tokens, repeats, *, channel_gates):
    rng = torch.Generator(device=device).manual_seed(612)
    dtype = torch.bfloat16
    qs = (1, tokens, HK, DK)
    vs = (1, tokens, HV, DV)
    q = torch.randn(qs, device=device, dtype=dtype, generator=rng)
    k = torch.randn(qs, device=device, dtype=dtype, generator=rng)
    v = torch.randn(vs, device=device, dtype=dtype, generator=rng)
    dy = torch.randn(vs, device=device, dtype=dtype, generator=rng)
    beta = torch.rand(vs[:-1], device=device, dtype=dtype, generator=rng)
    decay = -0.02 - torch.rand(vs[:-1], device=device, generator=rng) * 0.12
    if channel_gates:
        g = decay.unsqueeze(-1).expand(-1, -1, -1, DK).contiguous()
        b = beta.unsqueeze(-1).expand_as(g).contiguous()
        w = beta.unsqueeze(-1).expand_as(v).contiguous()
        args = _leaves((q, k, v, g, b, w))
        op = chunk_gdn2
        del beta, decay
    else:
        args = _leaves((q, k, v, decay, beta))
        op = chunk_gated_delta_rule

    def call():
        out, _ = op(*args, use_qk_l2norm_in_kernel=True)
        torch.autograd.grad(out, args, dy)

    return _measure(call, repeats)


def _decode_point(device, repeats):
    rng = torch.Generator(device=device).manual_seed(620)
    dtype = torch.bfloat16
    ks, vs, gs = (1, 1, HK, DK), (1, 1, HV, DV), (1, 1, HV, DK)
    q, k, v = (torch.randn(shape, device=device, dtype=dtype, generator=rng) for shape in (ks, ks, vs))
    g = -torch.rand(gs, device=device, generator=rng)
    b, w = (torch.rand(shape, device=device, dtype=dtype, generator=rng) for shape in (gs, vs))
    state = torch.randn((1, HV, DK, DV), device=device, generator=rng)
    def call():
        return fused_recurrent_gdn2(q, k, v, g, b, w, initial_state=state, output_final_state=True)

    return _measure(call, repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats must be at least 3")
    installed = version("flash-linear-attention")
    if installed != "0.6.0":
        raise RuntimeError(f"stock flash-linear-attention==0.6.0 is required; found {installed}")
    device = torch.device("cuda", torch.cuda.current_device())
    print(json.dumps({
        "device": torch.cuda.get_device_name(device), "fla": installed, "dtype": "bfloat16",
        "note": "Same forward recurrence at scalar-collapse inputs. GDN-2 differentiates independent channel gates; "
        "stock FLA differentiates its scalar beta and decay. Peak allocated VRAM includes live inputs.",
    }), flush=True)
    warm_gdn2_kernels(device, torch.bfloat16, HK, HV, DK, DV)
    for tokens in LENGTHS:
        for channel_gates in (True, False):
            name = "chunk_gdn2" if channel_gates else "chunk_gated_delta_rule"
            result = _training_point(device, tokens, args.repeats, channel_gates=channel_gates)
            print(json.dumps({"kernel": name, "tokens": tokens, **result}), flush=True)
    result = _decode_point(device, args.repeats)
    print(json.dumps({"kernel": "fused_recurrent_gdn2", "tokens": 1, **result}), flush=True)


if __name__ == "__main__":
    main()
