#!/usr/bin/env python3
"""Check the FROST-derived Ampere forward and time matched public GDN-2 calls."""

import argparse
import json
from functools import partial
from importlib import import_module
from importlib.metadata import version
from statistics import median

import torch

from halo.kernels.gdn2 import chunk_gdn2, reference_gdn2
from halo.kernels.gdn2_ampere import chunk_gdn2_ampere

D = 128
HV = 48
LENGTHS = (2048, 8192, 32768)
SEED = 612
TOLERANCES = {
    torch.bfloat16: (1e-2, 2e-2),
    torch.float32: (3e-5, 1e-4),
}


def _emit(**record):
    print(json.dumps(record), flush=True)


def _inputs(device, dtype, hk, tokens, *, batch=1, bounds=None, v_first=False, normalize=True, stress=False):
    rng = torch.Generator(device=device).manual_seed(SEED)
    qs = (batch, tokens, hk, D)
    vs = (batch, tokens, HV, D)

    def normal(shape, ty=dtype):
        return torch.randn(shape, device=device, dtype=ty, generator=rng)

    def uniform(shape, ty=dtype):
        return torch.rand(shape, device=device, dtype=ty, generator=rng)

    q, k = normal(qs), normal(qs)
    if not normalize:
        k = k * D**-0.5
    g = -0.02 - 0.12 * uniform(vs, torch.float32)
    if stress:
        g[..., ::7] *= 20
        g[..., 1::13] = -20
    data = {"q": q, "k": k, "v": normal(vs), "g": g, "b": uniform(vs), "w": uniform(vs)}
    if bounds is not None:
        data["cu_seqlens"] = torch.tensor(bounds, dtype=torch.int32, device=device)
    if bounds is not None or batch > 1:
        docs = len(bounds) - 1 if bounds is not None else batch
        state = 0.125 * normal((docs, HV, D, D), torch.float32)
        data["initial_state"] = state.transpose(-1, -2).contiguous() if v_first else state
    return data


def _validate(name, actual, expected, dtype, *, check_dtype=True):
    if actual is None or actual.shape != expected.shape:
        shape = None if actual is None else tuple(actual.shape)
        raise AssertionError(f"{name}: got shape {shape}, expected {tuple(expected.shape)}")
    if check_dtype and actual.dtype != dtype:
        raise AssertionError(f"{name}: got {actual.dtype}, expected {dtype}")
    if not torch.isfinite(actual).all().item() or not torch.isfinite(expected).all().item():
        raise AssertionError(f"{name}: non-finite values")
    delta = (actual.double() - expected).flatten()
    norm = torch.linalg.vector_norm
    fro = (norm(delta) / norm(expected)).item()
    peak = (delta.abs().max() / expected.abs().max()).item()
    return fro, peak


def _check_result(label, result, reference, dtype, *, check_dtype=True):
    fro_limit, peak_limit = TOLERANCES[dtype]
    for name, actual, expected, want_dtype in zip(
        ("output", "final_state"), result, reference, (dtype, torch.float32), strict=True,
    ):
        if expected is None:
            if actual is not None:
                raise AssertionError(f"{label}/{name}: expected None")
            continue
        fro, peak = _validate(f"{label}/{name}", actual, expected, want_dtype, check_dtype=check_dtype)
        passed = fro <= fro_limit and peak <= peak_limit
        _emit(kind="parity", case=label, tensor=name, fro=fro, peak=peak, fro_limit=fro_limit,
              peak_limit=peak_limit, passed=passed)
        if not passed:
            raise AssertionError(f"{label}/{name}: relative Frobenius {fro:.4g}, peak-normalized max {peak:.4g}")


def _check_frost(frost, device):
    for dtype in TOLERANCES:
        for hk in (48, 16):
            for packed in (True, False):
                bounds = (0, 17, 98, 165) if packed else None
                data = _inputs(
                    device, dtype, hk, 165 if packed else 67, batch=1 if packed else 2,
                    bounds=bounds, v_first=packed, normalize=packed, stress=packed,
                )
                data.update(
                    state_v_first=packed, use_qk_l2norm_in_kernel=packed,
                    scale=None if packed else 0.17, output_final_state=True,
                )
                reference = reference_gdn2(**data, dtype=torch.float64)
                variant = "packed_VK_stress" if packed else "dense_KV_no_norm"
                _check_result(f"frost_ieee_{hk}to{HV}_{dtype}_{variant}", frost(**data), reference, dtype)
                if dtype == torch.bfloat16:
                    got = frost(**data, use_bf16_tensor_cores=True)
                    _check_result(f"frost_bf16_mma_{hk}to{HV}_{variant}", got, reference, dtype)


def _public_fla(spec):
    installed = version("flash-linear-attention")
    if installed != "0.6.0":
        raise RuntimeError(f"Expected stock flash-linear-attention==0.6.0, got {installed}")
    module, sep, symbol = spec.partition(":")
    if not sep or not module.startswith("fla.ops.") or not symbol or symbol.startswith("_"):
        raise ValueError("--fla-op must identify a public fla.ops.*:symbol")
    return getattr(import_module(module), symbol)


def _measure(calls, device, *, warmup, repeats):
    for call in calls.values():
        for _ in range(warmup):
            call()
        torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    ops = tuple(calls)
    samples = {name: [] for name in ops}
    peak = dict.fromkeys(ops, 0)
    for rep in range(repeats):
        turn = rep % len(ops)
        for name in (*ops[turn:], *ops[:turn]):
            torch.cuda.reset_peak_memory_stats(device)
            start.record()
            result = calls[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
            peak[name] = max(peak[name], torch.cuda.max_memory_allocated(device))
            del result
    return samples, peak


def _bench(frost, fla, device, *, warmup, repeats):
    dtype = torch.bfloat16
    local = {"frost_ieee": frost, "frost_bf16_mma": partial(frost, use_bf16_tensor_cores=True), "halo": chunk_gdn2}
    matched = {**local, "fla_0.6.0": fla}
    # Confirm the short dense black-box calls implement the same recurrence before comparing latencies.
    short = _inputs(device, dtype, 48, 131)
    short.update(use_qk_l2norm_in_kernel=True, output_final_state=False)
    expected = reference_gdn2(**short, dtype=torch.float64)
    for name, op in matched.items():
        _check_result(f"matched_smoke_{name}", op(**short), expected, dtype)
    del short, expected
    for hk, ops in ((48, matched), (16, local)):
        for tokens in LENGTHS:
            data = _inputs(device, dtype, hk, tokens)
            data.update(use_qk_l2norm_in_kernel=True, output_final_state=False)
            calls = {name: partial(op, **data) for name, op in ops.items()}
            print(f"Warming {tuple(calls)} at {hk}→{HV}, T={tokens}", flush=True)
            times, peak = _measure(calls, device, warmup=warmup, repeats=repeats)
            for name, samples in times.items():
                _emit(kind="latency", case="matched" if hk == HV else "native_gva", implementation=name,
                      tokens=tokens, batch=1, hk=hk, hv=HV, dk=D, dv=D, dtype=str(dtype), g_dtype="torch.float32",
                      packed=False, normalize=True, final_state=False, milliseconds_median=median(samples),
                      milliseconds_samples=samples, vram_peak_allocated_bytes=peak[name])
            del calls, data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("all", "check", "bench"), default="all")
    p.add_argument("--device", type=int, default=0, help="visible CUDA device index")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--fla-op", default="fla.ops.gdn2:chunk_gdn2", help="public stock FLA module:symbol")
    args = p.parse_args()
    if args.warmup < 1 or args.repeats < 3:
        p.error("need at least one warm-up and three timed samples per implementation")
    frost = chunk_gdn2_ampere
    fla = _public_fla(args.fla_op) if args.mode != "check" else None
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device), torch.no_grad():
        _emit(kind="environment", device=torch.cuda.get_device_name(device),
              capability=torch.cuda.get_device_capability(device), torch=torch.__version__, cuda=torch.version.cuda,
              seed=SEED, mode=args.mode, fla_op=args.fla_op if fla is not None else None,
              warmup=args.warmup, repeats=args.repeats, timing="CUDA events around public call; no CUDA graph")
        if args.mode != "bench":
            _check_frost(frost, device)
        if fla is not None:
            _bench(frost, fla, device, warmup=args.warmup, repeats=args.repeats)


if __name__ == "__main__":
    main()
