#!/usr/bin/env python3
"""Check GDN-2 training parity and time A100 forward/backward and backward-only."""

import argparse
from functools import partial
from statistics import median

import torch

from halo.kernels.gdn2 import chunk_gdn2, reference_gdn2
from halo.kernels.gdn2_ampere import chunk_gdn2_ampere
from scripts.benchmarks.benchmark_gdn2_ampere import (
    HV,
    LENGTHS,
    SEED,
    TOLERANCES,
    D,
    _emit,
    _inputs,
    _public_fla,
    _validate,
)

INPUT_NAMES = ("q", "k", "v", "g", "b", "w")
DTYPE = torch.bfloat16
PACKED_BOUNDS = (0, 17, 98, 165)


def _leaves(data, names):
    return tuple(data[name].detach().requires_grad_() for name in names)


def _forward_backward(op, data, cotangents, *, oracle=False, **options):
    names = (*INPUT_NAMES, "initial_state")
    inputs = _leaves(data, names)
    if oracle:
        inputs = tuple(t.detach().to(torch.float64).requires_grad_() for t in inputs)
        cotangents = tuple(t.to(torch.float64) for t in cotangents)
    out, state = op(*inputs[:-1], initial_state=inputs[-1], output_final_state=True, **options)
    grads = torch.autograd.grad((out, state), inputs, cotangents)
    return out.detach(), state.detach(), *grads


def _check_case(label, ops, device, hk, tokens, *, bounds=None):
    state_v_first = bounds is not None
    data = _inputs(device, DTYPE, hk, tokens, bounds=bounds, v_first=state_v_first, stress=state_v_first)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    if "initial_state" not in data:
        data["initial_state"] = 0.125 * torch.randn((1, HV, D, D), dtype=torch.float32, device=device, generator=rng)
    cotangents = tuple(
        torch.randn(data[key].shape, dtype=data[key].dtype, device=device, generator=rng)
        for key in ("v", "initial_state")
    )
    options = {"use_qk_l2norm_in_kernel": True}
    if bounds is not None:
        options.update(cu_seqlens=data["cu_seqlens"], state_v_first=state_v_first)
    want = _forward_backward(reference_gdn2, data, cotangents, oracle=True, **options)
    names = ("output", "final_state", *(f"d_{name}" for name in (*INPUT_NAMES, "initial_state")))
    dtypes = (DTYPE, torch.float32, *(data[name].dtype for name in (*INPUT_NAMES, "initial_state")))
    fro_limit, peak_limit = TOLERANCES[DTYPE]
    for name, op in ops.items():
        got = _forward_backward(op, data, cotangents, **options)
        for tensor, actual, expected, dtype in zip(names, got, want, dtypes, strict=True):
            fro, peak = _validate(f"{label}/{name}/{tensor}", actual, expected, dtype)
            passed = fro <= fro_limit and peak <= peak_limit
            _emit(kind="parity", case=label, implementation=name, tensor=tensor, hk=hk, hv=HV,
                  tokens=tokens, packed=bounds is not None, fro=fro, peak=peak,
                  fro_limit=fro_limit, peak_limit=peak_limit, passed=passed)
            if not passed:
                raise AssertionError(
                    f"{label}/{name}/{tensor}: relative Frobenius {fro:.4g}, peak-normalized max {peak:.4g}"
                )


def _forward(op, inputs):
    out, state = op(*inputs, use_qk_l2norm_in_kernel=True, output_final_state=False)
    if state is not None:
        raise AssertionError("performance case requested no final state")
    return out


def _check_matched(ops, device):
    data = _inputs(device, DTYPE, HV, 131)
    args = _leaves(data, INPUT_NAMES)
    refs = tuple(t.detach().double().requires_grad_() for t in args)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    dy = torch.randn(args[2].shape, dtype=DTYPE, device=device, generator=rng)
    ref = _forward(reference_gdn2, refs)
    expected = (ref.detach(), *torch.autograd.grad(ref, refs, dy.double()))
    for name, op in ops.items():
        out = _forward(op, args)
        result = (out.detach(), *torch.autograd.grad(out, args, dy))
        for label, actual, reference, dtype in zip(
            ("output", *INPUT_NAMES), result, expected, (DTYPE, *(a.dtype for a in args)), strict=True,
        ):
            fro, peak = _validate(f"matched/{name}/{label}", actual, reference, dtype)
            passed = fro <= TOLERANCES[DTYPE][0] and peak <= TOLERANCES[DTYPE][1]
            _emit(kind="parity", case="matched", implementation=name, tensor=label, fro=fro, peak=peak,
                  passed=passed)
            if not passed:
                raise AssertionError(
                    f"matched/{name}/{label}: Frobenius {fro:.4g}, peak-normalized max {peak:.4g}"
                )


def _measure(ops, inputs, dy, device, *, backward_only, warmup, repeats):
    for op in ops.values():
        for _ in range(warmup):
            torch.autograd.grad(_forward(op, inputs), inputs, dy)
        torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    names = tuple(ops)
    records = {name: ([], [], []) for name in ops}
    for rep in range(repeats):
        turn = rep % len(names)
        for name in (*names[turn:], *names[:turn]):
            if backward_only:
                out = _forward(ops[name], inputs)
                # Complete graph construction before resetting the peak or recording the timed event.
                torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            live = torch.cuda.memory_allocated(device)
            start.record()
            if not backward_only:
                out = _forward(ops[name], inputs)
            grads = torch.autograd.grad(out, inputs, dy)
            end.record()
            end.synchronize()
            times, peaks, baselines = records[name]
            times.append(start.elapsed_time(end))
            peaks.append(torch.cuda.max_memory_allocated(device))
            baselines.append(live)
            del out, grads
    return records


def _bench(ops, device, hk, *, warmup, repeats):
    for tokens in LENGTHS:
        inputs = _leaves(_inputs(device, DTYPE, hk, tokens), INPUT_NAMES)
        rng = torch.Generator(device=device).manual_seed(SEED + 1)
        dy = torch.randn(inputs[2].shape, device=device, dtype=DTYPE, generator=rng)
        for backward_only in (False, True):
            timing = "backward_only" if backward_only else "forward_backward"
            _emit(kind="warming", implementations=tuple(ops), timing=timing, hk=hk, hv=HV, tokens=tokens)
            records = _measure(ops, inputs, dy, device, backward_only=backward_only, warmup=warmup, repeats=repeats)
            for name, (times, peaks, baselines) in records.items():
                _emit(kind="latency", case="matched" if hk == HV else "native_gva", implementation=name,
                      timing=timing, tokens=tokens, batch=1, hk=hk, hv=HV, dk=D, dv=D, dtype=str(DTYPE),
                      g_dtype="torch.float32", independent_channel_gates=True, packed=False, normalize=True,
                      initial_state=False, final_state=False, milliseconds_median=median(times),
                      milliseconds_samples=times, vram_peak_allocated_bytes=max(peaks),
                      vram_peak_allocated_samples_bytes=peaks, vram_live_at_start_samples_bytes=baselines,
                      vram_peak_above_live_at_start_bytes=max(p - b for p, b in zip(peaks, baselines, strict=True)))
        del inputs, dy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="visible A100 CUDA device index")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--check-only", action="store_true", help="run parity checks and skip timing")
    parser.add_argument("--layout", choices=("all", "matched", "native"), default="all")
    args = parser.parse_args()
    if args.warmup < 1:
        parser.error("need at least one warm-up")
    device = torch.device("cuda", args.device)
    with torch.cuda.device(device), torch.enable_grad():
        name = torch.cuda.get_device_name(device)
        capability = torch.cuda.get_device_capability(device)
        if "A100" not in name or capability != (8, 0):
            raise RuntimeError(f"Expected an Ampere A100 (SM80); got {name} with capability {capability}")
        fla = _public_fla("fla.ops.gdn2:chunk_gdn2") if args.layout != "native" else None
        pilot = partial(chunk_gdn2_ampere, use_bf16_tensor_cores=True)
        local = {"ampere_bf16_mma": pilot, "halo_cleanroom": chunk_gdn2}
        matched = {**local, "fla_0.6.0": fla}
        _emit(kind="environment", device=name, capability=capability, torch=torch.__version__, cuda=torch.version.cuda,
              seed=SEED, cotangent_seed=SEED + 1, warmup=args.warmup, repeats=10, stock_fla="0.6.0",
              check_only=args.check_only, timing="CUDA events; fresh graph per rep; no CUDA graph capture",
              memory="PyTorch allocated bytes; backward-only includes the live forward graph, not its transient peak")
        configs = ((HV, matched), (16, local)) if args.layout == "all" else (
            (HV, matched) if args.layout == "matched" else (16, local),
        )
        for hk, ops in configs:
            _check_case("packed_VK_stress", local, device, hk, PACKED_BOUNDS[-1], bounds=PACKED_BOUNDS)
            if hk == HV:
                _check_matched(ops, device)
            if not args.check_only:
                _bench(ops, device, hk, warmup=args.warmup, repeats=10)


if __name__ == "__main__":
    main()
