"""Compare the native GDN-2 FLA patch with explicitly expanded stock FLA on an A100."""

import argparse
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from fla.ops import gdn2

from halo.kernels.gdn2 import reference_gdn2
from scripts.benchmarks.benchmark_gdn2_ampere import (
    LENGTHS,
    SEED,
    TOLERANCES,
    _emit,
    _inputs,
    _validate,
)
from scripts.benchmarks.benchmark_gdn2_ampere_backward import _measure

HK = 16
NAMES = ("q", "k", "v", "g", "b", "w")


def _stock_expanded(q, k, v, g, b, w, **kwargs):
    repeats = v.shape[2] // q.shape[2]
    return gdn2.chunk_gdn2(
        q.repeat_interleave(repeats, dim=2), k.repeat_interleave(repeats, dim=2), v, g, b, w, **kwargs
    )


def _parity(op, backend, device):
    for dtype in TOLERANCES:
        for packed in (True, False):
            bounds = (0, 17, 98, 165) if packed else None
            data = _inputs(device, dtype, HK, 165 if packed else 67, bounds=bounds, v_first=packed)
            args = tuple(data[k].detach().requires_grad_() for k in NAMES)
            refs = tuple(t.detach().double().requires_grad_() for t in args)
            opts = {"use_qk_l2norm_in_kernel": True, "output_final_state": True, "state_v_first": packed}
            if packed:
                opts["cu_seqlens"] = data["cu_seqlens"]
                start = data["initial_state"].detach().requires_grad_()
            else:
                _, _, hv, d = data["b"].shape
                start = torch.zeros((1, hv, d, d), device=device, requires_grad=True)
            ref_start = start.detach().double().requires_grad_()
            rng = torch.Generator(device=device).manual_seed(SEED + 1)
            dy = torch.randn(data["v"].shape, dtype=dtype, device=device, generator=rng)
            ds = torch.randn(start.shape, dtype=start.dtype, device=device, generator=rng)
            ref_o, ref_s = reference_gdn2(*refs, initial_state=ref_start, **opts)
            ref_grads = torch.autograd.grad((ref_o, ref_s), (*refs, ref_start), (dy.double(), ds.double()))
            expect = (ref_o, ref_s, *ref_grads)
            out, state = op(*args, initial_state=start, **opts)
            got = (out, state, *torch.autograd.grad((out, state), (*args, start), (dy, ds)))
            labels = ("out", "state", *NAMES, "initial_state")
            dtypes = (dtype, torch.float32, *(t.dtype for t in args), torch.float32)
            for label, aa, bb, ty in zip(labels, got, expect, dtypes, strict=True):
                fro, peak = _validate(label, aa, bb, ty)
                limits = TOLERANCES[dtype]
                passed = fro <= limits[0] and peak <= limits[1]
                _emit(kind="parity", backend=backend, dtype=str(dtype), packed=packed,
                      tensor=label, fro=fro, peak=peak, passed=passed)
                if not passed:
                    raise AssertionError(f"{backend} {dtype} {label} packed={packed}: Fro={fro} peak={peak}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("stock-expanded", "native"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--bench-only", action="store_true", help="time BF16 without running the parity suite")
    args = parser.parse_args()
    if version("flash-linear-attention") != "0.6.0":
        raise RuntimeError("This benchmark requires FLA 0.6.0")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (8, 0):
        raise RuntimeError("This benchmark is pinned to A100 (SM80)")
    op = _stock_expanded if args.backend == "stock-expanded" else gdn2.chunk_gdn2
    _emit(kind="environment", backend=args.backend, device=torch.cuda.get_device_name(device),
          fla=str(Path(gdn2.__file__).resolve()), seed=SEED, parity_skipped=args.bench_only)
    if not args.bench_only:
        _parity(op, args.backend, device)
    if args.check_only:
        return
    for tokens in LENGTHS:
        data = _inputs(device, torch.bfloat16, HK, tokens)
        leaves = tuple(data[k].detach().requires_grad_() for k in NAMES)
        rng = torch.Generator(device=device).manual_seed(SEED + 1)
        dy = torch.randn(data["v"].shape, dtype=torch.bfloat16, device=device, generator=rng)
        for backward_only in (False, True):
            timing = "backward_only" if backward_only else "forward_backward"
            _emit(kind="warming", backend=args.backend, tokens=tokens, timing=timing)
            measurements = _measure({args.backend: op}, leaves, dy, device, backward_only=backward_only,
                                    warmup=5, repeats=10)
            ms, peaks, live = measurements[args.backend]
            _emit(kind="latency", backend=args.backend, tokens=tokens, timing=timing, milliseconds_median=median(ms),
                  peak_allocated_bytes=max(peaks),
                  peak_above_live_bytes=max(p - b for p, b in zip(peaks, live, strict=True)), samples=ms)


if __name__ == "__main__":
    main()
