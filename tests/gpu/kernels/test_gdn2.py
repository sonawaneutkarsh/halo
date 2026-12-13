#!/usr/bin/env python
"""GDN-2 numerical parity, packed-document isolation, repeatability and warm-up on one GPU."""

import os
from functools import partial
from unittest import mock

import torch
import triton

from halo.kernels import gdn2
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

PACKED = (0, 17, 131, 513, 1024)
HEAD_SHAPES = ((16, 48, 128), (16, 32, 128), (16, 16, 128), (16, 16, 64))
INPUT_NAMES = ("q", "k", "v", "g", "b", "w", "initial_state")
RESULT_NAMES = ("output", "final_state", *(f"d_{name}" for name in INPUT_NAMES))
# Bounds on each tensor's relative Frobenius error and peak-normalized absolute error.
TOLERANCES = {torch.bfloat16: (1e-2, 2e-2), torch.float16: (2e-3, 4e-3), torch.float32: (3e-5, 1e-4)}
REPEATS = 20


def _inputs(
    device,
    dtype,
    tokens,
    key_heads,
    value_heads,
    key_dim,
    value_dim,
    documents,
    *,
    batch=1,
    state_v_first=False,
    strided=False,
    normalize=True,
    decay_dtype=torch.float32,
):
    gen = torch.Generator(device=device).manual_seed(520)

    def randn(shape):
        return torch.randn(shape, device=device, generator=gen)

    qk_shape = (batch, tokens, key_heads, key_dim)
    erase_shape = (batch, tokens, value_heads, key_dim)
    value_shape = (batch, tokens, value_heads, value_dim)
    state_shape = (value_dim, key_dim) if state_v_first else (key_dim, value_dim)
    q, k = randn(qk_shape), randn(qk_shape)
    if not normalize:
        k = k / key_dim**0.5
    v = randn(value_shape)
    g = -0.06 - 0.16 * randn(erase_shape).sigmoid()
    # Some channels pass a cumulative decay of -88 in one chunk; others retain useful history.
    g[..., ::7] *= 20
    g[..., 1::13] = -20
    b, w = randn(erase_shape).sigmoid(), randn(value_shape).sigmoid()
    args = tuple(t.to(d) for t, d in zip((q, k, v, g, b, w), (dtype,) * 3 + (decay_dtype, dtype, dtype), strict=True))
    state = randn((documents, value_heads, *state_shape)) * 0.125
    if strided:
        args = tuple(torch.stack((t, torch.zeros_like(t)), dim=-1)[..., 0] for t in args)
    cotangents = randn(value_shape), randn(state.shape)
    return (*args, state), cotangents


def _forward_backward(op, args, cotangents, *, oracle=False, **options):
    if oracle:
        args = tuple(t.to(torch.float64) for t in args)
    leaves = tuple(t.detach().requires_grad_() for t in args)
    out, state = op(*leaves[:-1], initial_state=leaves[-1], output_final_state=True, **options)
    grads = torch.autograd.grad((out, state), leaves, cotangents)
    return out.detach(), state.detach(), *grads


def _assert_parity(name, actual, reference, dtype):
    assert actual.shape == reference.shape, f"{name}: {actual.shape} != {reference.shape}"
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all(), f"{name}: non-finite values"
    fro_limit, peak_limit = TOLERANCES[dtype]
    relative, peak = fro_rel_err(actual, reference), max_abs_rel_err(actual, reference)
    assert relative <= fro_limit and peak <= peak_limit, (
        f"{name}: Frobenius relative error {relative:.3e} (limit {fro_limit}), "
        f"peak-normalized error {peak:.3e} (limit {peak_limit})"
    )


def _check_parity(device, dtype, heads, *, packed=True):
    key_heads, value_heads, key_dim = heads
    value_dim = key_dim if packed else 64
    normalize = value_heads != 32
    state_v_first = value_heads == 48 or not packed
    docs = len(PACKED) - 1 if packed else 2
    options = {
        "cu_seqlens": (
            torch.tensor(PACKED, device=device, dtype=torch.int64 if dtype == torch.bfloat16 else torch.int32)
            if packed
            else None
        ),
        "use_qk_l2norm_in_kernel": normalize,
        "state_v_first": state_v_first,
        "scale": None if packed else 0.17,
    }
    args, cotangents = _inputs(
        device,
        dtype,
        PACKED[-1] if packed else 67,
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        docs,
        batch=1 if packed else docs,
        state_v_first=state_v_first,
        strided=value_heads == 32 or not packed,
        normalize=normalize,
        decay_dtype=torch.bfloat16 if not packed else torch.float32,
    )
    want = _forward_backward(gdn2.reference_gdn2, args, cotangents, oracle=True, **options)
    got = _forward_backward(gdn2.chunk_gdn2, args, cotangents, **options)
    for name, actual, expected in zip(RESULT_NAMES, got, want, strict=True):
        _assert_parity(f"chunk {name}", actual, expected, dtype)
    out, state = gdn2.fused_recurrent_gdn2(*args[:-1], initial_state=args[-1], output_final_state=True, **options)
    _assert_parity("recurrent output", out, want[0], dtype)
    _assert_parity("recurrent state", state, want[1], dtype)


def _check_decode(device, dtype):
    args, _ = _inputs(device, dtype, 13, 16, 48, 128, 64, 2, state_v_first=True)
    cu = torch.tensor((0, 5, 13), device=device, dtype=torch.int32)
    out, state = gdn2.reference_gdn2(
        *args[:-1],
        initial_state=args[-1],
        cu_seqlens=cu,
        state_v_first=True,
        output_final_state=True,
    )
    outputs, states = [], []
    for doc, (start, end) in enumerate(((0, 5), (5, 13))):
        carried = args[-1][doc : doc + 1]
        for t in range(start, end):
            step, carried = gdn2.fused_recurrent_gdn2(
                *(x[:, t : t + 1] for x in args[:-1]),
                initial_state=carried,
                state_v_first=True,
                output_final_state=True,
            )
            outputs.append(step)
        states.append(carried)
    _assert_parity("streamed decode output", torch.cat(outputs, dim=1), out, dtype)
    _assert_parity("streamed decode state", torch.cat(states), state, dtype)


def _check_isolation(device, tokens):
    boundary = tokens // 2 + 17
    cu = torch.tensor((0, boundary, tokens), device=device, dtype=torch.int32)
    args, cotangents = _inputs(device, torch.bfloat16, tokens, 16, 16, 64, 64, 2)
    perturbed = tuple(x.clone() for x in args)
    for x in perturbed[:-1]:
        x[:, boundary:] *= 0.5
    perturbed[-1][1] *= -1
    got = _forward_backward(gdn2.chunk_gdn2, args, cotangents, cu_seqlens=cu)
    changed = _forward_backward(gdn2.chunk_gdn2, perturbed, cotangents, cu_seqlens=cu)
    assert not torch.equal(got[0][:, boundary:], changed[0][:, boundary:]), "document 2 output did not change"
    assert not torch.equal(got[2][:, boundary:], changed[2][:, boundary:]), "document 2 gradient did not change"
    for name, first, second in zip(RESULT_NAMES, got, changed, strict=True):
        first_doc = (slice(0, 1),) if name in {"final_state", "d_initial_state"} else (slice(None), slice(0, boundary))
        assert torch.isfinite(first).all() and torch.isfinite(second).all(), f"{name}: non-finite values"
        assert torch.equal(first[first_doc], second[first_doc]), f"{name}: perturbing document 2 changed document 1"


def _check_repeatability(device):
    args, cotangents = _inputs(device, torch.bfloat16, PACKED[-1], 16, 48, 128, 128, len(PACKED) - 1)
    cu = torch.tensor(PACKED, device=device, dtype=torch.int32)

    def check_runs():
        first = _forward_backward(gdn2.chunk_gdn2, args, cotangents, cu_seqlens=cu)
        for name, tensor in zip(RESULT_NAMES, first, strict=True):
            assert torch.isfinite(tensor).all(), f"{name}: non-finite values"
        for repeat in range(1, REPEATS):
            got = _forward_backward(gdn2.chunk_gdn2, args, cotangents, cu_seqlens=cu)
            for name, a, b in zip(RESULT_NAMES, got, first, strict=True):
                assert torch.equal(a, b), f"{name} differed on repeat {repeat + 1}/{REPEATS}"

    warps = gdn2._launch_warps(device)
    if torch.cuda.get_device_capability(device)[0] == 10 and warps != 4:
        # Probe the unguarded launch on Blackwell, but require exact replay on the deployed path.
        with mock.patch.object(gdn2, "_launch_warps", return_value=4):
            try:
                check_runs()
            except AssertionError as error:
                log(f"  forced four-warp Blackwell control: {error}")
            else:
                log("  forced four-warp Blackwell control: repeatable")
    log(f"  default repeatability: num_warps={warps}")
    check_runs()


def _check_warmup(device):
    launches = []

    def cache_miss(**kwargs):
        launches.append(kwargs["repr"])

    dtype = torch.bfloat16
    with mock.patch.object(triton.knobs.runtime, "jit_cache_hook", cache_miss):
        gdn2.warm_gdn2_kernels(device, dtype, 16, 48, 128, 128)
        torch.cuda.synchronize(device)
        assert launches, "warm-up reached no cold Triton specializations"
        launches.clear()
        for tokens in (512, 2048, 4096):
            for cu in (None, torch.tensor((0, 17, tokens // 2 + 1, tokens), device=device, dtype=torch.int32)):
                args, cotangents = _inputs(device, dtype, tokens, 16, 48, 128, 128, 1 if cu is None else 3)
                if cu is None:
                    leaves = tuple(t.requires_grad_() for t in args[:-1])
                    out, state = gdn2.chunk_gdn2(*leaves)
                    assert state is None
                    result = (out, *torch.autograd.grad(out, leaves, cotangents[0]))
                else:
                    result = _forward_backward(gdn2.chunk_gdn2, args, cotangents, cu_seqlens=cu)
                torch.cuda.synchronize(device)
                assert all(torch.isfinite(t).all() for t in result), "warm-up training step returned non-finite values"
                assert not launches, (
                    f"T={tokens}, packed={cu is not None}: unwarmed Triton specializations: {launches}"
                )


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="gdn2")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    with mock.patch.dict(
        os.environ, TRITON_CACHE_DIR=os.path.join(ctx.cache_dir, "triton"), TRITON_F32_DEFAULT="ieee"
    ):
        record_check(checks, "warmup_no_late_compilation", partial(_check_warmup, ctx.device))
        for dtype in (torch.bfloat16, torch.float32):
            for heads in HEAD_SHAPES:
                record_check(checks, f"parity_{dtype}_{heads}", partial(_check_parity, ctx.device, dtype, heads))
            record_check(checks, f"one_token_decode_{dtype}", partial(_check_decode, ctx.device, dtype))
        record_check(
            checks,
            "fp16_bf16_decay_dense_strided",
            partial(_check_parity, ctx.device, torch.float16, (16, 32, 128), packed=False),
        )
        for tokens in (4096, 16384):
            record_check(checks, f"packed_isolation_{tokens}", partial(_check_isolation, ctx.device, tokens))
        record_check(checks, "packed_bitwise_replay", partial(_check_repeatability, ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
