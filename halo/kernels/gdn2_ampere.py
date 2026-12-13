# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# This product includes software developed at NVIDIA CORPORATION (https://www.nvidia.com/).
# Adapted from cudnn-frontend 31c47f973929a95b2d1b451017acd6ea8141ab5f, FROST GDN-2 prefill.
# The modification replaces CuTe DSL and Blackwell-specific scheduling with Triton for SM80.
"""Ampere GDN-2 forward: prepare WY operands, then carry state and emit outputs."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_SUBTILE = 16
_VALUE_TILE = 32
_WARPS = 4


@triton.jit
def _tile_bounds(CU, Bounds, BT: tl.constexpr):
    doc = tl.program_id(0)
    start, stop = tl.load(CU + doc), tl.load(CU + doc + 1)
    slot = start // BT + doc
    for tile in range(tl.cdiv(stop - start, BT)):
        begin = start + tile * BT
        tl.store(Bounds + (slot + tile) * 2, begin)
        tl.store(Bounds + (slot + tile) * 2 + 1, tl.minimum(begin + BT, stop))


@triton.jit
def _decay_operands(
    Bounds, Q, Key, G, B, Prefix, QEntry, KExit, UEntry, DExit,
    HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    stop = tl.load(Bounds + frame // HV * 2 + 1)
    if stop > start:
        r = tl.arange(0, BT)
        d = tl.program_id(1) * BK + tl.arange(0, BK)
        h = frame % HV
        query_head = h // (HV // HK)
        mask = start + r[:, None] < stop
        qk = ((start + r[:, None]) * HK + query_head) * K + d[None, :]
        key_gate = ((start + r[:, None]) * HV + h) * K + d[None, :]
        q = tl.load(Q + qk, mask, 0.0)
        k = tl.load(Key + qk, mask, 0.0)
        g = tl.load(G + key_gate, mask, 0.0)
        b = tl.load(B + key_gate, mask, 0.0)
        prefix = tl.cumsum(g, 0)
        # Padded rows add no log decay; the inclusive sum at BT-1 is the tile's exit.
        last = tl.sum(tl.where(r[:, None] == BT - 1, prefix, 0.0), 0)
        entry = tl.exp(prefix)
        exit_decay = tl.exp(tl.minimum(last[None, :] - prefix, 0.0))
        off = (frame * BT + r[:, None]) * K + d[None, :]
        tl.store(Prefix + off, prefix)
        tl.store(QEntry + off, q * entry)
        tl.store(KExit + off, k * exit_decay)
        tl.store(UEntry + off, (b * k) * entry)
        tl.store(DExit + frame * K + d, tl.exp(last))


@triton.jit
def _causal_tiles(
    Bounds, Q, Key, B, Prefix, Erase, Readout,
    HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, BT: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1)
    start = tl.load(Bounds + frame // HV * 2)
    stop = tl.load(Bounds + frame // HV * 2 + 1)
    if stop > start:
        j = tl.arange(0, BT)
        d = tl.arange(0, K)
        h = frame % HV
        query_head = h // (HV // HK)
        qk = ((start + row) * HK + query_head) * K + d
        q = tl.load(Q + qk, start + row < stop, 0.0)
        k = tl.load(Key + qk, start + row < stop, 0.0)
        b = tl.load(B + ((start + row) * HV + h) * K + d, start + row < stop, 0.0)
        src = ((start + j[:, None]) * HK + query_head) * K + d[None, :]
        key = tl.load(Key + src, start + j[:, None] < stop, 0.0)
        ptr = Prefix + frame * BT * K
        gr = tl.load(ptr + row * K + d)
        gj = tl.load(ptr + j[:, None] * K + d[None, :])
        carried_key = key * tl.exp(tl.minimum(gr[None, :] - gj, 0.0))
        a = tl.sum(carried_key * (b * k)[None, :], 1)
        r = tl.sum(carried_key * q[None, :], 1)
        addr = (frame * BT + row) * BT + j
        tl.store(Erase + addr, tl.where(j < row, a, 0.0))
        tl.store(Readout + addr, tl.where(j <= row, r, 0.0))


@triton.jit
def _prepare_wy(
    Bounds, Erase, UEntry, V, W, SolvedErase, SolvedWrite, FullErase,
    HV: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BF: tl.constexpr,
    SAVE_FULL: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    feature_block = tl.program_id(1)
    start = tl.load(Bounds + frame // HV * 2)
    stop = tl.load(Bounds + frame // HV * 2 + 1)
    if stop > start:
        r = tl.arange(0, BT)
        f = tl.arange(0, BF)
        vidx = (feature_block - K // BF) * BF + f
        # The two right hand sides share a unit triangular factor and can be solved in parallel.
        if feature_block < K // BF:
            kidx = feature_block * BF + f
            ptr = (frame * BT + r[:, None]) * K + kidx[None, :]
            rhs = tl.load(UEntry + ptr)
        else:
            ptr = ((start + r[:, None]) * HV + frame % HV) * D + vidx[None, :]
            valid = start + r[:, None] < stop
            rhs = tl.load(V + ptr, valid, 0.0) * tl.load(W + ptr, valid, 0.0)
        for i in range(BT - 1):
            row = tl.sum(tl.where(r[:, None] == i, rhs, 0.0), 0)
            a = tl.load(Erase + (frame * BT + r) * BT + i)
            rhs -= a[:, None] * row[None, :]
        if feature_block < K // BF:
            tl.store(SolvedErase + ptr, rhs)
            if SAVE_FULL:
                tl.store(FullErase + ptr, rhs)
        else:
            out = (frame * BT + r[:, None]) * D + vidx[None, :]
            tl.store(SolvedWrite + out, rhs)


@triton.jit(do_not_specialize=["scale"])
def _carry_tiles(
    CU, QEntry, KExit, DExit, SolvedErase, SolvedWrite, Readout, Initial, Final, Out, States, Writes, scale,
    HV: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    BF16_MMA: tl.constexpr, SAVE: tl.constexpr,
):
    doc, head, block_v = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start, stop = tl.load(CU + doc), tl.load(CU + doc + 1)
    slot = start // BT + doc
    t, d = tl.arange(0, BT), tl.arange(0, K)
    v = block_v * BV + tl.arange(0, BV)
    state_addr = ((doc.to(tl.int64) * HV + head) * K + d[:, None]) * D + v[None, :]
    state = tl.load(Initial + state_addr)
    for i in range(tl.cdiv(stop - start, BT)):
        frame = (slot + i) * HV + head
        base = start + i * BT
        kp = (frame * BT + t[:, None]) * K + d[None, :]
        vp = (frame * BT + t[:, None]) * D + v[None, :]
        q = tl.load(QEntry + kp)
        k = tl.load(KExit + kp)
        y = tl.load(SolvedErase + kp)
        u = tl.load(SolvedWrite + vp)
        r = tl.load(Readout + (frame * BT + t[:, None]) * BT + t[None, :])
        decay = tl.load(DExit + frame * K + d)
        # Only the matmul operands are narrowed. The solved write and carried state stay fp32.
        state_operand = state.to(tl.bfloat16) if BF16_MMA else state
        pseudo_write = u - tl.dot(y, state_operand, input_precision="ieee", out_dtype=tl.float32)
        write_operand = pseudo_write.to(tl.bfloat16) if BF16_MMA else pseudo_write
        if SAVE:
            tl.store(States + (frame * K + d[:, None]) * D + v[None, :], state)
            tl.store(Writes + vp, write_operand)
        read = tl.dot(q, state_operand, input_precision="ieee", out_dtype=tl.float32)
        read = tl.dot(r, write_operand, acc=read, input_precision="ieee", out_dtype=tl.float32)
        dest = ((base + t[:, None]) * HV + head) * D + v[None, :]
        tl.store(Out + dest, read * scale, base + t[:, None] < stop)
        state = tl.dot(
            tl.trans(k), write_operand, acc=state * decay[:, None], input_precision="ieee", out_dtype=tl.float32,
        )
    tl.store(Final + state_addr, state)




@triton.jit
def _amp_inverse(Bounds, Erase, Inverse, HV: tl.constexpr, BT: tl.constexpr):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    end = tl.load(Bounds + frame // HV * 2 + 1)
    if end > start:
        r = tl.arange(0, BT)
        addr = (frame * BT + r[:, None]) * BT + r[None, :]
        rhs = (r[:, None] == r[None, :]).to(tl.float32)
        for i in range(BT - 1):
            row = tl.sum(tl.where(r[:, None] == i, rhs, 0.0), 0)
            column = tl.load(Erase + (frame * BT + r) * BT + i)
            rhs -= column[:, None] * row[None, :]
        tl.store(Inverse + addr, rhs)


@triton.jit(do_not_specialize=["scale"])
def _amp_tile_boundary(
    Bounds, Q, Key, B, G, S, DS, P, DZ, DO, DQEntry, DUEntry, DKExit, DGEdge, scale,
    HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, BF16_MMA: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    end = tl.load(Bounds + frame // HV * 2 + 1)
    if end > start:
        t = tl.arange(0, BT)
        d = tl.program_id(1) * BK + tl.arange(0, BK)
        head = frame % HV
        mask = start + t[:, None] < end
        qk = ((start + t[:, None]) * HK + head // (HV // HK)) * K + d[None, :]
        key_gate = ((start + t[:, None]) * HV + head) * K + d[None, :]
        q = tl.load(Q + qk, mask, 0.0)
        k = tl.load(Key + qk, mask, 0.0)
        b = tl.load(B + key_gate, mask, 0.0)
        dq, du, dk = (tl.zeros((BT, BK), tl.float32), tl.zeros((BT, BK), tl.float32), tl.zeros((BT, BK), tl.float32))
        carry = tl.zeros((BK,), tl.float32)
        for j in range(D // BV):
            v = j * BV + tl.arange(0, BV)
            sp = (frame * K + d[:, None]) * D + v[None, :]
            state = tl.load(S + sp)
            ds = tl.load(DS + sp)
            state_operand = state.to(tl.bfloat16).to(tl.float32) if BF16_MMA else state
            pv = (frame * BT + t[:, None]) * D + v[None, :]
            p = tl.load(P + pv).to(tl.float32)
            dz = tl.load(DZ + pv)
            do = tl.load(DO + ((start + t[:, None]) * HV + head) * D + v[None, :], mask, 0.0) * scale
            dq = tl.dot(do, tl.trans(state_operand), acc=dq, input_precision="ieee", out_dtype=tl.float32)
            du = tl.dot(dz, tl.trans(state_operand), acc=du, input_precision="ieee", out_dtype=tl.float32)
            dk = tl.dot(p, tl.trans(ds), acc=dk, input_precision="ieee", out_dtype=tl.float32)
            carry += tl.sum(ds * state, 1)
        off = (frame * BT + t[:, None]) * K + d[None, :]
        g = tl.load(G + off)
        ge = tl.load(G + (frame * BT + BT - 1) * K + d)
        entry = tl.exp(g)
        exit = tl.exp(tl.minimum(ge[None, :] - g, 0.0))
        dq, du, dk = dq * entry, -du * entry, dk * exit
        tl.store(DQEntry + off, dq)
        tl.store(DUEntry + off, du)
        tl.store(DKExit + off, dk)
        entry_grad = tl.cumsum(tl.where(mask, dq * q + du * (k * b), 0.0), 0, reverse=True)
        exit_grad = tl.cumsum(tl.where(mask, dk * k, 0.0), 0)
        previous = tl.broadcast_to(tl.maximum(t - 1, 0)[:, None], (BT, BK))
        before = tl.where(t[:, None] > 0, tl.gather(exit_grad, previous, axis=0), 0.0)
        tl.store(DGEdge + off, entry_grad + before + (carry * tl.exp(ge))[None, :])


@triton.jit(do_not_specialize=["scale"])
def _amp_backward_carry(
    CU, QEntry, KExit, DExit, SolvedErase, Readout, Inverse, DLast, DFirst, DST, DO, DZ, scale,
    HV: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
):
    doc, head, block_v = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    start, stop = tl.load(CU + doc), tl.load(CU + doc + 1)
    slot = start // BT + doc
    t, d = tl.arange(0, BT), tl.arange(0, K)
    v = block_v * BV + tl.arange(0, BV)
    sidx = ((doc.to(tl.int64) * HV + head) * K + d[:, None]) * D + v[None, :]
    ds = tl.load(DLast + sidx)
    tiles = tl.cdiv(stop - start, BT)
    for i in range(tiles):
        step = tiles - 1 - i
        frame = (slot + step) * HV + head
        base = start + step * BT
        kp = (frame * BT + t[:, None]) * K + d[None, :]
        vp = (frame * BT + t[:, None]) * D + v[None, :]
        quad = (frame * BT + t[:, None]) * BT + t[None, :]
        q = tl.load(QEntry + kp).to(tl.float32)
        k = tl.load(KExit + kp).to(tl.float32)
        y = tl.load(SolvedErase + kp).to(tl.float32)
        r = tl.load(Readout + quad).to(tl.float32)
        inverse = tl.load(Inverse + quad)
        decay = tl.load(DExit + frame * K + d)
        do = tl.load(DO + ((base + t[:, None]) * HV + head) * D + v[None, :], base + t[:, None] < stop, 0.0) * scale
        tl.store(DST + (frame * K + d[:, None]) * D + v[None, :], ds)
        dp = tl.dot(tl.trans(r), do, input_precision="ieee", out_dtype=tl.float32)
        dp = tl.dot(k, ds, acc=dp, input_precision="ieee", out_dtype=tl.float32)
        dz = tl.dot(tl.trans(inverse), dp, input_precision="ieee", out_dtype=tl.float32)
        tl.store(DZ + vp, dz)
        query = tl.dot(tl.trans(q), do, input_precision="ieee", out_dtype=tl.float32)
        erase = tl.dot(tl.trans(y), dp, input_precision="ieee", out_dtype=tl.float32)
        ds = ds * decay[:, None] + (query - erase)
    tl.store(DFirst + sidx, ds)


@triton.jit(do_not_specialize=["scale"])
def _amp_coefficient_grad(
    Bounds, S, P, SolvedWrite, FullErase, DZ, DO, DA, DL, scale,
    HV: tl.constexpr, K: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr,
    BF16_MMA: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    end = tl.load(Bounds + frame // HV * 2 + 1)
    if end > start:
        t, d = tl.arange(0, BT), tl.arange(0, K)
        head = frame % HV
        if BF16_MMA:
            y = tl.load(FullErase + (frame * BT + t[:, None]) * K + d[None, :])
        da, dl = tl.zeros((BT, BT), tl.float32), tl.zeros((BT, BT), tl.float32)
        for tile in range(D // BV):
            v = tile * BV + tl.arange(0, BV)
            pidx = (frame * BT + t[:, None]) * D + v[None, :]
            didx = ((start + t[:, None]) * HV + head) * D + v[None, :]
            p = tl.load(P + pidx).to(tl.float32)
            dz = tl.load(DZ + pidx)
            do = tl.load(DO + didx, start + t[:, None] < end, 0.0) * scale
            if BF16_MMA:
                state = tl.load(S + (frame * K + d[:, None]) * D + v[None, :]).to(tl.bfloat16).to(tl.float32)
                # The solve VJP uses its fp32 result, not the narrowed erase operand in the carry.
                u = tl.load(SolvedWrite + pidx)
                solver_write = u - tl.dot(y, state, input_precision="ieee", out_dtype=tl.float32)
            else:
                solver_write = p
            da = tl.dot(dz, tl.trans(solver_write), acc=da, input_precision="ieee", out_dtype=tl.float32)
            dl = tl.dot(do, tl.trans(p), acc=dl, input_precision="ieee", out_dtype=tl.float32)
        quad = (frame * BT + t[:, None]) * BT + t[None, :]
        valid = (start + t[:, None] < end) & (start + t[None, :] < end)
        tl.store(DA + quad, tl.where(valid & (t[:, None] > t[None, :]), -da, 0.0))
        tl.store(DL + quad, tl.where(valid & (t[:, None] >= t[None, :]), dl, 0.0))


@triton.jit
def _amp_tile_interval_grad(pair, time, BT: tl.constexpr, BK: tl.constexpr, LEVEL: tl.constexpr):
    half: tl.constexpr = 1 << (LEVEL - 1)
    width: tl.constexpr = 2 * half
    groups: tl.constexpr = BT // width
    i, j = time[:, None], time[None, :]
    cross = ((i // width) == (j // width)) & (((i % width) >= half) & ((j % width) < half))
    contribution = tl.where(cross[:, :, None], pair, 0.0)
    right = tl.reshape(tl.sum(contribution, axis=1), (groups, width, BK))
    left = tl.reshape(tl.sum(contribution, axis=0), (groups, width, BK))
    right = tl.reshape(tl.cumsum(right, axis=1, reverse=True), (BT, BK))
    left = tl.reshape(tl.cumsum(left, axis=1), (BT, BK))
    previous = tl.broadcast_to(tl.maximum(time - 1, 0)[:, None], (BT, BK))
    left = tl.gather(left, previous, axis=0)
    lane = time % width
    return tl.where((lane >= half)[:, None], right, tl.where((lane > 0)[:, None], left, 0.0))


@triton.jit
def _amp_tile_channel_grad(
    Bounds, Q, Key, B, Prefix, DA, DL, DQEntry, DUEntry, DKExit, DGEdge,
    DQ, DK, DB, DG, HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    end = tl.load(Bounds + frame // HV * 2 + 1)
    if end > start:
        t = tl.arange(0, BT)
        d = tl.program_id(1) * BK + tl.arange(0, BK)
        h = frame % HV
        mask = start + t[:, None] < end
        qk = ((start + t[:, None]) * HK + h // (HV // HK)) * K + d[None, :]
        gate = ((start + t[:, None]) * HV + h) * K + d[None, :]
        q = tl.load(Q + qk, mask, 0.0)
        k = tl.load(Key + qk, mask, 0.0)
        b = tl.load(B + gate, mask, 0.0)
        u = b * k
        off = (frame * BT + t[:, None]) * K + d[None, :]
        prefix = tl.load(Prefix + off)
        delta = prefix[:, None, :] - prefix[None, :, :]
        decay = tl.exp(tl.minimum(delta, 0.0))
        addr = (frame * BT + t[:, None]) * BT + t[None, :]
        da = tl.load(DA + addr)
        dl = tl.load(DL + addr)
        weighted_src = decay * k[None, :, :]
        dq = tl.load(DQEntry + off) + tl.sum(dl[:, :, None] * weighted_src, 1)
        du = tl.load(DUEntry + off) + tl.sum(da[:, :, None] * weighted_src, 1)
        dst = da[:, :, None] * u[:, None, :] + dl[:, :, None] * q[:, None, :]
        dk = tl.load(DKExit + off) + du * b + tl.sum(dst * decay, 0)
        # Every strict causal pair affects only the intervening log-decays. Sum these intervals
        # directly rather than subtracting two separately rounded prefix sums.
        pair = tl.where((t[:, None] > t[None, :])[:, :, None], dst * weighted_src, 0.0)
        dg = tl.load(DGEdge + off)
        for level in tl.static_range(1, 5):
            dg += _amp_tile_interval_grad(pair, t, BT, BK, level)
        tl.store(DQ + gate, dq, mask)
        tl.store(DK + gate, dk, mask)
        tl.store(DB + gate, du * k, mask)
        tl.store(DG + gate, dg, mask)


@triton.jit(do_not_specialize=["rows"])
def _amp_reduced_qk(DQPart, DKPart, DQ, DK, rows, K: tl.constexpr, GROUP: tl.constexpr, R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, K)
    dq, dk = tl.zeros((R, K), tl.float32), tl.zeros((R, K), tl.float32)
    for group in tl.static_range(GROUP):
        src = (r[:, None].to(tl.int64) * GROUP + group) * K + d[None, :]
        dq += tl.load(DQPart + src, r[:, None] < rows, 0.0)
        dk += tl.load(DKPart + src, r[:, None] < rows, 0.0)
    dst = r[:, None].to(tl.int64) * K + d[None, :]
    tl.store(DQ + dst, dq, r[:, None] < rows)
    tl.store(DK + dst, dk, r[:, None] < rows)


@triton.jit
def _amp_value_grad(Bounds, V, W, DZ, DV, DW, HV: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + frame // HV * 2)
    end = tl.load(Bounds + frame // HV * 2 + 1)
    if end > start:
        t = tl.arange(0, BT)
        d = tl.arange(0, D)
        ptr = ((start + t[:, None]) * HV + frame % HV) * D + d[None, :]
        mask = start + t[:, None] < end
        z = tl.load(DZ + (frame * BT + t[:, None]) * D + d[None, :])
        v = tl.load(V + ptr, mask, 0.0)
        w = tl.load(W + ptr, mask, 0.0)
        tl.store(DV + ptr, z * w, mask)
        tl.store(DW + ptr, z * v, mask)


def _validate(q, k, v, g, b, w, initial, cu, v_first):
    """Check forward shapes and dtypes without changing the input tensors."""
    if q.device.type != "cuda":
        raise ValueError("Ampere GDN-2 requires CUDA tensors")
    values = (torch.float16, torch.bfloat16, torch.float32)
    for name, tensor in zip(("q", "k", "v", "g", "b", "w"), (q, k, v, g, b, w), strict=True):
        if tensor.ndim != 4 or tensor.layout != torch.strided or tensor.device != q.device:
            raise ValueError(f"{name} must be a rank-four strided tensor on {q.device}")
        if tensor.dtype not in ((torch.bfloat16, torch.float32) if name == "g" else values):
            raise ValueError(f"unsupported {name} dtype: {tensor.dtype}")
    batch, tokens, hk, kd = q.shape
    hv, vd = v.shape[2:]
    if not batch or not hk or not hv or hv % hk or kd not in (64, 128) or vd not in (64, 128):
        raise ValueError("Ampere GDN-2 needs a positive batch, divisible value/key heads, and head dims 64 or 128")
    if k.shape != q.shape or v.shape[:2] != (batch, tokens) or w.shape != v.shape:
        raise ValueError("q/k and v/w must match with a common [B, T]")
    if g.shape != (batch, tokens, hv, kd) or b.shape != g.shape:
        raise ValueError("g and b must both be [B, T, H_v, D_k]")
    docs = batch
    if cu is not None:
        if batch != 1 or cu.ndim != 1 or cu.numel() < 2 or cu.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens requires B == 1 and a 1-D integer tensor of at least two boundaries")
        docs = cu.numel() - 1
        valid = (cu[0] == 0) & (cu[-1] == tokens) & (cu[1:] >= cu[:-1]).all()
        if not valid.item():
            raise ValueError("cu_seqlens must start at zero, end at T, and be non-decreasing")
    if initial is not None:
        shape = (docs, hv, vd, kd) if v_first else (docs, hv, kd, vd)
        if initial.shape != shape or initial.device != q.device or initial.dtype not in values:
            raise ValueError(f"initial_state must have shape {shape} and a supported dtype on {q.device}")


def _aligned_fp32(tensor):
    tensor = tensor.float().contiguous()
    return tensor.clone() if tensor.data_ptr() % 16 else tensor


def _prefill(q, k, v, g, b, w, initial, cu, scale, dtype, bf16_mma, ctx=None):
    batch, tokens, hk, kd = q.shape
    hv, vd = v.shape[2:]
    device = v.device
    docs = cu.numel() - 1
    save = ctx is not None
    operand_dtype = torch.bfloat16 if bf16_mma else torch.float32
    final = torch.empty_like(initial)
    out = torch.empty(v.shape, dtype=dtype, device=device)
    # Four ordered subtiles block-factor each 64-token WY solve. No transition scan is needed.
    slots = triton.cdiv(batch * tokens, _SUBTILE) + docs
    frames = slots * hv
    bounds = torch.zeros((slots, 2), dtype=torch.int64, device=device)
    _tile_bounds[(docs,)](cu, bounds, _SUBTILE, num_warps=_WARPS)
    prefix = q.new_empty((frames, _SUBTILE, kd))
    qe = torch.empty_like(prefix, dtype=operand_dtype)
    ke = torch.empty_like(qe)
    ue = torch.empty_like(prefix)
    de = q.new_empty((frames, kd))
    erase = q.new_empty((frames, _SUBTILE, _SUBTILE))
    readout = torch.empty_like(erase, dtype=operand_dtype)
    _decay_operands[(frames, kd // 32)](
        bounds, q, k, g, b, prefix, qe, ke, ue, de, hk, hv, kd, _SUBTILE, 32, num_warps=_WARPS,
    )  # fmt: skip
    _causal_tiles[(frames, _SUBTILE)](
        bounds, q, k, b, prefix, erase, readout, hk, hv, kd, _SUBTILE, num_warps=_WARPS,
    )  # fmt: skip
    if not save:
        del prefix
    y = torch.empty_like(qe)
    full_y = torch.empty_like(ue) if save and bf16_mma else y
    u = v.new_empty((frames, _SUBTILE, vd))
    _prepare_wy[(frames, (kd + vd) // _VALUE_TILE)](
        bounds, erase, ue, v, w, y, u, full_y, hv, kd, vd, _SUBTILE, _VALUE_TILE, save and bf16_mma, num_warps=_WARPS,
    )  # fmt: skip
    if save:
        inverse = torch.empty_like(erase)
        _amp_inverse[(frames,)](bounds, erase, inverse, hv, _SUBTILE, num_warps=_WARPS)
    del erase, ue
    states = q.new_empty((frames, kd, vd)) if save else final
    p = torch.empty_like(u, dtype=operand_dtype) if save else u
    _carry_tiles[(docs, hv, vd // _VALUE_TILE)](
        cu, qe, ke, de, y, u, readout, initial, final, out, states, p, scale,
        hv, kd, vd, _SUBTILE, _VALUE_TILE, bf16_mma, save, num_warps=_WARPS, num_stages=1,
    )  # fmt: skip
    if save:
        ctx.save_for_backward(cu, q, k, v, b, w, bounds, prefix, qe, ke, de, y, full_y, u, readout, inverse, states, p)
        ctx.scale, ctx.bf16_mma = scale, bf16_mma
        ctx.set_materialize_grads(False)
    return out, final


class _AmpereGDN2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, b, w, initial, cu, scale, dtype, bf16_mma):
        return _prefill(q, k, v, g, b, w, initial, cu, scale, dtype, bf16_mma, ctx)

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dlast):
        cu, q, k, v, b, w, bounds, prefix, qe, ke, de, y, full_y, u, r, inverse, states, p = ctx.saved_tensors
        hk, kd = q.shape[2:]
        hv, vd = v.shape[2:]
        docs, frames = cu.numel() - 1, prefix.shape[0]
        do = torch.zeros_like(v) if do is None else _aligned_fp32(do)
        dlast = q.new_zeros((docs, hv, kd, vd)) if dlast is None else _aligned_fp32(dlast)
        dfirst = torch.empty_like(dlast)
        dst, dz = torch.empty_like(states), torch.empty_like(u)
        _amp_backward_carry[(docs, hv, vd // _VALUE_TILE)](
            cu, qe, ke, de, y, r, inverse, dlast, dfirst, dst, do, dz, ctx.scale,
            hv, kd, vd, _SUBTILE, _VALUE_TILE, num_warps=_WARPS, num_stages=1,
        )  # fmt: skip
        da, dl = torch.empty_like(inverse), torch.empty_like(inverse)
        _amp_coefficient_grad[(frames,)](
            bounds, states, p, u, full_y, dz, do, da, dl, ctx.scale,
            hv, kd, vd, _SUBTILE, _VALUE_TILE, ctx.bf16_mma, num_warps=_WARPS, num_stages=1,
        )  # fmt: skip
        dqe, due, dke, dge = (torch.empty_like(prefix) for _ in range(4))
        _amp_tile_boundary[(frames, kd // 16)](
            bounds, q, k, b, prefix, states, dst, p, dz, do, dqe, due, dke, dge, ctx.scale,
            hk, hv, kd, vd, _SUBTILE, 16, _VALUE_TILE, ctx.bf16_mma, num_warps=_WARPS, num_stages=1,
        )  # fmt: skip
        del dst
        dqp, dkp, db, dg = (torch.empty_like(b) for _ in range(4))
        _amp_tile_channel_grad[(frames, kd // 8)](
            bounds, q, k, b, prefix, da, dl, dqe, due, dke, dge,
            dqp, dkp, db, dg, hk, hv, kd, _SUBTILE, 8, num_warps=_WARPS,
        )  # fmt: skip
        del da, dl, dqe, due, dke, dge
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        rows = q.numel() // kd
        if rows:
            _amp_reduced_qk[(triton.cdiv(rows, 16),)](
                dqp, dkp, dq, dk, rows, kd, hv // hk, 16, num_warps=_WARPS,
            )  # fmt: skip
        dv, dw = torch.empty_like(v), torch.empty_like(w)
        _amp_value_grad[(frames,)](bounds, v, w, dz, dv, dw, hv, vd, _SUBTILE, num_warps=_WARPS)
        return dq, dk, dv, dg, db, dw, dfirst if ctx.needs_input_grad[6] else None, None, None, None, None


def chunk_gdn2_ampere(
    q, k, v, g, b, w, *, scale=None, initial_state=None, output_final_state=False,
    cu_seqlens=None, use_qk_l2norm_in_kernel=True, state_v_first=False, use_bf16_tensor_cores=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the FROST-derived chunk scan, optionally narrowing forward dot operands to BF16."""
    _validate(q, k, v, g, b, w, initial_state, cu_seqlens, state_v_first)
    if use_bf16_tensor_cores and any(t.dtype != torch.bfloat16 for t in (q, k, v, b, w)):
        raise ValueError("use_bf16_tensor_cores requires bf16 q, k, v, b, and w")
    batch, tokens, _, kd = q.shape
    hv, vd = v.shape[2:]
    scale = kd ** -0.5 if scale is None else float(scale)
    dtype, device = v.dtype, q.device
    with torch.cuda.device(device):
        if cu_seqlens is None:
            cu = torch.arange(batch + 1, dtype=torch.int64, device=device) * tokens
        else:
            cu = cu_seqlens.to(device=device, dtype=torch.int64).contiguous()
            if cu.data_ptr() % 16:
                cu = cu.clone()
        q, k, v, g, b, w = map(_aligned_fp32, (q, k, v, g, b, w))
        if use_qk_l2norm_in_kernel:
            q, k = F.normalize(q, dim=-1, eps=1e-6), F.normalize(k, dim=-1, eps=1e-6)
        if initial_state is None:
            initial = q.new_zeros((cu.numel() - 1, hv, kd, vd))
        else:
            initial = _aligned_fp32(initial_state.transpose(-2, -1) if state_v_first else initial_state)
        args = (q, k, v, g, b, w, initial, cu, scale, dtype, use_bf16_tensor_cores)
        if torch.is_grad_enabled() and any(t.requires_grad for t in args[:7]):
            out, final = _AmpereGDN2.apply(*args)
        else:
            out, final = _prefill(*args)
    if not output_final_state:
        return out, None
    return out, final.transpose(-2, -1).contiguous() if state_v_first else final
