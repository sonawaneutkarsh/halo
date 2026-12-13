"""Gated DeltaNet-2 training (chunked WY), recurrent decode, and a PyTorch oracle."""

from typing import Literal, get_args

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from fla.ops.gdn2 import chunk_gdn2 as _fla_chunk_gdn2
from fla.ops.gdn2 import fused_recurrent_gdn2 as _fla_fused_recurrent_gdn2
from torch.autograd.function import once_differentiable

from halo.env import env_str

GDN2Backend = Literal["fla_gva", "triton_clean_room"]
_BACKEND_ENV_NAME = "HALO_GDN2_BACKEND"
_BACKEND_BY_NAME: dict[str, GDN2Backend] = {choice: choice for choice in get_args(GDN2Backend)}
_BACKEND_ENV_CHOICES = ("auto", *_BACKEND_BY_NAME)

_CHUNK = 64
_VALUE_TILE = 16


def _launch_warps(device: torch.device) -> int:
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 10:
        return 2
    return 4


def resolve_gdn2_backend(device: torch.device) -> GDN2Backend:
    """Resolve `HALO_GDN2_BACKEND` (`auto`, `fla_gva`, or `triton_clean_room`) for `device`."""
    raw = (env_str(_BACKEND_ENV_NAME, "auto") or "auto").strip().lower()
    if raw not in _BACKEND_ENV_CHOICES:
        raise ValueError(f"Unsupported {_BACKEND_ENV_NAME}={raw!r}; expected one of {_BACKEND_ENV_CHOICES}.")
    if raw in _BACKEND_BY_NAME:
        return _BACKEND_BY_NAME[raw]
    if device.type == "cuda" and torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 8:
        return "fla_gva"
    return "triton_clean_room"


def _sequence_bounds(q, cu_seqlens):
    batch, tokens = q.shape[:2]
    if cu_seqlens is None:
        return torch.arange(batch + 1, device=q.device, dtype=torch.int64) * tokens
    cu = cu_seqlens.to(device=q.device, dtype=torch.int64).contiguous()
    return cu.clone() if cu.data_ptr() % 16 else cu


def _validate_inputs(q, k, v, g, b, w, initial_state, cu_seqlens, *, state_v_first, triton_path):
    """Validate layouts and packed boundaries without changing any input."""
    if triton_path and q.device.type != "cuda":
        raise ValueError("GDN-2 Triton kernels require CUDA tensors; use reference_gdn2 on CPU")
    valid = (torch.float16, torch.bfloat16, torch.float32)
    if not triton_path:
        valid = (*valid, torch.float64)
    decay_dtypes = (torch.float32, torch.bfloat16) if triton_path else (torch.float32, torch.bfloat16, torch.float64)
    for name, x in zip(("q", "k", "v", "g", "b", "w"), (q, k, v, g, b, w), strict=True):
        supported = decay_dtypes if name == "g" else valid
        if x.dtype not in supported:
            raise ValueError(f"unsupported {name} dtype {x.dtype}; expected one of {supported}")
        if x.device != q.device or x.layout != torch.strided or x.ndim != 4:
            raise ValueError(f"{name} must be a rank-four strided tensor on {q.device}")
    batch, tokens, hk, kd = q.shape
    _, _, hv, vd = v.shape
    if not batch or not hk or not hv or hv % hk:
        raise ValueError("batch and head counts must be positive, and value heads must be divisible by key heads")
    if not kd or not vd or (triton_path and (kd not in (64, 128) or vd not in (64, 128))):
        raise ValueError("head dimensions must be positive; Triton requires D_k and D_v in {64, 128}")
    if (
        k.shape != q.shape
        or v.shape[:2] != (batch, tokens)
        or w.shape != v.shape
        or b.shape != (batch, tokens, hv, kd)
        or g.shape != b.shape
    ):
        raise ValueError("expected matching q/k, v/w, and g/b shapes with a common [B, T] and g/b [B, T, H_v, D_k]")
    docs = batch
    if cu_seqlens is not None:
        if batch != 1:
            raise ValueError("cu_seqlens requires input batch B == 1")
        if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise ValueError("cu_seqlens must be a 1-D int32 or int64 tensor with at least two boundaries")
        docs = cu_seqlens.numel() - 1
    if initial_state is not None:
        shape = (docs, hv, vd, kd) if state_v_first else (docs, hv, kd, vd)
        if initial_state.shape != shape or initial_state.device != q.device or initial_state.layout != torch.strided:
            raise ValueError(f"initial_state must be a strided tensor of shape {shape} on {q.device}")
        if initial_state.dtype not in valid:
            raise ValueError(f"unsupported initial_state dtype {initial_state.dtype}")
    if cu_seqlens is not None:
        valid_bounds = (cu_seqlens[0] == 0) & (cu_seqlens[-1] == tokens) & (cu_seqlens[1:] >= cu_seqlens[:-1]).all()
        if not valid_bounds.item():
            raise ValueError("cu_seqlens must start at 0, end at T, and be non-decreasing")


def reference_gdn2(
    q,
    k,
    v,
    g,
    b,
    w,
    *,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=True,
    state_v_first=False,
    dtype=torch.float64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate the token recurrence with PyTorch autograd in the selected floating dtype."""
    _validate_inputs(q, k, v, g, b, w, initial_state, cu_seqlens, state_v_first=state_v_first, triton_path=False)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("reference_gdn2 dtype must be torch.float32 or torch.float64")
    batch, tokens, hk, kd = q.shape
    hv, vd = v.shape[2:]
    scale = kd**-0.5 if scale is None else float(scale)
    q, k, v, g, b, w = (x.to(dtype) for x in (q, k, v, g, b, w))
    if use_qk_l2norm_in_kernel:
        q, k = (F.normalize(x, dim=-1, eps=1e-6) for x in (q, k))
    heads = torch.arange(hv, device=q.device) // (hv // hk)
    q, k = q.index_select(2, heads), k.index_select(2, heads)
    if cu_seqlens is None:
        documents = ((row, 0, tokens) for row in range(batch))
    else:
        bounds = cu_seqlens.tolist()
        documents = ((0, start, end) for start, end in zip(bounds[:-1], bounds[1:], strict=True))
    outputs, final = [], []
    if initial_state is not None:
        initial_state = initial_state.to(dtype)
        if state_v_first:
            initial_state = initial_state.transpose(-2, -1)
    for doc, (row, start, stop) in enumerate(documents):
        state = q.new_zeros((hv, kd, vd)) if initial_state is None else initial_state[doc]
        steps = []
        for t in range(start, stop):
            key = k[row, t]
            erase = b[row, t] * key
            z = w[row, t] * v[row, t]
            decayed = g[row, t].exp().unsqueeze(-1) * state
            p = z - (erase.unsqueeze(-1) * decayed).sum(-2)
            state = decayed + key.unsqueeze(-1) * p.unsqueeze(-2)
            steps.append((q[row, t].unsqueeze(-1) * state).sum(-2) * scale)
        outputs.append(torch.stack(steps) if steps else v[row, start:stop])
        final.append(state)
    out = torch.stack(outputs) if cu_seqlens is None else torch.cat(outputs).unsqueeze(0)
    if not output_final_state:
        return out, None
    state = torch.stack(final)
    return out, state.transpose(-2, -1).contiguous() if state_v_first else state


@triton.jit
def _chunk_bounds(CU, Bounds, C: tl.constexpr):
    doc = tl.program_id(0)
    first = tl.load(CU + doc)
    end = tl.load(CU + doc + 1)
    # The extra slot per document prevents overlap when boundaries are not chunk-aligned.
    slot = first // C + doc
    for i in range(tl.cdiv(end - first, C)):
        start = first + i * C
        tl.store(Bounds + (slot + i) * 2, start)
        tl.store(Bounds + (slot + i) * 2 + 1, tl.minimum(start + C, end))


@triton.jit(do_not_specialize=["rows"])
def _normalized_qk(Q, Key, Qn, Kn, rows, K: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    i = row[:, None].to(tl.int64) * K + tl.arange(0, K)[None, :]
    q = tl.load(Q + i, row[:, None] < rows, 0).to(tl.float32)
    k = tl.load(Key + i, row[:, None] < rows, 0).to(tl.float32)
    q /= tl.maximum(tl.sqrt(tl.sum(q * q, 1)), 1e-6)[:, None]
    k /= tl.maximum(tl.sqrt(tl.sum(k * k, 1)), 1e-6)[:, None]
    tl.store(Qn + i, q, row[:, None] < rows)
    tl.store(Kn + i, k, row[:, None] < rows)


@triton.jit
def _prefix_decay(Bounds, Gate, G, HV: tl.constexpr, K: tl.constexpr, C: tl.constexpr, BK: tl.constexpr):
    frame = tl.program_id(0)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        t = tl.arange(0, C)
        d = tl.program_id(1) * BK + tl.arange(0, BK)
        offset = ((start + t[:, None]) * HV + frame % HV) * K + d[None, :]
        g = tl.load(Gate + offset, start + t[:, None] < end, 0).to(tl.float32)
        tl.store(G + (frame.to(tl.int64) * C + t[:, None]) * K + d[None, :], tl.cumsum(g, 0))


@triton.jit
def _causal_coefficients(
    Bounds,
    Q,
    Key,
    B,
    G,
    A,
    L,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
):
    frame = tl.program_id(0)
    row = tl.program_id(1)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        j = tl.arange(0, C)
        d = tl.arange(0, K)
        head = frame % HV
        group = head // (HV // HK)
        row_qk = ((start + row) * HK + group) * K + d
        q = tl.load(Q + row_qk, start + row < end, 0).to(tl.float32)
        k = tl.load(Key + row_qk, start + row < end, 0).to(tl.float32)
        b = tl.load(B + ((start + row) * HV + head) * K + d, start + row < end, 0).to(tl.float32)
        keys = tl.load(Key + ((start + j[:, None]) * HK + group) * K + d[None, :], start + j[:, None] < end, 0).to(
            tl.float32
        )
        gp = G + frame.to(tl.int64) * C * K
        dec = tl.exp(tl.minimum(tl.load(gp + row * K + d)[None, :] - tl.load(gp + j[:, None] * K + d), 0.0))
        x = keys * dec
        a = tl.sum(x * (b * k)[None, :], 1)
        qk_causal = tl.sum(x * q[None, :], 1)
        offset = (frame.to(tl.int64) * C + row) * C + j
        tl.store(A + offset, tl.where((j < row) & (start + row < end), a, 0.0))
        tl.store(L + offset, tl.where((j <= row) & (start + row < end), qk_causal, 0.0))


@triton.jit
def _invert_unit_lower(Bounds, A, Inverse, HV: tl.constexpr, C: tl.constexpr):
    frame = tl.program_id(0)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        i = tl.arange(0, C)
        base = frame.to(tl.int64) * C * C
        inv = (i[:, None] == i[None, :]).to(tl.float32)
        # Eliminating column r applies I - A[:, r] e_r^T to the inverse so far.
        for r in range(end - start - 1):
            row = tl.sum(tl.where(i[:, None] == r, inv, 0.0), 0)
            col = tl.load(A + base + i * C + r)
            inv -= col[:, None] * row[None, :]
        tl.store(Inverse + base + i[:, None] * C + i[None, :], inv)


@triton.jit
def _state_rows(Key, B, G, start, end, frame, HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
    r = tl.arange(0, C)
    d = tl.arange(0, K)
    head = frame % HV
    group = head // (HV // HK)
    mask = start + r[:, None] < end
    kix = ((start + r[:, None]) * HK + group) * K + d[None, :]
    k = tl.load(Key + kix, mask, 0)
    b = tl.load(B + ((start + r[:, None]) * HV + head) * K + d[None, :], mask, 0)
    gp = G + frame * C * K
    g = tl.load(gp + r[:, None] * K + d[None, :])
    ge = tl.load(gp + (end - start - 1) * K + d)
    return (k * b) * tl.exp(g), k * tl.exp(tl.minimum(ge[None, :] - g, 0.0)), tl.exp(ge)


@triton.jit
def _dot(a, b, acc=None):
    return tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)


@triton.jit(do_not_specialize=["scale"])
def _project_chunks(
    Bounds,
    Q,
    Prefix,
    L,
    States,
    P,
    Out,
    DO,
    DP0,
    DS0,
    scale,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    C: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    frame = tl.program_id(0).to(tl.int64)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        t = tl.arange(0, C)
        d = tl.arange(0, K)
        v = tl.program_id(1) * BV + tl.arange(0, BV)
        head = frame % HV
        mask = start + t[:, None] < end
        qix = ((start + t[:, None]) * HK + head // (HV // HK)) * K + d[None, :]
        q = tl.load(Q + qix, mask, 0)
        g = tl.load(Prefix + (frame * C + t[:, None]) * K + d[None, :])
        q0 = q * tl.exp(g)
        causal = tl.load(L + (frame * C + t[:, None]) * C + t[None, :])
        oix = ((start + t[:, None]) * HV + head) * D + v[None, :]
        six = (frame * K + d[:, None]) * D + v[None, :]
        pix = (frame * C + t[:, None]) * D + v[None, :]
        if BACKWARD:
            do = tl.load(DO + oix, mask, 0) * scale
            tl.store(DP0 + pix, _dot(tl.trans(causal), do))
            tl.store(DS0 + six, _dot(tl.trans(q0), do))
        else:
            state = tl.load(States + six)
            p = tl.load(P + pix)
            tl.store(Out + oix, (_dot(q0, state) + _dot(causal, p)) * scale, mask)


@triton.jit
def _scan_chunks(
    CU,
    Key,
    V,
    B,
    W,
    G,
    Inverse,
    StateIn,
    StateOut,
    States,
    P,
    DP0,
    DS0,
    DZ,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    C: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    doc, head = tl.program_id(0), tl.program_id(1)
    first = tl.load(CU + doc)
    end = tl.load(CU + doc + 1)
    chunks = tl.cdiv(end - first, C)
    first_slot = first // C + doc
    r = tl.arange(0, C)
    d = tl.arange(0, K)
    v = tl.program_id(2) * BV + tl.arange(0, BV)
    skv = d[:, None] * D + v[None, :]
    ds = (doc.to(tl.int64) * HV + head) * K * D + skv
    state = tl.load(StateIn + ds)
    for step in range(chunks):
        i = chunks - 1 - step if BACKWARD else step
        frame = (first_slot + i) * HV + head
        start = first + i * C
        stop = tl.minimum(start + C, end)
        u0, k1, decay = _state_rows(Key, B, G, start, stop, frame, HK, HV, K, C)
        s = frame * K * D + skv
        tl.store(States + s, state)
        inverse = tl.load(Inverse + (frame * C + r[:, None]) * C + r[None, :])
        pv = (frame * C + r[:, None]) * D + v[None, :]
        if BACKWARD:
            # The output projection contributes DP0 and DS0 without reading neighboring chunks.
            dp = tl.load(DP0 + pv) + _dot(k1, state)
            dz = _dot(tl.trans(inverse), dp)
            tl.store(DZ + pv, dz)
            state = state * decay[:, None] + (tl.load(DS0 + s) - _dot(tl.trans(u0), dz))
        else:
            tv = ((start + r[:, None]) * HV + head) * D + v[None, :]
            mask = start + r[:, None] < stop
            value = tl.load(V + tv, mask, 0)
            w = tl.load(W + tv, mask, 0)
            p = _dot(inverse, value * w - _dot(u0, state))
            tl.store(P + pv, p)
            state = state * decay[:, None] + _dot(tl.trans(k1), p)
    tl.store(StateOut + ds, state)


@triton.jit
def _pair_decay(
    Bounds,
    Q,
    Key,
    B,
    G,
    DA,
    DL,
    DPair,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    LEVEL: tl.constexpr,
):
    """Add each (i, j) decay derivative over j < t <= i at its smallest enclosing interval."""
    tl.static_assert(LEVEL >= 1 and LEVEL <= 6)
    tl.static_assert(HV % HK == 0)
    HALF: tl.constexpr = 1 << (LEVEL - 1)
    slot_head = tl.program_id(0).to(tl.int64)
    slot = slot_head // HV
    head = slot_head % HV
    qk_head = head // (HV // HK)
    base = tl.program_id(1) * (2 * HALF)
    mid = base + HALF
    key = tl.program_id(2) * 4 + tl.arange(0, 4)

    start = tl.load(Bounds + 2 * slot)
    end = tl.load(Bounds + 2 * slot + 1)
    length = tl.where(end != 0, end - start, 0)
    lane = tl.arange(0, HALF)
    j = base + lane
    i = mid + lane
    key_valid = key < K

    out = DPair + slot_head * 64 * K
    # No valid cross-half pair if the first token in the right half is padding.
    if mid < length:
        j_valid = j < length
        i_valid = i < length
        j_mask = j_valid[:, None] & key_valid[None, :]
        i_mask = i_valid[:, None] & key_valid[None, :]
        j_qk = ((start + j) * HK + qk_head) * K
        i_qk = ((start + i) * HK + qk_head) * K
        i_b = ((start + i) * HV + head) * K
        k_j = tl.load(Key + j_qk[:, None] + key[None, :], j_mask, other=0)
        k_i = tl.load(Key + i_qk[:, None] + key[None, :], i_mask, other=0)
        q_i = tl.load(Q + i_qk[:, None] + key[None, :], i_mask, other=0)
        b_i = tl.load(B + i_b[:, None] + key[None, :], i_mask, other=0)
        u_i = k_i * b_i

        g = G + slot_head * 64 * K
        g_i = tl.load(g + i[:, None] * K + key[None, :], i_mask, other=0)
        g_j = tl.load(g + j[:, None] * K + key[None, :], j_mask, other=0)
        ij = (slot_head * 64 + i[:, None]) * 64 + j[None, :]
        pair_valid = i_valid[:, None] & j_valid[None, :]
        da = tl.load(DA + ij, pair_valid, other=0)
        dl = tl.load(DL + ij, pair_valid, other=0)

        decay = tl.exp(tl.minimum(g_i[:, None, :] - g_j[None, :, :], 0.0))
        pair = (da[:, :, None] * u_i[:, None, :] + dl[:, :, None] * q_i[:, None, :]) * k_j[None, :, :] * decay
        pair = tl.where(pair_valid[:, :, None] & key_valid[None, None, :], pair, 0.0)

        # The right half needs i >= t. The left half needs j < t, so shift
        # the inclusive prefix by one token instead of subtracting an endpoint.
        right = tl.cumsum(tl.sum(pair, axis=1), axis=0, reverse=True)
        right_ix = out + i[:, None] * K + key[None, :]
        if LEVEL > 1:
            right += tl.load(right_ix, key_valid[None, :], 0.0)
        tl.store(right_ix, right, key_valid[None, :])
        if LEVEL > 1:
            left = tl.cumsum(tl.sum(pair, axis=0), axis=0)
            left_ix = out + (j[:, None] + 1) * K + key[None, :]
            left_mask = (lane[:, None] < HALF - 1) & key_valid[None, :]
            left += tl.load(left_ix, left_mask, 0.0)
            tl.store(left_ix, left, left_mask)
        else:
            tl.store(out + base * K + key, 0.0, key_valid)
    elif LEVEL == 1:
        tl.store(out + j[:, None] * K + key[None, :], 0.0, key_valid[None, :])
        tl.store(out + i[:, None] * K + key[None, :], 0.0, key_valid[None, :])


@triton.jit(do_not_specialize=["scale"])
def _gradient_matrices(
    Bounds,
    P,
    DZ,
    DO,
    DA,
    DL,
    scale,
    HV: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
):
    frame = tl.program_id(0)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        i = tl.program_id(1) * R + tl.arange(0, R)
        j = tl.program_id(2) * R + tl.arange(0, R)
        v = tl.arange(0, D)
        pv = (frame.to(tl.int64) * C + j[:, None]) * D + v[None, :]
        p = tl.load(P + pv)
        dz = tl.load(DZ + (frame.to(tl.int64) * C + i[:, None]) * D + v[None, :])
        out = ((start + i[:, None]) * HV + frame % HV) * D + v[None, :]
        do = tl.load(DO + out, start + i[:, None] < end, 0).to(tl.float32) * scale
        da = -_dot(dz, tl.trans(p))
        dl = _dot(do, tl.trans(p))
        qr = (frame.to(tl.int64) * C + i[:, None]) * C + j[None, :]
        valid = (start + i[:, None] < end) & (start + j[None, :] < end)
        tl.store(DA + qr, tl.where(valid & (i[:, None] > j[None, :]), da, 0.0))
        tl.store(DL + qr, tl.where(valid & (i[:, None] >= j[None, :]), dl, 0.0))


@triton.jit(do_not_specialize=["scale"])
def _gradient_boundary(
    Bounds,
    Q,
    Key,
    B,
    G,
    States,
    DST,
    P,
    DZ,
    DO,
    DQ0,
    DU0,
    DK1,
    DG,
    scale,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    frame = tl.program_id(0)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        r = tl.arange(0, C)
        d = tl.program_id(1) * BK + tl.arange(0, BK)
        mask = start + r[:, None] < end
        head = frame % HV
        qk = ((start + r[:, None]) * HK + head // (HV // HK)) * K + d[None, :]
        q = tl.load(Q + qk, mask, 0).to(tl.float32)
        k = tl.load(Key + qk, mask, 0).to(tl.float32)
        b = tl.load(B + ((start + r[:, None]) * HV + head) * K + d[None, :], mask, 0).to(tl.float32)
        cq = tl.zeros((C, BK), tl.float32)
        cu = tl.zeros((C, BK), tl.float32)
        ck = tl.zeros((C, BK), tl.float32)
        carry = tl.zeros((BK,), tl.float32)
        for tile in range(D // BV):
            v = tile * BV + tl.arange(0, BV)
            s = (frame.to(tl.int64) * K + d[:, None]) * D + v[None, :]
            state = tl.load(States + s)
            ds = tl.load(DST + s)
            pv = (frame.to(tl.int64) * C + r[:, None]) * D + v[None, :]
            p = tl.load(P + pv)
            dz = tl.load(DZ + pv)
            do = tl.load(DO + ((start + r[:, None]) * HV + head) * D + v[None, :], mask, 0) * scale
            cq = _dot(do, tl.trans(state), cq)
            cu = _dot(dz, tl.trans(state), cu)
            ck = _dot(p, tl.trans(ds), ck)
            carry += tl.sum(ds * state, 1)
        gp = G + frame.to(tl.int64) * C * K
        g = tl.load(gp + r[:, None] * K + d[None, :])
        ge = tl.load(gp + (end - start - 1) * K + d)
        entry = tl.exp(g)
        exit = tl.exp(tl.minimum(ge[None, :] - g, 0.0))
        dq, du, dk = cq * entry, -cu * entry, ck * exit
        ix = (frame.to(tl.int64) * C + r[:, None]) * K + d[None, :]
        tl.store(DQ0 + ix, dq)
        tl.store(DU0 + ix, du)
        tl.store(DK1 + ix, dk)
        # Entry decays span [0, r], exit decays (r, last]. Shift the latter's prefix, not a subtraction.
        entry_grad = tl.cumsum(tl.where(mask, dq * q + du * (k * b), 0.0), 0, reverse=True)
        exit_grad = tl.cumsum(tl.where(mask, dk * k, 0.0), 0)
        carry_grad = carry * tl.exp(ge)
        tl.store(DG + ix, entry_grad + carry_grad[None, :])
        tl.store(DG + ix + K + tl.num_programs(0).to(tl.int64) * C * K, exit_grad, r[:, None] + 1 < C)
        tl.store(DG + frame.to(tl.int64) * C * K + d + tl.num_programs(0).to(tl.int64) * C * K, 0.0)


@triton.jit
def _gradient_channels(
    Bounds,
    Q,
    Key,
    B,
    G,
    DA,
    DL,
    DQ0,
    DU0,
    DK1,
    DG,
    DPair,
    DQ,
    DK,
    DB,
    DGATE,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    BK: tl.constexpr,
):
    frame = tl.program_id(0)
    t = tl.program_id(1)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if start + t < end:
        r = tl.arange(0, C)
        d = tl.program_id(2) * BK + tl.arange(0, BK)
        head = frame % HV
        qk = ((start + r[:, None]) * HK + head // (HV // HK)) * K + d[None, :]
        gates = ((start + r[:, None]) * HV + head) * K + d[None, :]
        mask = start + r[:, None] < end
        q = tl.load(Q + qk, mask, 0).to(tl.float32)
        k = tl.load(Key + qk, mask, 0).to(tl.float32)
        b = tl.load(B + gates, mask, 0).to(tl.float32)
        qk_t = ((start + t) * HK + head // (HV // HK)) * K + d
        gate_t = ((start + t) * HV + head) * K + d
        kt = tl.load(Key + qk_t).to(tl.float32)
        bt = tl.load(B + gate_t).to(tl.float32)
        gp = G + frame.to(tl.int64) * C * K
        g = tl.load(gp + r[:, None] * K + d[None, :])
        gt = tl.load(gp + t * K + d)
        earlier = tl.exp(tl.minimum(gt[None, :] - g, 0.0)) * k
        later = tl.exp(tl.minimum(g - gt[None, :], 0.0))
        row = (frame.to(tl.int64) * C + t) * C + r
        col = (frame.to(tl.int64) * C + r) * C + t
        ra = tl.load(DA + row)
        rl = tl.load(DL + row)
        ca = tl.load(DA + col)
        cl = tl.load(DL + col)
        idx = (frame.to(tl.int64) * C + t) * K + d
        dq = tl.load(DQ0 + idx) + tl.sum(earlier * rl[:, None], 0)
        du = tl.load(DU0 + idx) + tl.sum(earlier * ra[:, None], 0)
        dk = tl.load(DK1 + idx) + tl.sum(later * (ca[:, None] * k * b + cl[:, None] * q), 0) + bt * du
        dg = tl.load(DG + idx) + tl.load(DG + idx + tl.num_programs(0).to(tl.int64) * C * K)
        dg += tl.load(DPair + idx)
        tl.store(DQ + gate_t, dq)
        tl.store(DK + gate_t, dk)
        tl.store(DB + gate_t, kt * du)
        tl.store(DGATE + gate_t, dg)


@triton.jit
def _gradient_values(Bounds, V, W, DZ, DV, DW, HV: tl.constexpr, D: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    frame = tl.program_id(0)
    start = tl.load(Bounds + (frame // HV) * 2)
    end = tl.load(Bounds + (frame // HV) * 2 + 1)
    if end > start:
        r = tl.program_id(1) * R + tl.arange(0, R)
        d = tl.arange(0, D)
        ptr = ((start + r[:, None]) * HV + frame % HV) * D + d[None, :]
        mask = start + r[:, None] < end
        dz = tl.load(DZ + (frame.to(tl.int64) * C + r[:, None]) * D + d[None, :])
        value = tl.load(V + ptr, mask, 0).to(tl.float32)
        w = tl.load(W + ptr, mask, 0).to(tl.float32)
        tl.store(DV + ptr, dz * w, mask)
        tl.store(DW + ptr, dz * value, mask)


@triton.jit(do_not_specialize=["rows"])
def _reduce_grouped(
    DQ,
    DK,
    Q,
    Key,
    Qn,
    Kn,
    DQ_OUT,
    DK_OUT,
    rows,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    NORMALIZE: tl.constexpr,
    R: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, K)
    ix = r[:, None].to(tl.int64) * K + d[None, :]
    dq, dk = tl.zeros((R, K), tl.float32), tl.zeros((R, K), tl.float32)
    for group in tl.static_range(GROUP):
        src = (r[:, None].to(tl.int64) * GROUP + group) * K + d[None, :]
        dq += tl.load(DQ + src, r[:, None] < rows, 0)
        dk += tl.load(DK + src, r[:, None] < rows, 0)
    if NORMALIZE:
        q = tl.load(Q + ix, r[:, None] < rows, 0).to(tl.float32)
        k = tl.load(Key + ix, r[:, None] < rows, 0).to(tl.float32)
        qn = tl.load(Qn + ix, r[:, None] < rows, 0)
        kn = tl.load(Kn + ix, r[:, None] < rows, 0)
        nq = tl.sqrt(tl.sum(q * q, 1))
        nk = tl.sqrt(tl.sum(k * k, 1))
        dq = (dq - qn * tl.where(nq >= 1e-6, tl.sum(dq * qn, 1), 0.0)[:, None]) / tl.maximum(nq, 1e-6)[:, None]
        dk = (dk - kn * tl.where(nk >= 1e-6, tl.sum(dk * kn, 1), 0.0)[:, None]) / tl.maximum(nk, 1e-6)[:, None]
    tl.store(DQ_OUT + ix, dq, r[:, None] < rows)
    tl.store(DK_OUT + ix, dk, r[:, None] < rows)


def _aligned_float(tensor):
    tensor = tensor.to(dtype=torch.float32, memory_format=torch.contiguous_format).contiguous()
    if tensor.data_ptr() % 16:
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor


class _GDN2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, b, w, initial, cu, scale, normalize, save):
        batch, tokens, hk, kd = q.shape
        _, _, hv, vd = v.shape
        docs = cu.numel() - 1
        slots = triton.cdiv(batch * tokens, _CHUNK) + docs
        frames = slots * hv
        warps = _launch_warps(q.device)
        q, k, v, g, b, w = map(_aligned_float, (q, k, v, g, b, w))
        qn, kn = q, k
        if normalize and tokens:
            qn, kn = torch.empty_like(q), torch.empty_like(k)
            rows = batch * tokens * hk
            _normalized_qk[(triton.cdiv(rows, 16),)](q, k, qn, kn, rows, kd, 16, num_warps=warps)
        bounds = torch.zeros((slots, 2), device=q.device, dtype=torch.int64)
        _chunk_bounds[(docs,)](cu, bounds, _CHUNK, num_warps=warps)
        prefix = q.new_empty((frames, _CHUNK, kd))
        a = q.new_empty((frames, _CHUNK, _CHUNK))
        qk_causal, inverse = torch.empty_like(a), torch.empty_like(a)
        _prefix_decay[(frames, kd // 32)](bounds, g, prefix, hv, kd, _CHUNK, 32, num_warps=warps)
        _causal_coefficients[(frames, _CHUNK)](
            bounds,
            qn,
            kn,
            b,
            prefix,
            a,
            qk_causal,
            hk,
            hv,
            kd,
            _CHUNK,
            num_warps=warps,
        )
        _invert_unit_lower[(frames,)](bounds, a, inverse, hv, _CHUNK, num_warps=warps)
        initial = _aligned_float(initial) if initial is not None else q.new_zeros((docs, hv, kd, vd))
        state = torch.empty_like(initial)
        output = torch.empty_like(v)
        states = q.new_empty((frames, kd, vd))
        p = q.new_empty((frames, _CHUNK, vd))
        _scan_chunks[(docs, hv, vd // _VALUE_TILE)](
            cu, kn, v, b, w, prefix, inverse, initial, state, states, p, p, states, p,
            hk, hv, kd, vd, _VALUE_TILE, _CHUNK, False, num_warps=warps, num_stages=1,
        )  # fmt: skip
        _project_chunks[(frames, vd // _VALUE_TILE)](
            bounds, qn, prefix, qk_causal, states, p, output, output, p, states, scale,
            hk, hv, kd, vd, _VALUE_TILE, _CHUNK, False, num_warps=warps,
        )  # fmt: skip
        if save:
            ctx.save_for_backward(cu, q, k, v, b, w, qn, kn, bounds, prefix, qk_causal, inverse, states, p)
            ctx.scale = scale
            ctx.normalize = normalize
            ctx.set_materialize_grads(False)
        return output, state

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dlast):
        cu, q, k, v, b, w, qn, kn, bounds, prefix, qk_causal, inverse, states, p = ctx.saved_tensors
        _, _, hk, kd = q.shape
        _, _, hv, vd = v.shape
        docs = cu.numel() - 1
        frames = prefix.shape[0]
        warps = _launch_warps(q.device)
        do = _aligned_float(do) if do is not None else torch.zeros_like(v)
        dlast = _aligned_float(dlast) if dlast is not None else q.new_zeros((docs, hv, kd, vd))
        dfirst = torch.empty_like(dlast)
        ds, dz = torch.empty_like(states), torch.empty_like(p)
        ds0, dp0 = torch.empty_like(states), torch.empty_like(p)
        _project_chunks[(frames, vd // _VALUE_TILE)](
            bounds, qn, prefix, qk_causal, states, p, do, do, dp0, ds0, ctx.scale,
            hk, hv, kd, vd, _VALUE_TILE, _CHUNK, True, num_warps=warps,
        )  # fmt: skip
        _scan_chunks[(docs, hv, vd // _VALUE_TILE)](
            cu, kn, v, b, w, prefix, inverse, dlast, dfirst, ds, p, dp0, ds0, dz,
            hk, hv, kd, vd, _VALUE_TILE, _CHUNK, True, num_warps=warps, num_stages=1,
        )  # fmt: skip
        del ds0, dp0
        da, dl = torch.empty_like(qk_causal), torch.empty_like(qk_causal)
        _gradient_matrices[(frames, _CHUNK // 16, _CHUNK // 16)](
            bounds, p, dz, do, da, dl, ctx.scale, hv, vd, _CHUNK, 16, num_warps=warps,
        )  # fmt: skip
        dq0, du0, dk1 = (torch.empty_like(prefix) for _ in range(3))
        dg_boundary = q.new_empty((2, frames, _CHUNK, kd))
        _gradient_boundary[(frames, kd // 16)](
            bounds, qn, kn, b, prefix, states, ds, p, dz, do, dq0, du0, dk1, dg_boundary,
            ctx.scale, hk, hv, kd, vd, _CHUNK, 16, 32, num_warps=warps, num_stages=1,
        )  # fmt: skip
        del ds
        dg_pair = torch.empty_like(prefix)
        for level in range(1, _CHUNK.bit_length()):
            _pair_decay[(frames, _CHUNK >> level, kd // 4)](
                bounds, qn, kn, b, prefix, da, dl, dg_pair, hk, hv, kd, level, num_warps=warps,
            )  # fmt: skip
        q_parts, k_parts, db, dg = (torch.empty_like(b) for _ in range(4))
        _gradient_channels[(frames, _CHUNK, kd // 16)](
            bounds, qn, kn, b, prefix, da, dl, dq0, du0, dk1, dg_boundary, dg_pair,
            q_parts, k_parts, db, dg, hk, hv, kd, _CHUNK, 16, num_warps=warps,
        )  # fmt: skip
        del da, dl, dq0, du0, dk1, dg_boundary, dg_pair
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        rows = q.numel() // kd
        if rows:
            _reduce_grouped[(triton.cdiv(rows, 16),)](
                q_parts, k_parts, q, k, qn, kn, dq, dk, rows, kd, hv // hk, ctx.normalize, 16, num_warps=warps,
            )  # fmt: skip
        dv, dw = torch.empty_like(v), torch.empty_like(w)
        _gradient_values[(frames, _CHUNK // 16)](bounds, v, w, dz, dv, dw, hv, vd, _CHUNK, 16, num_warps=warps)
        return dq, dk, dv, dg, db, dw, dfirst if ctx.needs_input_grad[6] else None, None, None, None, None


def chunk_gdn2(
    q,
    k,
    v,
    g,
    b,
    w,
    *,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=True,
    state_v_first=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run 64-token WY chunks. The output uses v.dtype; the final state uses fp32."""
    _validate_inputs(q, k, v, g, b, w, initial_state, cu_seqlens, state_v_first=state_v_first, triton_path=True)
    if resolve_gdn2_backend(q.device) == "fla_gva":
        if q.shape[2] != v.shape[2]:
            raise NotImplementedError(
                "HALO_GDN2_BACKEND=fla_gva does not support grouped value heads (num_v_heads != num_k_heads) "
                "until native-GVA kernels are added; use equal key/value heads or HALO_GDN2_BACKEND=triton_clean_room."
            )
        cu_fla = cu_seqlens.to(device=q.device, dtype=torch.int64) if cu_seqlens is not None else None
        init_fla = (
            initial_state.transpose(-2, -1).contiguous()
            if initial_state is not None and state_v_first
            else (initial_state.contiguous() if initial_state is not None else None)
        )
        out, state = _fla_chunk_gdn2(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            b.contiguous(),
            w.contiguous(),
            scale=scale,
            initial_state=init_fla,
            output_final_state=output_final_state,
            cu_seqlens=cu_fla,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if not output_final_state:
            return out.to(v.dtype), None
        final_state = state.transpose(-2, -1).contiguous() if state_v_first and state is not None else state
        return out.to(v.dtype), final_state
    cu = _sequence_bounds(q, cu_seqlens)
    scale = q.size(-1) ** -0.5 if scale is None else float(scale)
    if initial_state is not None and state_v_first:
        initial_state = initial_state.transpose(-2, -1)
    save = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, g, b, w, initial_state)
    )
    out, state = _GDN2.apply(q, k, v, g, b, w, initial_state, cu, scale, use_qk_l2norm_in_kernel, save)
    if not output_final_state:
        return out.to(v.dtype), None
    return out.to(v.dtype), state.transpose(-2, -1).contiguous() if state_v_first else state


@triton.jit(do_not_specialize=["scale"])
def _recurrent(
    CU,
    Q,
    Key,
    V,
    G,
    B,
    W,
    Initial,
    Out,
    Final,
    scale,
    HK: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    BV: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    doc, head = tl.program_id(0), tl.program_id(1)
    start, end = tl.load(CU + doc), tl.load(CU + doc + 1)
    d = tl.arange(0, K)
    v = tl.program_id(2) * BV + tl.arange(0, BV)
    ix = (doc.to(tl.int64) * HV + head) * K * D + d[:, None] * D + v[None, :]
    state = tl.load(Initial + ix)
    for t in range(start, end):
        qk = (t * HK + head // (HV // HK)) * K + d
        q, k = tl.load(Q + qk), tl.load(Key + qk)
        if NORMALIZE:
            q /= tl.maximum(tl.sqrt(tl.sum(q * q, 0)), 1e-6)
            k /= tl.maximum(tl.sqrt(tl.sum(k * k, 0)), 1e-6)
        key_gate = (t * HV + head) * K + d
        values = (t * HV + head) * D + v
        u = tl.load(B + key_gate) * k
        z = tl.load(W + values) * tl.load(V + values)
        decayed = state * tl.exp(tl.load(G + key_gate))[:, None]
        p = z - tl.sum(u[:, None] * decayed, 0)
        state = decayed + k[:, None] * p[None, :]
        tl.store(Out + values, tl.sum(q[:, None] * state, 0) * scale)
    tl.store(Final + ix, state)


@torch.no_grad()
def fused_recurrent_gdn2(
    q,
    k,
    v,
    g,
    b,
    w,
    *,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=True,
    state_v_first=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate the recurrent state update for inference; use chunk_gdn2 for gradients."""
    _validate_inputs(q, k, v, g, b, w, initial_state, cu_seqlens, state_v_first=state_v_first, triton_path=True)
    if resolve_gdn2_backend(q.device) == "fla_gva":
        if q.shape[2] != v.shape[2]:
            raise NotImplementedError(
                "HALO_GDN2_BACKEND=fla_gva does not support grouped value heads (num_v_heads != num_k_heads) "
                "until native-GVA kernels are added; use equal key/value heads or HALO_GDN2_BACKEND=triton_clean_room."
            )
        cu_fla = cu_seqlens.to(device=q.device, dtype=torch.int64) if cu_seqlens is not None else None
        init_fla = (
            initial_state.transpose(-2, -1).contiguous()
            if initial_state is not None and state_v_first
            else (initial_state.contiguous() if initial_state is not None else None)
        )
        out, final = _fla_fused_recurrent_gdn2(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.contiguous(),
            b.contiguous(),
            w.contiguous(),
            scale=scale,
            initial_state=init_fla,
            output_final_state=output_final_state,
            cu_seqlens=cu_fla,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        if not output_final_state:
            return out.to(v.dtype), None
        final_state = final.transpose(-2, -1).contiguous() if state_v_first and final is not None else final
        return out.to(v.dtype), final_state
    cu = _sequence_bounds(q, cu_seqlens)
    hk, kd = q.shape[2:]
    hv, vd = v.shape[2:]
    scale = kd**-0.5 if scale is None else float(scale)
    dtype = v.dtype
    q, k, v, g, b, w = map(_aligned_float, (q, k, v, g, b, w))
    docs = cu.numel() - 1
    if initial_state is None:
        initial = q.new_zeros((docs, hv, kd, vd))
    else:
        initial = _aligned_float(initial_state.transpose(-2, -1) if state_v_first else initial_state)
    out, final = torch.empty_like(v), torch.empty_like(initial)
    _recurrent[(docs, hv, vd // _VALUE_TILE)](
        cu, q, k, v, g, b, w, initial, out, final, scale, hk, hv, kd, vd, _VALUE_TILE,
        use_qk_l2norm_in_kernel, num_warps=_launch_warps(q.device),
    )  # fmt: skip
    if not output_final_state:
        return out.to(dtype), None
    return out.to(dtype), final.transpose(-2, -1).contiguous() if state_v_first else final


def warm_gdn2_kernels(
    device,
    dtype,
    num_k_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    *,
    state_v_first=False,
) -> None:
    """Precompile the shape-independent chunk, backward, and decode launches on this rank."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("warm_gdn2_kernels requires a CUDA device")
    with torch.cuda.device(device), torch.inference_mode(False), torch.enable_grad():
        tokens = _CHUNK + 3
        qshape = (1, tokens, num_k_heads, head_k_dim)
        vshape = (1, tokens, num_v_heads, head_v_dim)
        gshape = (1, tokens, num_v_heads, head_k_dim)
        args = tuple(
            torch.zeros(shape, dtype=ty, device=device, requires_grad=True)
            for shape, ty in zip(
                (qshape, qshape, vshape, gshape, gshape, vshape),
                (dtype,) * 3 + (torch.float32, dtype, dtype),
                strict=True,
            )
        )
        packed = torch.tensor((0, 1, tokens), device=device, dtype=torch.int64)
        for cu, docs in ((None, 1), (packed, 2)):
            kd, vd = (head_v_dim, head_k_dim) if state_v_first else (head_k_dim, head_v_dim)
            state = torch.zeros((docs, num_v_heads, kd, vd), device=device, requires_grad=True)
            for normalize in (True, False):
                opts = {
                    "cu_seqlens": cu,
                    "use_qk_l2norm_in_kernel": normalize,
                    "state_v_first": state_v_first,
                }
                out, last = chunk_gdn2(*args, initial_state=state, output_final_state=True, **opts)
                torch.autograd.grad((out, last), (*args, state), (torch.zeros_like(out), torch.zeros_like(last)))
                with torch.no_grad():
                    chunk_gdn2(*args, **opts)
                    fused_recurrent_gdn2(*args, initial_state=state, output_final_state=True, **opts)
                    fused_recurrent_gdn2(*args, **opts)
        torch.cuda.synchronize(device)
