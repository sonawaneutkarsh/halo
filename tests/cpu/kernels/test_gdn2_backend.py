#!/usr/bin/env python
"""CPU unit tests for GDN-2 backend selection, SM-aware launch warps, and FLA routing."""

from __future__ import annotations

import inspect

import pytest
import torch

import halo.kernels.gdn2 as gdn2_mod
from halo.kernels.gdn2 import (
    _BACKEND_ENV_NAME,
    _fla_chunk_gdn2,
    _fla_fused_recurrent_gdn2,
    _launch_warps,
    chunk_gdn2,
    fused_recurrent_gdn2,
    resolve_gdn2_backend,
)


@pytest.mark.parametrize(
    ("is_cuda", "capability", "expected"),
    [
        (False, (8, 0), "triton_clean_room"),
        (True, (8, 0), "fla_gva"),
        (True, (8, 6), "fla_gva"),
        (True, (9, 0), "triton_clean_room"),
        (True, (10, 0), "triton_clean_room"),
        (True, (10, 3), "triton_clean_room"),
    ],
)
def test_auto_backend_resolves_by_device_capability(monkeypatch, is_cuda, capability, expected):
    monkeypatch.delenv(_BACKEND_ENV_NAME, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: is_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: capability)
    device = torch.device("cuda" if is_cuda else "cpu")
    assert resolve_gdn2_backend(device) == expected


@pytest.mark.parametrize("explicit", ["fla_gva", "triton_clean_room"])
def test_explicit_backend_env_overrides_auto(monkeypatch, explicit):
    monkeypatch.setenv(_BACKEND_ENV_NAME, explicit)
    assert resolve_gdn2_backend(torch.device("cpu")) == explicit


def test_invalid_backend_env_raises(monkeypatch):
    monkeypatch.setenv(_BACKEND_ENV_NAME, "unsupported_backend")
    with pytest.raises(ValueError, match=_BACKEND_ENV_NAME):
        resolve_gdn2_backend(torch.device("cpu"))


def test_launch_warps_selects_2_on_sm10x_and_4_otherwise(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))
    assert _launch_warps(torch.device("cuda")) == 2
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    assert _launch_warps(torch.device("cuda")) == 4
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _launch_warps(torch.device("cpu")) == 4


def test_fla_gva_rejects_grouped_heads(monkeypatch):
    monkeypatch.setenv(_BACKEND_ENV_NAME, "fla_gva")
    monkeypatch.setattr(gdn2_mod, "_validate_inputs", lambda *args, **kwargs: None)
    q = torch.randn(1, 8, 2, 16)
    k = torch.randn(1, 8, 2, 16)
    v = torch.randn(1, 8, 4, 16)
    g = -torch.rand(1, 8, 4, 16)
    b = torch.rand(1, 8, 4, 16)
    w = torch.rand(1, 8, 4, 16)
    with pytest.raises(NotImplementedError, match="grouped value heads"):
        chunk_gdn2(q, k, v, g, b, w)
    with pytest.raises(NotImplementedError, match="grouped value heads"):
        fused_recurrent_gdn2(q[:, :1], k[:, :1], v[:, :1], g[:, :1], b[:, :1], w[:, :1])


def test_fla_gva_dispatch_forwards_args_and_transposes_state_v_first(monkeypatch):
    monkeypatch.setenv(_BACKEND_ENV_NAME, "fla_gva")
    monkeypatch.setattr(gdn2_mod, "_validate_inputs", lambda *args, **kwargs: None)
    seen_chunk = {}
    seen_recurrent = {}

    def fake_chunk(*args, **kwargs):
        seen_chunk["args"] = args
        seen_chunk["kwargs"] = kwargs
        init = kwargs["initial_state"]
        return args[2].clone(), init.clone() if init is not None else torch.zeros(2, 2, 16, 8)

    def fake_recurrent(*args, **kwargs):
        seen_recurrent["args"] = args
        seen_recurrent["kwargs"] = kwargs
        init = kwargs["initial_state"]
        return args[2].clone(), init.clone() if init is not None else torch.zeros(2, 2, 16, 8)

    monkeypatch.setattr(gdn2_mod, "_fla_chunk_gdn2", fake_chunk)
    monkeypatch.setattr(gdn2_mod, "_fla_fused_recurrent_gdn2", fake_recurrent)

    q = torch.randn(1, 8, 2, 16)
    k = torch.randn(1, 8, 2, 16)
    v = torch.randn(1, 8, 2, 8)
    g = -torch.rand(1, 8, 2, 16)
    b = torch.rand(1, 8, 2, 16)
    w = torch.rand(1, 8, 2, 8)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    init_v_first = torch.randn(2, 2, 8, 16)

    out_c, state_c = chunk_gdn2(
        q,
        k,
        v,
        g,
        b,
        w,
        initial_state=init_v_first,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        state_v_first=True,
    )
    assert out_c.shape == v.shape
    assert state_c is not None and state_c.shape == (2, 2, 8, 16)
    assert seen_chunk["kwargs"]["initial_state"].shape == (2, 2, 16, 8)
    assert torch.allclose(state_c, init_v_first)
    assert "state_v_first" not in seen_chunk["kwargs"]
    assert seen_chunk["kwargs"]["cu_seqlens"].dtype == torch.int64
    assert seen_chunk["kwargs"]["use_qk_l2norm_in_kernel"] is True

    out_r, state_r = fused_recurrent_gdn2(
        q[:, :1],
        k[:, :1],
        v[:, :1],
        g[:, :1],
        b[:, :1],
        w[:, :1],
        initial_state=init_v_first[:1],
        output_final_state=True,
        state_v_first=True,
    )
    assert out_r.shape == v[:, :1].shape
    assert state_r is not None and state_r.shape == (1, 2, 8, 16)
    assert seen_recurrent["kwargs"]["initial_state"].shape == (1, 2, 16, 8)
    assert torch.allclose(state_r, init_v_first[:1])
    assert "state_v_first" not in seen_recurrent["kwargs"]


def test_fla_gdn2_signatures_match_wrapper_when_installed():
    if _fla_chunk_gdn2 is None or _fla_fused_recurrent_gdn2 is None:
        pytest.skip("flash-linear-attention fla.ops.gdn2 not installed in this environment")
    chunk_sig = inspect.signature(_fla_chunk_gdn2)
    rec_sig = inspect.signature(_fla_fused_recurrent_gdn2)
    chunk_params = set(chunk_sig.parameters)
    rec_params = set(rec_sig.parameters)
    for expected in ("scale", "initial_state", "output_final_state", "cu_seqlens", "use_qk_l2norm_in_kernel"):
        assert expected in chunk_params, f"fla chunk_gdn2 missing {expected!r}: sig={chunk_sig}"
        assert expected in rec_params, f"fla fused_recurrent_gdn2 missing {expected!r}: sig={rec_sig}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
