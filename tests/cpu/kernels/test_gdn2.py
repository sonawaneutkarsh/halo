#!/usr/bin/env python
"""GDN-2 reference recurrence, document isolation, and API guards."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.gdn2 import chunk_gdn2, fused_recurrent_gdn2, reference_gdn2


@pytest.fixture
def generator():
    return torch.Generator().manual_seed(315)


def _build_inputs(generator, *, batch=1, tokens=5, key_heads=2, value_heads=6, key_dim=3, value_dim=2):
    key_shape = (batch, tokens, key_heads, key_dim)
    key_gate_shape = (batch, tokens, value_heads, key_dim)
    value_shape = (batch, tokens, value_heads, value_dim)
    q = torch.randn(key_shape, generator=generator, dtype=torch.float64)
    k = torch.randn(key_shape, generator=generator, dtype=torch.float64)
    v = torch.randn(value_shape, generator=generator, dtype=torch.float64)
    g = -torch.rand(key_gate_shape, generator=generator, dtype=torch.float64)
    b = torch.rand(key_gate_shape, generator=generator, dtype=torch.float64)
    w = torch.rand(value_shape, generator=generator, dtype=torch.float64)
    return q, k, v, g, b, w


def _scalar_delta_rule(q, k, v, decay, beta, state):
    """A scalar delta update predicts a value from the decayed state and writes the residual."""
    group_size = v.size(2) // q.size(2)
    q = F.normalize(q, dim=-1, eps=1e-6).repeat_interleave(group_size, dim=2)
    k = F.normalize(k, dim=-1, eps=1e-6).repeat_interleave(group_size, dim=2)
    output = []
    for t in range(q.size(1)):
        state = decay[:, t, :, None, None].exp() * state
        prediction = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        residual = beta[:, t, :, None] * (v[:, t] - prediction)
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, t], residual)
        output.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state) / q.size(-1) ** 0.5)
    return torch.stack(output, dim=1), state


def test_scalar_collapse_matches_naive_gdn1_for_three_value_heads_per_key_head(generator):
    q, k, v, g, b, _ = _build_inputs(generator, key_heads=16, value_heads=48, key_dim=64, value_dim=64)
    decay, beta = g[..., 0], b[..., 0]
    initial = torch.randn(1, 48, 64, 64, generator=generator, dtype=torch.float64)
    expected = _scalar_delta_rule(q, k, v, decay, beta, initial)
    actual = reference_gdn2(
        q,
        k,
        v,
        decay.unsqueeze(-1).expand_as(g),
        beta.unsqueeze(-1).expand_as(b),
        beta.unsqueeze(-1).expand_as(v),
        initial_state=initial,
        output_final_state=True,
    )
    torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("warm_start", [False, True])
def test_packed_documents_have_independent_outputs_states_and_gradients(generator, offset_dtype, warm_start):
    edges = (0, 2, 5, 6)
    inputs = tuple(x.requires_grad_() for x in _build_inputs(generator, tokens=edges[-1]))
    initial = (
        torch.randn(3, 6, 3, 2, generator=generator, dtype=torch.float64, requires_grad=True) if warm_start else None
    )
    parameters = inputs if initial is None else (*inputs, initial)
    output, states = reference_gdn2(
        *inputs,
        cu_seqlens=torch.tensor(edges, dtype=offset_dtype),
        initial_state=initial,
        output_final_state=True,
    )
    assert output.shape == (1, 6, 6, 2)
    assert states.shape == (3, 6, 3, 2)
    for doc, (start, end) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        segment = tuple(x[:, start:end].detach().requires_grad_() for x in inputs)
        segment_initial = None if initial is None else initial[doc : doc + 1].detach().requires_grad_()
        segment_parameters = segment if segment_initial is None else (*segment, segment_initial)
        alone_output, alone_state = reference_gdn2(*segment, initial_state=segment_initial, output_final_state=True)
        packed_output, packed_state = output[:, start:end], states[doc : doc + 1]
        torch.testing.assert_close(packed_output, alone_output, atol=0, rtol=0)
        torch.testing.assert_close(packed_state, alone_state, atol=0, rtol=0)

        packed_loss = packed_output.square().sum() + packed_state.square().sum()
        alone_loss = alone_output.square().sum() + alone_state.square().sum()
        packed_grads = torch.autograd.grad(packed_loss, parameters, retain_graph=doc < len(edges) - 2)
        alone_grads = torch.autograd.grad(alone_loss, segment_parameters)
        for packed_grad, alone_grad in zip(packed_grads[:6], alone_grads[:6], strict=True):
            expected = torch.zeros_like(packed_grad)
            expected[:, start:end] = alone_grad
            torch.testing.assert_close(packed_grad, expected, atol=0, rtol=0)
        if initial is not None:
            expected = torch.zeros_like(initial)
            expected[doc : doc + 1] = alone_grads[-1]
            torch.testing.assert_close(packed_grads[-1], expected, atol=0, rtol=0)


def test_value_first_state_matches_key_first_for_rectangular_states(generator):
    inputs = _build_inputs(generator, batch=2)
    initial = torch.randn(2, 6, 3, 2, generator=generator, dtype=torch.float64)
    output, state = reference_gdn2(*inputs, initial_state=initial, output_final_state=True, scale=0.17)
    transposed_output, transposed_state = reference_gdn2(
        *inputs, initial_state=initial.transpose(-1, -2), output_final_state=True, scale=0.17, state_v_first=True
    )
    torch.testing.assert_close(transposed_output, output, atol=0, rtol=0)
    torch.testing.assert_close(transposed_state, state.transpose(-1, -2), atol=0, rtol=0)


@pytest.mark.parametrize("normalize", [False, True])
def test_reference_gradcheck(generator, normalize):
    inputs = _build_inputs(generator, tokens=2, key_heads=1, value_heads=2)
    initial = torch.randn(1, 2, 3, 2, generator=generator, dtype=torch.float64)

    def recurrence(q, k, v, g, b, w, state):
        return reference_gdn2(
            q, k, v, g, b, w, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=normalize
        )

    assert torch.autograd.gradcheck(recurrence, tuple(x.requires_grad_() for x in (*inputs, initial)))


def test_normalization_clamps_small_norms(generator):
    q = torch.tensor([[[[3e-7, 4e-7]]]], dtype=torch.float64)
    k = torch.tensor([[[[0.0, 5e-7]]]], dtype=torch.float64)
    v = torch.full((1, 1, 1, 1), 3.0, dtype=torch.float64)
    output, state = reference_gdn2(q, k, v, torch.zeros_like(k), torch.ones_like(k), torch.ones_like(v), scale=0.25)
    # Normalized q = [0.3, 0.4] and k = [0, 0.5]; the zero state makes this a pure write.
    torch.testing.assert_close(output, torch.full_like(v, 0.15), atol=1e-15, rtol=0)
    assert state is None


def test_reference_returns_selected_dtype_with_noncontiguous_inputs(generator):
    inputs = _build_inputs(generator)
    strided = tuple(
        torch.stack((x.bfloat16(), torch.zeros_like(x, dtype=torch.bfloat16)), dim=-1)[..., 0]
        for x in inputs
    )
    actual = reference_gdn2(*strided, dtype=torch.float32, output_final_state=True)
    expected = reference_gdn2(*(x.contiguous() for x in strided), output_final_state=True)
    assert all(x.dtype == torch.float32 for x in actual)
    torch.testing.assert_close(actual, tuple(x.float() for x in expected), atol=2e-7, rtol=2e-6)


def test_reference_rejects_unsupported_input_dtype(generator):
    _, k, v, g, b, w = _build_inputs(generator)
    with pytest.raises(ValueError, match=r"(?i)dtype|float"):
        reference_gdn2(torch.zeros_like(k, dtype=torch.int32), k, v, g, b, w)


def test_reference_rejects_nondivisible_heads(generator):
    inputs = _build_inputs(generator, key_heads=2, value_heads=3)
    with pytest.raises(ValueError, match=r"(?i)head|divisib"):
        reference_gdn2(*inputs)


def test_reference_rejects_packed_batch_larger_than_one(generator):
    inputs = _build_inputs(generator, batch=2)
    with pytest.raises(ValueError, match=r"(?i)cu_seqlens|packed"):
        reference_gdn2(*inputs, cu_seqlens=torch.tensor([0, 2, 5]))


def test_reference_rejects_one_initial_state_for_two_documents(generator):
    inputs = _build_inputs(generator)
    initial = torch.zeros(1, 6, 3, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="initial_state"):
        reference_gdn2(*inputs, cu_seqlens=torch.tensor([0, 2, 5]), initial_state=initial)


@pytest.mark.parametrize("op", [chunk_gdn2, fused_recurrent_gdn2])
def test_triton_paths_reject_cpu_tensors(generator, op):
    inputs = _build_inputs(generator, key_dim=64, value_dim=64)
    with pytest.raises(ValueError, match="CUDA|cuda"):
        op(*(x.float() for x in inputs))


@pytest.mark.parametrize("offsets", [(1, 5), (0, 3, 2, 5), (0, 3), (0.0, 5.0)])
def test_reference_rejects_invalid_packed_boundaries(generator, offsets):
    with pytest.raises(ValueError, match="cu_seqlens"):
        reference_gdn2(*_build_inputs(generator), cu_seqlens=torch.tensor(offsets))


def test_reference_rejects_fp16_decay(generator):
    q, k, v, g, b, w = _build_inputs(generator)
    with pytest.raises(ValueError, match="g dtype"):
        reference_gdn2(q, k, v, g.half(), b, w)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
