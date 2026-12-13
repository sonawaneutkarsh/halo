#!/usr/bin/env python
"""CPU tests for Qwen3.5 GDN-2 family patch, 3-gate converter, metrics callback, and GGUF export."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen3_5_modeling
from accelerate import PartialState
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import (
    Qwen3_5Config,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5TextConfig,
)

from halo.callbacks.factory import build_run_callbacks
from halo.callbacks.gdn2_metrics import GDN2MetricsCallback
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
from halo.model_loading.model_preparation import auto_load_model, resolve_auto_model_class
from halo.models.families.qwen3_5_gdn2 import (
    GDN2_LINEAR_ATTN_TYPE,
    LINEAR_ATTN_TYPE_FIELD,
    Qwen3_5GDN2Mixer,
    _torch_causal_conv1d,
    _torch_causal_conv1d_update,
    apply_qwen3_5_gdn2_patches,
    is_qwen3_5_gdn2_config,
)
from scripts.after_training.export_qwen3_5_gdn2_gguf import (
    ARCHITECTURE,
    export_bf16_gguf,
    make_export_plan,
)
from scripts.before_training.convert_qwen3_5_gdn2 import (
    LayerCalibrationStats,
    build_gdn2_gate_weights,
)
from tests.common.models import TINY_QWEN35_CONFIG
from tests.common.parallelism import make_parallelism_config
from tests.common.tiny_models import word_level_tokenizer


def _stock_tiny_config():
    return Qwen3_5TextConfig(**TINY_QWEN35_CONFIG)


def _gdn2_tiny_config():
    cfg = _stock_tiny_config()
    setattr(cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)
    return cfg


def test_patch_is_idempotent_and_strictly_config_gated():
    apply_qwen3_5_gdn2_patches()
    apply_qwen3_5_gdn2_patches()

    stock_cfg = _stock_tiny_config()
    assert not is_qwen3_5_gdn2_config(stock_cfg)
    stock_model = Qwen3_5ForCausalLM(stock_cfg)
    assert not any(isinstance(m, Qwen3_5GDN2Mixer) for m in stock_model.modules())
    assert any(isinstance(m, qwen3_5_modeling.Qwen3_5GatedDeltaNet) for m in stock_model.modules())

    gdn2_cfg = _gdn2_tiny_config()
    assert is_qwen3_5_gdn2_config(gdn2_cfg)
    gdn2_model = Qwen3_5ForCausalLM(gdn2_cfg)
    mixers = [m for m in gdn2_model.modules() if isinstance(m, Qwen3_5GDN2Mixer)]
    assert len(mixers) > 0
    for mixer in mixers:
        assert not hasattr(mixer, "in_proj_a")
        assert not hasattr(mixer, "in_proj_b")
        assert mixer.in_proj_decay.bias is None
        assert mixer.in_proj_erase.bias is None
        assert mixer.in_proj_write.bias is None


def test_tiled_conversion_matches_stock_qwen3_5_logits_and_non_gate_grads(monkeypatch):
    monkeypatch.setattr(
        qwen3_5_modeling,
        "causal_conv1d_fn",
        lambda x, w, bias=None, activation=None, seq_idx=None, **_kwargs: _torch_causal_conv1d(
            x, w, bias, activation=activation, seq_idx=seq_idx
        ),
    )
    monkeypatch.setattr(qwen3_5_modeling, "causal_conv1d_update", _torch_causal_conv1d_update)
    apply_qwen3_5_gdn2_patches()

    torch.manual_seed(0)
    stock_model = Qwen3_5ForCausalLM(_stock_tiny_config()).float().train()
    gdn2_model = Qwen3_5ForCausalLM(_gdn2_tiny_config()).float().train()

    incompatible = gdn2_model.load_state_dict(stock_model.state_dict(), strict=False)
    assert all(
        k.endswith((".in_proj_decay.weight", ".in_proj_erase.weight", ".in_proj_write.weight"))
        for k in incompatible.missing_keys
    )
    assert all(k.endswith((".in_proj_a.weight", ".in_proj_b.weight")) for k in incompatible.unexpected_keys)

    stock_linears = {int(m.layer_idx): m for name, m in stock_model.named_modules() if name.endswith(".linear_attn")}
    for name, m in gdn2_model.named_modules():
        if not name.endswith(".linear_attn"):
            continue
        assert isinstance(m, Qwen3_5GDN2Mixer)
        src = stock_linears[int(m.layer_idx)]
        qkv = src.in_proj_qkv.weight.detach()
        conv_w = src.conv1d.weight.squeeze(1).detach()
        w_decay, w_erase, w_write = build_gdn2_gate_weights(
            w_a=src.in_proj_a.weight.detach(),
            w_b=src.in_proj_b.weight.detach(),
            w_k=qkv[src.key_dim : 2 * src.key_dim],
            w_v=qkv[2 * src.key_dim : 2 * src.key_dim + src.value_dim],
            conv_weight_k=conv_w[src.key_dim : 2 * src.key_dim],
            conv_weight_v=conv_w[2 * src.key_dim : 2 * src.key_dim + src.value_dim],
            num_k_heads=src.num_k_heads,
            num_v_heads=src.num_v_heads,
            key_head_dim=src.head_k_dim,
            value_head_dim=src.head_v_dim,
            layer_index=0,
            num_linear_layers=len(stock_linears),
            init_mode="tiled",
        )
        m.in_proj_decay.weight.data.copy_(w_decay)
        m.in_proj_erase.weight.data.copy_(w_erase)
        m.in_proj_write.weight.data.copy_(w_write)

    # Single-layer tiled parity on unit-scale activations holds tightly (<= 1e-4).
    layer_stock = stock_linears[next(iter(stock_linears))]
    layer_gdn2 = next(
        m
        for name, m in gdn2_model.named_modules()
        if name.endswith(".linear_attn") and int(m.layer_idx) == int(layer_stock.layer_idx)
    )
    x_unit = torch.randn(1, 8, TINY_QWEN35_CONFIG["hidden_size"])
    with torch.no_grad():
        assert torch.allclose(layer_gdn2(x_unit), layer_stock(x_unit), atol=1e-4, rtol=1e-4)

    input_ids = torch.randint(0, TINY_QWEN35_CONFIG["vocab_size"], (2, 16))
    stock_logits = stock_model(input_ids=input_ids, use_cache=False).logits
    gdn2_logits = gdn2_model(input_ids=input_ids, use_cache=False).logits
    assert torch.allclose(gdn2_logits, stock_logits, atol=2e-3, rtol=2e-3)

    stock_logits.square().mean().backward()
    gdn2_logits.square().mean().backward()
    stock_grads = dict(stock_model.named_parameters())
    for name, param in gdn2_model.named_parameters():
        if name.endswith((".in_proj_decay.weight", ".in_proj_erase.weight", ".in_proj_write.weight")):
            assert param.grad is not None and torch.isfinite(param.grad).all()
            continue
        assert torch.allclose(param.grad, stock_grads[name].grad, atol=2e-3, rtol=2e-3), f"Grad mismatch at {name}"


def test_packed_seq_idx_and_cu_seqlens_isolate_documents():
    torch.manual_seed(1)
    mixer = Qwen3_5GDN2Mixer(_gdn2_tiny_config(), layer_idx=0).float().eval()
    doc1 = torch.randn(1, 6, mixer.hidden_size)
    doc2 = torch.randn(1, 7, mixer.hidden_size)

    with torch.no_grad():
        out1 = mixer(doc1)
        out2 = mixer(doc2)
        packed_in = torch.cat([doc1, doc2], dim=1)
        seq_idx = torch.tensor([[0] * 6 + [1] * 7], dtype=torch.int32)
        cu_seqlens = torch.tensor([0, 6, 13], dtype=torch.int32)
        packed_out = mixer(packed_in, seq_idx=seq_idx, cu_seqlens=cu_seqlens)
        unmarked_out = mixer(packed_in)

    assert torch.allclose(packed_out[:, :6], out1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(packed_out[:, 6:], out2, atol=1e-5, rtol=1e-5)
    assert (unmarked_out[:, 6:] - out2).abs().max().item() > 1e-2


def test_three_gate_converter_is_uncoupled_and_diverse():
    torch.manual_seed(2)
    hidden, hk, hv, dk, dv = 16, 2, 4, 8, 8
    w_a = torch.randn(hv, hidden)
    w_b = torch.randn(hv, hidden)
    w_k = torch.randn(hk * dk, hidden)
    w_v = torch.randn(hv * dv, hidden)
    conv_k = torch.randn(hk * dk, 4)
    conv_v = torch.randn(hv * dv, 4)
    stats = LayerCalibrationStats(
        v_star=torch.randn(hidden, dtype=torch.float64),
        v_star_cv=1.2,
        key_persistence=torch.rand(hk, dk),
        corr_k=torch.rand(hk, dk) * 0.8 + 0.1,
        corr_v=torch.rand(hv, dv) * 0.8 + 0.1,
        x_rms=1.5,
    )
    kw = {
        "w_a": w_a,
        "w_b": w_b,
        "w_k": w_k,
        "w_v": w_v,
        "conv_weight_k": conv_k,
        "conv_weight_v": conv_v,
        "num_k_heads": hk,
        "num_v_heads": hv,
        "key_head_dim": dk,
        "value_head_dim": dv,
        "layer_index": 1,
        "num_linear_layers": 4,
        "init_mode": "inductive_bias",
        "stats": stats,
    }
    wd0, we0, ww0 = build_gdn2_gate_weights(**kw, lambda_d=0.3, lambda_b=0.2, lambda_w=0.2)
    wd1, we1, ww1 = build_gdn2_gate_weights(**kw, lambda_d=0.6, lambda_b=0.2, lambda_w=0.2)
    wd2, we2, ww2 = build_gdn2_gate_weights(**kw, lambda_d=0.3, lambda_b=0.5, lambda_w=0.2)
    wd3, we3, ww3 = build_gdn2_gate_weights(**kw, lambda_d=0.3, lambda_b=0.2, lambda_w=0.5)

    assert not torch.equal(wd0, wd1) and torch.equal(we0, we1) and torch.equal(ww0, ww1)
    assert torch.equal(wd0, wd2) and not torch.equal(we0, we2) and torch.equal(ww0, ww2)
    assert torch.equal(wd0, wd3) and torch.equal(we0, we3) and not torch.equal(ww0, ww3)

    x = torch.randn(2, 5, hidden)
    b = torch.sigmoid(x @ we0.T).reshape(2, 5, hv, dk)
    w = torch.sigmoid(x @ ww0.T).reshape(2, 5, hv, dv)
    assert b.var(dim=-1, unbiased=False).mean().item() > 0.0
    assert torch.linalg.vector_norm(b - w, dim=-1).mean().item() > 0.0


def test_gdn2_metrics_callback_auto_wires_logs_and_raises_on_nan():
    apply_qwen3_5_gdn2_patches()
    parallel = make_parallelism_config(world_size=1, gpus_per_node=1)
    cb_args = SimpleNamespace(
        enable_efficiency_metrics=False,
        enable_moe_metrics=False,
        enable_torch_profiler=False,
    )
    train_cfg = SimpleNamespace(logging_steps=2, logging_first_step=False, gradient_accumulation_steps=1)

    stock_model = Qwen3_5ForCausalLM(_stock_tiny_config())
    stock_cbs = build_run_callbacks(cb_args, train_cfg, stock_model, parallel, balancing_mode="none")
    assert not any(isinstance(cb, GDN2MetricsCallback) for cb in stock_cbs)

    gdn2_model = Qwen3_5ForCausalLM(_gdn2_tiny_config()).float().eval()
    gdn2_cbs = build_run_callbacks(cb_args, train_cfg, gdn2_model, parallel, balancing_mode="none")
    gdn2_cb = next(cb for cb in gdn2_cbs if isinstance(cb, GDN2MetricsCallback))
    assert gdn2_cb.log_every_n_steps == 2

    state = SimpleNamespace(global_step=0)
    control = SimpleNamespace()
    gdn2_cb.on_train_begin(train_cfg, state, control, model=gdn2_model)

    # Step 1 (global_step 0 -> 1): non-logging step disables recording.
    gdn2_cb.on_step_begin(train_cfg, state, control, model=gdn2_model)
    assert all(not m._record_gdn2_stats for m in gdn2_cb._mixers)
    with torch.no_grad():
        gdn2_model(input_ids=torch.randint(0, 64, (1, 8)), use_cache=False)
    state.global_step = 1
    logs: dict[str, float] = {}
    gdn2_cb.on_step_end(train_cfg, state, control, model=gdn2_model)
    gdn2_cb.on_log(train_cfg, state, control, logs=logs)
    assert logs == {}

    # Step 2 (global_step 1 -> 2): logging step records finite GDN-2 stats.
    gdn2_cb.on_step_begin(train_cfg, state, control, model=gdn2_model)
    assert all(m._record_gdn2_stats for m in gdn2_cb._mixers)
    with torch.no_grad():
        gdn2_model(input_ids=torch.randint(0, 64, (1, 8)), use_cache=False)
    state.global_step = 2
    gdn2_cb.on_step_end(train_cfg, state, control, model=gdn2_model)
    gdn2_cb.on_log(train_cfg, state, control, logs=logs)
    assert set(logs) == {"gdn2/var_b", "gdn2/b_w_l2", "gdn2/mean_decay", "gdn2/max_state_norm"}
    assert all(m._record_gdn2_stats is False for m in gdn2_cb._mixers)

    # Non-finite reading raises FloatingPointError.
    gdn2_cb._mixers[0]._last_gdn2_stats = {
        "var_b": float("nan"),
        "b_w_l2": 0.1,
        "mean_decay": 0.5,
        "max_state_norm": 1.0,
    }
    with pytest.raises(FloatingPointError, match="non-finite GDN-2 metric"):
        gdn2_cb.on_step_end(train_cfg, state, control, model=gdn2_model)


def test_gguf_export_plan_passthrough_and_gdn1_fallback(tmp_path):
    cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "hidden_size": 8,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_num_value_heads": 2,
        },
    }

    gdn2_dir = tmp_path / "gdn2"
    gdn2_dir.mkdir()
    (gdn2_dir / "config.json").write_text(json.dumps(cfg))
    save_file(
        {
            "model.layers.0.linear_attn.A_log": torch.zeros(2, dtype=torch.float32),
            "model.layers.0.linear_attn.in_proj_decay.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
            "model.layers.0.linear_attn.in_proj_erase.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
            "model.layers.0.linear_attn.in_proj_write.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
        },
        str(gdn2_dir / "model.safetensors"),
    )
    gdn2_plan = make_export_plan(gdn2_dir)
    assert [t.repeats for t in gdn2_plan] == [1, 1, 1, 1]
    assert {t.name: (t.source.dtype, t.shape) for t in gdn2_plan} == {
        "model.layers.0.linear_attn.A_log": ("F32", (2,)),
        "model.layers.0.linear_attn.in_proj_decay.weight": ("BF16", (8, 8)),
        "model.layers.0.linear_attn.in_proj_erase.weight": ("BF16", (8, 8)),
        "model.layers.0.linear_attn.in_proj_write.weight": ("BF16", (8, 8)),
    }

    gdn1_dir = tmp_path / "gdn1"
    gdn1_dir.mkdir()
    (gdn1_dir / "config.json").write_text(json.dumps(cfg))
    save_file(
        {
            "model.layers.0.linear_attn.in_proj_a.weight": torch.zeros(2, 8, dtype=torch.bfloat16),
            "model.layers.0.linear_attn.in_proj_b.weight": torch.zeros(2, 8, dtype=torch.bfloat16),
        },
        str(gdn1_dir / "model.safetensors"),
    )
    gdn1_plan = make_export_plan(gdn1_dir)
    assert [(t.name, t.repeats, t.shape) for t in gdn1_plan] == [
        ("model.layers.0.linear_attn.in_proj_decay.weight", 4, (8, 8)),
        ("model.layers.0.linear_attn.in_proj_erase.weight", 4, (8, 8)),
        ("model.layers.0.linear_attn.in_proj_write.weight", 4, (8, 8)),
    ]

    gguf_mod = pytest.importorskip("gguf")
    out_gguf = tmp_path / "out.gguf"
    assert export_bf16_gguf(gdn2_dir, out_gguf) == 4
    reader = gguf_mod.GGUFReader(str(out_gguf))
    arch_field = reader.get_field("general.architecture")
    assert arch_field is not None
    assert bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8") == ARCHITECTURE
    by_name = {tensor.name: tensor.tensor_type for tensor in reader.tensors}
    assert by_name["model.layers.0.linear_attn.A_log"] == gguf_mod.GGMLQuantizationType.F32
    assert by_name["model.layers.0.linear_attn.in_proj_decay.weight"] == gguf_mod.GGMLQuantizationType.BF16


def test_cached_prefill_and_single_token_decode_work_on_cpu():
    apply_qwen3_5_gdn2_patches()
    cfg = _gdn2_tiny_config()
    model = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        prefill = model(input_ids=torch.randint(0, cfg.vocab_size, (1, 6)), use_cache=True)
        assert prefill.past_key_values is not None
        decode = model(
            input_ids=torch.randint(0, cfg.vocab_size, (1, 1)),
            past_key_values=prefill.past_key_values,
            use_cache=True,
        )
    assert decode.logits.shape == (1, 1, cfg.vocab_size)
    assert torch.isfinite(decode.logits).all()


def test_metrics_callback_skips_peft_original_module_clones():
    cfg = _gdn2_tiny_config()
    active = Qwen3_5GDN2Mixer(cfg, layer_idx=0)
    frozen = Qwen3_5GDN2Mixer(cfg, layer_idx=0)
    wrapper = nn.Module()
    wrapper.linear_attn = nn.ModuleDict(
        {"original_module": frozen, "modules_to_save": nn.ModuleDict({"default": active})}
    )

    cb = GDN2MetricsCallback(log_every_n_steps=1, max_sampled_layers=4)
    cb._discover_mixers(wrapper)
    assert cb._mixers == [active]


def test_qwen3_5_composite_config_supports_text_only_auto_model_class():
    composite = Qwen3_5Config(text_config=TINY_QWEN35_CONFIG)
    assert resolve_auto_model_class(composite, text_only=True) is not None


def test_auto_load_model_applies_gdn2_patch_without_manual_setup(tmp_path, monkeypatch):
    apply_qwen3_5_gdn2_patches()
    cfg = _gdn2_tiny_config()
    ckpt_dir = tmp_path / "gdn2-ckpt"
    Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(ckpt_dir)

    orig_init = getattr(
        qwen3_5_modeling.Qwen3_5DecoderLayer.__init__,
        "__wrapped__",
        qwen3_5_modeling.Qwen3_5DecoderLayer.__init__,
    )
    monkeypatch.setattr(qwen3_5_modeling.Qwen3_5DecoderLayer, "__init__", orig_init)

    reloaded = auto_load_model(str(ckpt_dir), dtype=torch.bfloat16)
    assert getattr(reloaded.config, LINEAR_ATTN_TYPE_FIELD, None) == GDN2_LINEAR_ATTN_TYPE
    assert isinstance(reloaded.model.layers[0].linear_attn, Qwen3_5GDN2Mixer)


def test_merge_peft_adapter_preserves_gdn2_for_text_only_adapter(tmp_path, monkeypatch):
    PartialState()
    apply_qwen3_5_gdn2_patches()
    torch.manual_seed(0)
    text_cfg = {**TINY_QWEN35_CONFIG, LINEAR_ATTN_TYPE_FIELD: GDN2_LINEAR_ATTN_TYPE, "tie_word_embeddings": False}
    vision_cfg = {"depth": 1, "hidden_size": 16, "intermediate_size": 16, "num_heads": 2, "out_hidden_size": 16}
    composite_cfg = Qwen3_5Config(text_config=text_cfg, vision_config=vision_cfg)
    setattr(composite_cfg, LINEAR_ATTN_TYPE_FIELD, GDN2_LINEAR_ATTN_TYPE)

    base_dir, adapter_dir, merged_dir = tmp_path / "base", tmp_path / "adapter", tmp_path / "merged"
    Qwen3_5ForConditionalGeneration(composite_cfg).to(torch.bfloat16).save_pretrained(base_dir)
    word_level_tokenizer(("hello", "world")).save_pretrained(base_dir)

    text_model = auto_load_model(str(base_dir), text_only=True, dtype=torch.bfloat16)
    peft_model = get_peft_model(
        text_model,
        LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["q_proj"],
            modules_to_save=["linear_attn"],
            task_type="CAUSAL_LM",
        ),
    )
    with torch.no_grad():
        for name, module in peft_model.named_modules():
            if name.endswith("q_proj") and hasattr(module, "lora_B"):
                module.lora_B["default"].weight.normal_(std=0.02)
    peft_model.save_pretrained(adapter_dir)
    word_level_tokenizer(("hello", "world")).save_pretrained(adapter_dir)

    orig_init = getattr(
        qwen3_5_modeling.Qwen3_5DecoderLayer.__init__,
        "__wrapped__",
        qwen3_5_modeling.Qwen3_5DecoderLayer.__init__,
    )
    monkeypatch.setattr(qwen3_5_modeling.Qwen3_5DecoderLayer, "__init__", orig_init)

    merge_peft_adapter(
        adapter_dir=str(adapter_dir),
        output_dir=str(merged_dir),
        dtype=torch.bfloat16,
        verbose=False,
    )

    saved_cfg = json.loads((merged_dir / "config.json").read_text())
    assert saved_cfg.get(LINEAR_ATTN_TYPE_FIELD) == GDN2_LINEAR_ATTN_TYPE
    reloaded = auto_load_model(str(merged_dir), dtype=torch.bfloat16).eval()
    assert type(reloaded) is Qwen3_5ForCausalLM
    assert isinstance(reloaded.model.layers[0].linear_attn, Qwen3_5GDN2Mixer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
