#!/usr/bin/env python
"""Export a Qwen3.5/3.8 HF BF16 snapshot (converted GDN-2 pass-through or tiled GDN-1) to GGUF."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from gguf import GGMLQuantizationType, GGUFWriter
except ImportError:
    GGMLQuantizationType = None  # type: ignore[assignment]
    GGUFWriter = None  # type: ignore[assignment,misc]

ARCHITECTURE = "qwen3_5_gdn2"
_NUMPY_DTYPES = {
    "BF16": np.dtype("<u2"),
    "F32": np.dtype("<f4"),
}
_GDN2_PROJECTIONS = ("in_proj_decay.weight", "in_proj_erase.weight", "in_proj_write.weight")
_GDN1_PROJECTIONS = ("in_proj_a.weight", "in_proj_b.weight")


@dataclass(frozen=True)
class SourceTensor:
    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str = "BF16"


@dataclass(frozen=True)
class ExportTensor:
    name: str
    source: SourceTensor
    repeats: int = 1

    @property
    def shape(self) -> tuple[int, ...]:
        if self.repeats == 1:
            return self.source.shape
        rows, cols = self.source.shape
        return rows * self.repeats, cols


def _read_shard(path: Path) -> dict[str, SourceTensor]:
    file_size = path.stat().st_size
    with path.open("rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        if not 0 < header_size <= min(file_size - 8, 100_000_000):
            raise ValueError(f"{path}: invalid safetensors header size")
        header = json.loads(f.read(header_size))
    data_start = 8 + header_size
    tensors: dict[str, SourceTensor] = {}
    cursor = 0
    items = ((name, spec) for name, spec in header.items() if name != "__metadata__")
    for name, spec in sorted(items, key=lambda item: item[1]["data_offsets"][0]):
        dtype = spec["dtype"]
        np_dtype = _NUMPY_DTYPES.get(dtype)
        if np_dtype is None:
            raise ValueError(f"{name}: expected BF16 or F32, got {dtype}")
        shape = tuple(spec["shape"])
        first, end = spec["data_offsets"]
        if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError(f"{name}: expected a nonempty tensor shape, got {shape}")
        if first != cursor or end - first != math.prod(shape) * np_dtype.itemsize:
            raise ValueError(f"{name}: invalid {dtype} data offsets")
        tensors[name] = SourceTensor(path, data_start + first, shape, dtype=dtype)
        cursor = end
    if data_start + cursor != file_size:
        raise ValueError(f"{path}: safetensors header does not match file size")
    return tensors


def _snapshot_tensors(snapshot: Path) -> dict[str, SourceTensor]:
    index = snapshot / "model.safetensors.index.json"
    if not index.is_file():
        return _read_shard(snapshot / "model.safetensors")

    shards: dict[str, set[str]] = defaultdict(set)
    for name, shard in json.loads(index.read_text())["weight_map"].items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"{index}: expected a local shard basename, got {shard!r}")
        shards[shard].add(name)

    tensors: dict[str, SourceTensor] = {}
    for shard, names in sorted(shards.items()):
        contents = _read_shard(snapshot / shard)
        if contents.keys() != names:
            raise ValueError(f"{shard}: tensor names do not match the snapshot index")
        tensors.update(contents)
    return tensors


def make_export_plan(snapshot: Path) -> list[ExportTensor]:
    """Build pass-through GDN-2 or tiled GDN-1 GGUF export plan from local HF snapshot."""
    config = json.loads((snapshot / "config.json").read_text())
    config = config.get("text_config", config)
    key_dim = config["linear_key_head_dim"]
    value_dim = config["linear_value_head_dim"]
    num_v_heads = config["linear_num_value_heads"]
    hidden_size = config["hidden_size"]
    if any(type(dim) is not int or dim <= 0 for dim in (key_dim, value_dim, num_v_heads, hidden_size)):
        raise ValueError("Expected positive hidden_size, linear_num_value_heads, key and value head dimensions.")
    tensors = _snapshot_tensors(snapshot)
    expected_gdn2_shapes = {
        "in_proj_decay.weight": (num_v_heads * key_dim, hidden_size),
        "in_proj_erase.weight": (num_v_heads * key_dim, hidden_size),
        "in_proj_write.weight": (num_v_heads * value_dim, hidden_size),
    }

    has_gdn2 = any(name.endswith(_GDN2_PROJECTIONS) for name in tensors)
    has_gdn1 = any(name.endswith(_GDN1_PROJECTIONS) for name in tensors)
    if has_gdn2 and has_gdn1:
        raise ValueError(f"{snapshot}: mixed GDN-1 (in_proj_a/b) and GDN-2 gate weights present.")
    if not has_gdn2 and not has_gdn1:
        raise ValueError(f"{snapshot}: no linear-attention gate weights found.")

    if has_gdn2:
        prefixes = {name.rpartition(".linear_attn.")[0] for name in tensors if name.endswith(_GDN2_PROJECTIONS)}
        for prefix in sorted(prefixes):
            gate_prefix = f"{prefix}.linear_attn."
            for proj, expected_shape in expected_gdn2_shapes.items():
                tensor = tensors.get(gate_prefix + proj)
                if tensor is None or tensor.shape != expected_shape:
                    raise ValueError(f"{gate_prefix + proj}: expected shape {expected_shape}, got {tensor}")
        return [ExportTensor(name, tensor, repeats=1) for name, tensor in tensors.items()]

    projections = {
        "in_proj_a.weight": (("in_proj_decay.weight", key_dim),),
        "in_proj_b.weight": (("in_proj_erase.weight", key_dim), ("in_proj_write.weight", value_dim)),
    }
    plan: list[ExportTensor] = []
    for name, tensor in tensors.items():
        prefix, _, projection = name.rpartition(".linear_attn.")
        if prefix and projection in projections:
            gate_prefix = f"{prefix}.linear_attn."
            a = tensors.get(f"{gate_prefix}in_proj_a.weight")
            b = tensors.get(f"{gate_prefix}in_proj_b.weight")
            if a is None or b is None or len(a.shape) != 2 or a.shape != b.shape:
                raise ValueError(f"{gate_prefix}: expected a matched pair of GDN-1 gate weights.")
            for converted, repeats in projections[projection]:
                plan.append(ExportTensor(gate_prefix + converted, tensor, repeats))
        else:
            plan.append(ExportTensor(name, tensor))
    return plan


def _write_tensor(writer: GGUFWriter, tensor: ExportTensor) -> None:
    source = tensor.source
    np_dtype = _NUMPY_DTYPES[source.dtype]
    data = np.memmap(source.path, mode="r", dtype=np_dtype, offset=source.offset, shape=source.shape)
    writer.write_tensor_data(data if tensor.repeats == 1 else data.repeat(tensor.repeats, axis=0))


def export_bf16_gguf(snapshot: str | Path, output: str | Path) -> int:
    """Write a little-endian BF16 GGUF file on CPU (preserving native F32 tensors) and return the tensor count."""
    if sys.byteorder != "little":
        raise ValueError("This exporter requires a little-endian host.")
    if GGUFWriter is None or GGMLQuantizationType is None:
        raise ImportError("gguf package is required to write GGUF files (run with `uv run --with gguf`).")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ggml_dtypes = {
        "BF16": GGMLQuantizationType.BF16,
        "F32": GGMLQuantizationType.F32,
    }
    plan = make_export_plan(Path(snapshot))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp_dir:
        temporary = Path(tmp_dir) / output.name
        writer = GGUFWriter(temporary, arch=ARCHITECTURE)
        for tensor in plan:
            dtype = tensor.source.dtype
            np_dtype = _NUMPY_DTYPES[dtype]
            writer.add_tensor_info(
                tensor.name,
                tensor.shape,
                np_dtype,
                math.prod(tensor.shape) * np_dtype.itemsize,
                raw_dtype=ggml_dtypes[dtype],
            )
        try:
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for tensor in plan:
                _write_tensor(writer, tensor)
        finally:
            writer.close()
        temporary.replace(output)
    return len(plan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a local Qwen3.5 GDN-2 BF16 snapshot to GGUF.")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = export_bf16_gguf(args.snapshot, args.output)
    print(f"Exported {count} BF16 tensors to {args.output}")


if __name__ == "__main__":
    main()
