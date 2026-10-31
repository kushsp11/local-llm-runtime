from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
from typing import Any

from llmrt.models.manifest import ModelConfig, ModelManifest, TensorLocation, TensorMetadata

logger = logging.getLogger(__name__)

# Byte sizes for standard safetensors data types
DTYPE_ITEMSIZE: dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "U16": 2,
    "U32": 4,
    "U64": 8,
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
}


class SafetensorsParseError(ValueError):
    """Raised when parsing safetensors metadata fails."""
    pass


class SafetensorsParser:
    """Header-only parser for the Hugging Face Safetensors format.

    Reads exclusively the JSON metadata header (first 8 bytes for header length,
    followed by header JSON string), without reading tensor payload data into RAM.
    """

    @classmethod
    def parse_header(cls, file_path: Path | str) -> tuple[dict[str, Any], int]:
        """Read only the safetensors header from file.

        Returns (header_dict, header_bytes_length).
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        file_size = path.stat().st_size
        if file_size < 8:
            raise SafetensorsParseError(f"File too small ({file_size} bytes) to be valid safetensors: {path}")

        with open(path, "rb") as f:
            header_len_bytes = f.read(8)
            header_len = int.from_bytes(header_len_bytes, byteorder="little", signed=False)

            if header_len <= 0:
                raise SafetensorsParseError(f"Invalid header length {header_len} in {path}")
            if 8 + header_len > file_size:
                raise SafetensorsParseError(
                    f"Header length ({header_len}) extends beyond file size ({file_size}) in {path}"
                )

            header_json_bytes = f.read(header_len)

        try:
            header = json.loads(header_json_bytes.decode("utf-8"))
        except Exception as e:
            raise SafetensorsParseError(f"Failed to decode safetensors JSON header: {e}") from e

        if not isinstance(header, dict):
            raise SafetensorsParseError(f"Safetensors header root must be a dict, got {type(header).__name__}")

        return header, 8 + header_len

    @classmethod
    def parse_file(cls, file_path: Path | str, model_name: str | None = None) -> ModelManifest:
        """Parse a single safetensors file into a ModelManifest without reading tensor payloads."""
        path = Path(file_path)
        header, data_offset = cls.parse_header(path)

        metadata_meta = header.get("__metadata__", {})
        tensors: list[TensorMetadata] = []
        seen_names: set[str] = set()

        file_size = path.stat().st_size

        for key, info in header.items():
            if key == "__metadata__":
                continue

            if not isinstance(info, dict):
                raise SafetensorsParseError(f"Tensor entry '{key}' must be a dictionary")

            if key in seen_names:
                raise SafetensorsParseError(f"Duplicate tensor name '{key}' in safetensors file")
            seen_names.add(key)

            for req in ("dtype", "shape", "data_offsets"):
                if req not in info:
                    raise SafetensorsParseError(f"Missing required key '{req}' for tensor '{key}'")

            dtype = str(info["dtype"])
            shape = tuple(int(x) for x in info["shape"])
            data_offsets = info["data_offsets"]

            if not (isinstance(data_offsets, list) and len(data_offsets) == 2):
                raise SafetensorsParseError(f"Invalid data_offsets for tensor '{key}': {data_offsets}")

            start_offset, end_offset = int(data_offsets[0]), int(data_offsets[1])
            if start_offset < 0 or end_offset < start_offset:
                raise SafetensorsParseError(
                    f"Invalid offset range [{start_offset}, {end_offset}] for tensor '{key}'"
                )

            tensor_len = end_offset - start_offset
            physical_offset = data_offset + start_offset

            if physical_offset + tensor_len > file_size:
                raise SafetensorsParseError(
                    f"Tensor '{key}' offset [{physical_offset}, {physical_offset + tensor_len}] "
                    f"extends beyond file size ({file_size})"
                )

            # Check shape element product vs expected bytes if supported dtype
            itemsize = DTYPE_ITEMSIZE.get(dtype)
            if itemsize is not None:
                num_elements = 1
                for s in shape:
                    num_elements *= s
                expected_bytes = num_elements * itemsize
                if expected_bytes != tensor_len:
                    raise SafetensorsParseError(
                        f"Tensor '{key}' byte size mismatch: shape {shape} with dtype {dtype} "
                        f"expects {expected_bytes} bytes, got {tensor_len}"
                    )

            loc = TensorLocation(file_path=path, offset=physical_offset, length=tensor_len)

            # Extract layer index and component if present
            layer_idx: int | None = None
            component: str | None = None
            role: str | None = None

            layer_match = re.search(r"layers?\.(\d+)\.(.+)", key)
            if layer_match:
                layer_idx = int(layer_match.group(1))
                component = layer_match.group(2)
                if "q_proj" in component:
                    role = "q_projection"
                elif "k_proj" in component:
                    role = "k_projection"
                elif "v_proj" in component:
                    role = "v_projection"
                elif "o_proj" in component:
                    role = "attention_output"
                elif "block_sparse_moe.gate" in component or ("mlp.gate" in component and "expert" not in component):
                    role = "moe_gate"
                elif "experts" in component:
                    if "w1" in component or "gate_proj" in component:
                        role = "expert_gate"
                    elif "w3" in component or "up_proj" in component:
                        role = "expert_up"
                    elif "w2" in component or "down_proj" in component:
                        role = "expert_down"
                    else:
                        role = "expert_slice"
                elif "shared_expert" in component:
                    role = "shared_expert"
                elif "gate_proj" in component:
                    role = "mlp_gate"
                elif "up_proj" in component:
                    role = "mlp_up"
                elif "down_proj" in component:
                    role = "mlp_down"
                elif "layernorm" in component:
                    role = "layer_norm"
            elif "embed" in key:
                component = "embed_tokens"
                role = "embedding"
            elif "norm" in key:
                component = "norm"
                role = "layer_norm"
            elif "lm_head" in key:
                component = "lm_head"
                role = "lm_head"

            tensor_meta = TensorMetadata(
                name=key,
                shape=shape,
                dtype=dtype,
                nbytes=tensor_len,
                location=loc,
                layer=layer_idx,
                component=component,
                role=role,
            )
            tensors.append(tensor_meta)

        # Check for sibling config.json to load ModelConfig
        config = None
        config_path = path.parent / "config.json"
        arch = metadata_meta.get("format", "transformer")
        if config_path.exists():
            try:
                cfg_data = json.loads(config_path.read_text())
                config = ModelConfig.from_dict(cfg_data)
                arch = config.architecture
            except Exception as e:
                logger.warning("Failed to parse sibling config.json at %s: %s", config_path, e)

        m_name = model_name or path.stem
        return ModelManifest(
            model_name=m_name,
            architecture=arch,
            tensors=tensors,
            config=config,
            source_files=[path],
            metadata=metadata_meta,
        )

    @classmethod
    def parse_directory(cls, dir_path: Path | str, model_name: str | None = None) -> ModelManifest:
        """Parse a directory containing sharded safetensors files or index.json.

        Supports:
        - `model.safetensors.index.json` weight map index if present
        - all `*.safetensors` files in the directory
        """
        directory = Path(dir_path)
        if not directory.is_dir():
            raise NotADirectoryError(f"Directory not found: {directory}")

        index_path = directory / "model.safetensors.index.json"
        shard_files: list[Path] = []
        weight_map: dict[str, str] = {}

        if index_path.exists():
            try:
                index_data = json.loads(index_path.read_text())
                weight_map = index_data.get("weight_map", {})
                shard_names = sorted(set(weight_map.values()))
                missing_shards = [name for name in shard_names if not (directory / name).exists()]
                if missing_shards:
                    raise FileNotFoundError(
                        f"Incomplete sharded model in {directory}: missing indexed shard(s) {missing_shards}"
                    )
                shard_files = [directory / name for name in shard_names]
            except FileNotFoundError:
                raise
            except Exception as e:
                logger.warning("Failed to parse index at %s: %s", index_path, e)

        if not shard_files:
            shard_files = sorted(directory.glob("*.safetensors"))

        if not shard_files:
            raise FileNotFoundError(f"No safetensors files found in {directory}")

        all_tensors: list[TensorMetadata] = []
        combined_meta: dict[str, Any] = {}
        seen_names: set[str] = set()

        config = None
        arch = "transformer"
        config_path = directory / "config.json"
        if config_path.exists():
            try:
                cfg_data = json.loads(config_path.read_text())
                config = ModelConfig.from_dict(cfg_data)
                arch = config.architecture
            except Exception as e:
                logger.warning("Failed to parse config.json at %s: %s", config_path, e)

        for shard in shard_files:
            shard_manifest = cls.parse_file(shard)
            combined_meta.update(shard_manifest.metadata)
            if config is None and shard_manifest.config is not None:
                config = shard_manifest.config
                arch = shard_manifest.architecture

            for t in shard_manifest.tensors:
                if t.name in seen_names:
                    raise SafetensorsParseError(f"Duplicate tensor name '{t.name}' across shards in {directory}")
                seen_names.add(t.name)
                all_tensors.append(t)

        if weight_map:
            missing_tensors = set(weight_map.keys()) - seen_names
            if missing_tensors:
                sample = sorted(list(missing_tensors))[:5]
                raise SafetensorsParseError(
                    f"Model manifest incomplete in {directory}: {len(missing_tensors)} tensor(s) "
                    f"from index weight_map missing in parsed shards (e.g. {sample})"
                )

        m_name = model_name or directory.name
        return ModelManifest(
            model_name=m_name,
            architecture=arch,
            tensors=all_tensors,
            config=config,
            source_files=shard_files,
            metadata=combined_meta,
        )

    @classmethod
    def parse_pretrained(cls, path: Path | str, model_name: str | None = None) -> ModelManifest:
        """Parse either a single safetensors file or a directory containing safetensors shards."""
        p = Path(path)
        if p.is_dir():
            return cls.parse_directory(p, model_name=model_name)
        return cls.parse_file(p, model_name=model_name)

