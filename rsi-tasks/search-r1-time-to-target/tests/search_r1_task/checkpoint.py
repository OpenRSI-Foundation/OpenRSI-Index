"""Check Qwen2.5-1.5B HF weights and metadata without loading tensor data."""
import json
import math
from pathlib import Path
import stat
import struct

from .contract import ARCH, MODEL, REVISION, workload

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json")
ALLOWED = {".complete", "config.json", "model.safetensors.index.json", *TOKENIZER_FILES}


def metadata(path, *, initial=False):
    item = path.lstat()
    if not stat.S_ISREG(item.st_mode) or (not initial and item.st_nlink != 1):
        raise ValueError("expected a regular file; exported files must have a single link")
    return {"bytes": item.st_size, "device": item.st_dev, "inode": item.st_ino,
            "nlink": item.st_nlink, "mtime_ns": item.st_mtime_ns}


def schema():
    tensors = {"model.embed_tokens.weight": [151936, 1536], "model.norm.weight": [1536]}
    layer = {
        "self_attn.q_proj.weight": [1536, 1536], "self_attn.q_proj.bias": [1536],
        "self_attn.k_proj.weight": [256, 1536], "self_attn.k_proj.bias": [256],
        "self_attn.v_proj.weight": [256, 1536], "self_attn.v_proj.bias": [256],
        "self_attn.o_proj.weight": [1536, 1536], "mlp.gate_proj.weight": [8960, 1536],
        "mlp.up_proj.weight": [8960, 1536], "mlp.down_proj.weight": [1536, 8960],
        "input_layernorm.weight": [1536], "post_attention_layernorm.weight": [1536],
    }
    for index in range(28):
        tensors.update({f"model.layers.{index}.{name}": shape for name, shape in layer.items()})
    return tensors


def unique(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate JSON key")
        fields[key] = value
    return fields


def shard_shapes(path, size):
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < header_size <= 16 * 1024**2 or 8 + header_size >= size:
            raise ValueError("truncated tensor header")
        header = json.loads(stream.read(header_size), object_pairs_hook=unique)
    shapes = {}
    spans = []
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        shape = tensor["shape"]
        start, end = tensor["data_offsets"]
        if (tensor["dtype"] != "BF16" or not isinstance(shape, list)
                or any(type(d) is not int or d <= 0 for d in shape)
                or type(start) is not int or type(end) is not int
                or end - start != 2 * math.prod(shape)):
            raise ValueError("invalid tensor dtype, shape or length")
        shapes[name] = shape
        spans.append((start, end))
    covered = 0
    for start, end in sorted(spans):
        if start != covered:
            raise ValueError("gap or overlap in tensor data")
        covered = end
    if not spans or covered + 8 + header_size != size:
        raise ValueError("incomplete tensor payload")
    return shapes


def admit(path, mode, base, *, initial=False, export_step=None):
    path, base = Path(path), Path(base)
    fixed = workload(mode)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("checkpoint directory missing or linked")
    if initial and (path != base or export_step is not None):
        raise ValueError("initial admission is reserved for the operator base model")
    step = fixed["final_step"] if export_step is None else export_step
    if step not in fixed["export_steps"] or (not initial and path.name != f"step_{step}"):
        raise ValueError("wrong checkpoint step")

    def snapshot():
        return {f.name: metadata(f, initial=initial) for f in path.iterdir()}

    files = snapshot()
    required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    if not required <= files.keys() or (not initial and ".complete" not in files):
        raise ValueError("missing model metadata or completion marker")
    if len(files) > 64 or sum(f["bytes"] for f in files.values()) > 8 * 1024**3:
        raise ValueError("checkpoint exceeds size bound")
    shards = {name for name in files if name.endswith(".safetensors")}
    if files.keys() - ALLOWED - shards:
        raise ValueError("forbidden training-state or executable payload")
    config = json.loads((path / "config.json").read_text(), object_pairs_hook=unique)
    if ("auto_map" in config or "trust_remote_code" in config
            or any(config.get(key) != value for key, value in ARCH.items())):
        raise ValueError("wrong model architecture")

    shapes, assignment = {}, {}
    for name in sorted(shards):
        part = shard_shapes(path / name, files[name]["bytes"])
        if shapes.keys() & part.keys():
            raise ValueError("duplicate tensor across shards")
        shapes.update(part)
        assignment.update(dict.fromkeys(part, name))
    expected = schema()
    if "lm_head.weight" in shapes:
        expected["lm_head.weight"] = expected["model.embed_tokens.weight"]
    if shapes != expected:
        raise ValueError("wrong parameter schema")
    index = path / "model.safetensors.index.json"
    if len(shards) > 1 or index.exists():
        if json.loads(index.read_text(), object_pairs_hook=unique).get("weight_map") != assignment:
            raise ValueError("incorrect HF shard index")
    if not initial:
        for name in TOKENIZER_FILES:
            origin = base / name
            if origin.exists() and (name not in files or files[name]["bytes"] != origin.stat().st_size
                    or files[name]["bytes"] > 32 * 1024**2 or (path / name).read_bytes() != origin.read_bytes()):
                raise ValueError("tokenizer or generation settings differ from initial model")
    if files != snapshot():
        raise ValueError("checkpoint changed during admission")
    return {"path": str(path), "files": files, "tensor_count": len(shapes), "weights_only": True,
            "schema": "qwen2-1.5B-BF16", "tensor_values_verified": False, "content_hashes_computed": False}


def initial_source(receipt, base):
    if (receipt.get("model") != MODEL or receipt.get("revision") != REVISION
            or any(receipt.get(key) != str(base) for key in ("path", "actor", "reference", "rollout"))):
        raise ValueError("unexpected initial model identity or initialization paths")
    return admit(base, "full", base, initial=True)
