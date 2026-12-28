"""Load local, unquantized Transformers checkpoints into the independent model."""
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .configuration_qwen3_5 import Qwen3_5TextConfig
from .modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextRotaryEmbedding


def load_hf_model(path, config_path=None, *, device="cpu", dtype=torch.float32, progress=None):
    """Load a local save_pretrained directory (safetensors or weights-only .bin).

    Supports single files and indexed shards; extracts the text backbone from
    full Qwen3.5 checkpoints. Vision and declared MTP heads are audited separately.
    Returns (standalone_model, audit). No Transformers model is instantiated.
    """
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError("HF checkpoint must be a local directory")
    if dtype not in {torch.float32, torch.bfloat16, torch.float16} or torch.device(device).type == "meta":
        raise ValueError("Expected a real device and floating-point dtype")
    config_file = Path(config_path or root)
    raw = json.loads((config_file / "config.json" if config_file.is_dir() else config_file).read_text())
    if raw.get("quantization_config") or raw.get("text_config", {}).get("quantization_config"):
        raise ValueError("Quantized HF checkpoints are not supported; use floating-point weights or GGUF")
    config = Qwen3_5TextConfig.from_pretrained(config_file)
    model = Qwen3_5ForCausalLM(config, device="meta", dtype=dtype)
    expected = model.state_dict()
    weight_map = None
    for filename in ("model.safetensors.index.json", "model.safetensors", "pytorch_model.bin.index.json", "pytorch_model.bin"):
        candidate = root / filename
        if candidate.exists():
            if filename.endswith("index.json"):
                weight_map = json.loads(candidate.read_text())["weight_map"]
                files = sorted(set(weight_map.values()))
            else:
                files = [filename]
            break
    else:
        raise FileNotFoundError("No model.safetensors or pytorch_model.bin checkpoint/index found")
    seen, loaded, skipped, skipped_mtp = set(), set(), [], []
    total_bytes = 0
    for filename in files:
        shard = (root / filename).resolve()
        if not shard.is_relative_to(root) or not shard.is_file():
            raise ValueError(f"Invalid or missing checkpoint shard: {filename}")
        total_bytes += shard.stat().st_size
        if shard.suffix == ".safetensors":
            handle = safe_open(str(shard), framework="pt", device="cpu")
            keys = list(handle.keys())
            get_tensor = handle.get_tensor
        else:
            handle = torch.load(shard, map_location="cpu", weights_only=True)
            keys = list(handle)
            get_tensor = handle.__getitem__
        for source in keys:
            if source in seen or (weight_map is not None and weight_map.get(source) != filename):
                raise ValueError(f"Duplicate or incorrectly indexed tensor: {source}")
            seen.add(source)
            if source.startswith("model.visual."):
                skipped.append(source)
                continue
            if source.startswith("mtp.") and getattr(config, "mtp_num_hidden_layers", 0) > 0:
                skipped_mtp.append(source)
                continue
            target = source
            if source.startswith("model.language_model."):
                target = "model." + source.removeprefix("model.language_model.")
            if target not in expected or target in loaded:
                raise ValueError(f"Unexpected or duplicate model parameter: {source}")
            tensor = get_tensor(source)
            if tensor.shape != expected[target].shape or not tensor.is_floating_point():
                raise ValueError(f"Invalid shape or dtype for {source}: {tensor.shape}, {tensor.dtype}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Nonfinite checkpoint tensor: {source}")
            # Preserve sensitive FP32 vectors, as in the GGUF loader.
            target_dtype = torch.float32 if tensor.dtype == torch.float32 and tensor.ndim == 1 else dtype
            module, name = target.rsplit(".", 1)
            setattr(model.get_submodule(module), name, nn.Parameter(tensor.to(device=device, dtype=target_dtype)))
            loaded.add(target)
            if progress:
                progress(len(loaded), len(expected), source)
        del get_tensor, handle
    if weight_map is not None and seen != set(weight_map):
        raise ValueError(f"Index entries missing from shards: {sorted(set(weight_map) - seen)}")
    if config.tie_word_embeddings:
        embed, head = "model.embed_tokens.weight", "lm_head.weight"
        if embed in loaded and head in loaded and not torch.equal(model.model.embed_tokens.weight, model.lm_head.weight):
            raise ValueError("Tied embedding and output weights disagree")
        if embed not in loaded and head in loaded:
            model.model.embed_tokens.weight = model.lm_head.weight
            loaded.add(embed)
        if embed in loaded:
            model.lm_head.weight = model.model.embed_tokens.weight
            loaded.add(head)
    missing = set(expected) - loaded
    if missing:
        raise ValueError(f"Missing model parameters: {sorted(missing)}")
    model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(config, device=device)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Unresolved meta tensors after checkpoint loading")
    model.eval()
    return model, {"format": "hf", "checkpoint_path": str(root), "file_bytes": total_bytes,
                   "tensor_count": len(loaded), "skipped_vision_tensors": skipped,
                   "skipped_mtp_tensors": skipped_mtp,
                   "dtype": str(dtype), "device": str(device), "config": config.to_dict()}
