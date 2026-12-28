"""Weight-format dispatch for the Qwen3.5 text architecture."""
import torch


def load_model(path, config_path=None, *, format="auto", device="cpu", dtype=torch.float32,
               progress=None, dequant_library=None, trainable_scales=False):
    if format == "auto":
        format = "gguf" if str(path).lower().endswith(".gguf") else "hf"
    if format == "gguf":
        from .gguf_loading import load_gguf_model
        model, audit = load_gguf_model(path, config_path, device=device, dtype=dtype,
                                       progress=progress, dequant_library=dequant_library,
                                       trainable_scales=trainable_scales)
        return model, audit | {"format": "gguf", "checkpoint_path": audit["gguf_path"]}
    if format == "hf":
        if trainable_scales:
            raise ValueError("Trainable TQ1_0 scales require a rotated GGUF")
        if dequant_library is not None:
            raise ValueError("dequant_library applies only to GGUF")
        from .hf_loading import load_hf_model
        return load_hf_model(path, config_path, device=device, dtype=dtype, progress=progress)
    raise ValueError(f"Unsupported weight format: {format}")
