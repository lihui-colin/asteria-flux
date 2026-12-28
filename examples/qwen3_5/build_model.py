"""Construct a Qwen3.5/Qwen3.8 text model on meta and export its architecture."""
import argparse
import json
from pathlib import Path

import torch

from asteria_flux.models.qwen3_5 import build_model


def architecture_manifest(model):
    return {
        "implementation": "asteria_flux (standalone PyTorch)",
        "torch_version": torch.__version__,
        "model_class": type(model).__name__,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "config": model.config.to_dict(),
        "modules": {name: type(module).__name__ for name, module in model.named_modules()},
        "tensors": {
            name: {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            for name, tensor in model.state_dict().items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3.8-27b"))
    parser.add_argument("--output", type=Path, default=Path("output/architecture.json"))
    args = parser.parse_args()
    model = build_model(args.config)
    manifest = architecture_manifest(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{manifest['model_class']}: {manifest['parameter_count']:,} parameters (meta)")
    print(f"Architecture manifest: {args.output}")


if __name__ == "__main__":
    main()
