"""Optional accelerator for the independent model. The default stays eager."""
import os

import torch

from asteria_flux.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5GatedDeltaNet


def deterministic_training():
    """Select deterministic PyTorch kernels before CUDA initialization, including SDPA backward."""
    workspace = ":4096:8"
    if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != workspace:
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    torch.use_deterministic_algorithms(True)
    return dict(deterministic=True, cublas_workspace_config=workspace)


def enable_fast_prefill(model):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    def chunked(q, k, v, decay, beta):
        return chunk_gated_delta_rule(q, k, v, decay, beta,
                                      use_qk_l2norm_in_kernel=True)[0]

    for module in model.modules():
        if isinstance(module, Qwen3_5GatedDeltaNet):
            module.delta_rule = chunked
        elif isinstance(module, Qwen3_5Attention):
            module.use_sdpa = True
