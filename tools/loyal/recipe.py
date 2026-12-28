"""Rebuild a trained GGUF on CPU from BF16 weights and a compact, lossless sidecar."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import gguf
import numpy as np
from safetensors import safe_open
import torch

from asteria_flux.models.qwen3_5 import build_model
from asteria_flux.models.qwen3_5.gguf_loading import audit_gguf
from asteria_flux.models.qwen3_5.rotation import PostRotation, hadamard
from asteria_flux.quantization.ternary import ACTIVE, GROUP, pack_tq1, unpack_tq1
from .compare import digest
from .calibrate import permute_ffn
from .export import to_ggml
from .quantize import encode_endpoint


def _prediction(weight, block, signs):
    """Predict the rank and sign, without predicting which weights survived calibration."""
    if (weight.device.type != "cpu" or weight.ndim != 2 or weight.size(1) % GROUP
            or signs.shape != weight.shape[1:] or not 1 <= block <= 4096 or block & (block-1)):
        raise ValueError("Unsupported CPU matrix or rotation")
    # Integer inputs avoid BLAS-dependent rounding of ties. Even for 1024
    # terms the unnormalized sums fit into the 53 significant bits of FP64.
    grid = weight.to(torch.float64, copy=True).clamp_(-32., 32.).mul_(2**30).round_()
    if not torch.isfinite(grid).all():
        raise ValueError("Non-finite source weights")
    # An unnormalized sign matrix keeps every intermediate value integral.
    rotated = hadamard(grid, block, normalized=False)
    del grid
    negative = ((rotated < 0) ^ (signs < 0)).contiguous()
    order = rotated.abs_().reshape(-1, GROUP).argsort(dim=1, stable=True, descending=True)
    return order, negative


def encode_support(weight, block, signs, trits, *, active=ACTIVE):
    if (trits.shape != weight.shape or trits.dtype != torch.int8 or (trits.abs() > 1).any()
            or (trits.reshape(-1, GROUP).count_nonzero(1) != active).any()):
        raise ValueError(f"Expected exactly {active} nonzero trits per group")
    order, predicted = _prediction(weight, block, signs)
    support = trits != 0
    ranked = support.reshape(-1, GROUP).gather(1, order)
    bits = np.packbits(ranked.numpy().T, axis=1, bitorder="little").tobytes()
    flips = ((predicted != (trits < 0)) & support).flatten().nonzero().flatten()
    return bits, flips.numpy().astype("<u4").tobytes()


def decode_support(weight, block, signs, bits, flips, *, active=ACTIVE):
    order, negative = _prediction(weight, block, signs)
    groups = order.size(0)
    if len(bits) != GROUP*((groups+7)//8) or len(flips) % 4:
        raise ValueError("Invalid support or sign data")
    packed = np.frombuffer(bits, dtype=np.uint8).reshape(GROUP, -1)
    ranked = torch.from_numpy(np.unpackbits(packed, axis=1, count=groups, bitorder="little").T)
    if (ranked.sum(1) != active).any():
        raise ValueError(f"Each group must have {active} nonzero trits")
    codes = torch.empty_like(ranked, memory_format=torch.contiguous_format).scatter_(1, order, ranked)
    ix = torch.from_numpy(np.frombuffer(flips, dtype="<u4").astype(np.int64))
    if len(ix) and (ix[-1] >= weight.numel() or not (ix[1:] > ix[:-1]).all() or not codes.flatten()[ix].all()):
        raise ValueError("Unexpected sign corrections")
    negative.flatten()[ix] ^= True
    result = codes.view_as(weight).view(torch.int8)
    return torch.where(negative, -result, result)


def _read(archive, key, limit):
    if archive.getinfo(key).file_size > limit:
        raise ValueError(f"Oversized recipe entry {key}")
    return archive.read(key)


def _write(archive, key, data):
    # ZipInfo has a fixed epoch. Repacking an identical GGUF with the same
    # compressor therefore gives the same bytes regardless of wall time.
    archive.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED, compresslevel=4)


def _ternary(archive, tensor, weight, rotation, record, restore, active):
    name = tensor.name
    block, signs = rotation.block, rotation.signs[weight.size(1)]
    groups = weight.numel() // GROUP
    if not restore:
        q, scales = unpack_tq1(torch.from_numpy(tensor.data.copy()))
        mask, flips = encode_support(weight, block, signs, q, active=active)
        _write(archive, name + ".support", mask)
        _write(archive, name + ".flips", flips)
        _write(archive, name + ".scales", scales.numpy().astype("<f2").tobytes())
        record.update(groups=groups, sign_corrections=len(flips)//4,
                      support_bytes=archive.getinfo(name + ".support").compress_size,
                      scale_bytes=archive.getinfo(name + ".scales").compress_size)
        return None
    mask = _read(archive, name + ".support", GROUP*((groups+7)//8))
    flips = _read(archive, name + ".flips", weight.numel()*4)
    scale_data = _read(archive, name + ".scales", 2*groups)
    scales = torch.from_numpy(np.frombuffer(scale_data, dtype="<f2").copy()).view(weight.size(0), -1)
    if not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError(f"Invalid scales in {name}")
    q = decode_support(weight, block, signs, mask, flips, active=active)
    return pack_tq1(q, scales).numpy()


def _payload(archive, tensor, mapping, weight, config, rotation, record, library, workers, restore, active):
    name, kind = tensor.name, tensor.tensor_type
    if kind.name == "TQ1_0":
        return _ternary(archive, tensor, to_ggml(weight, mapping.transform, config), rotation, record, restore, active)
    if kind.name in ("Q2_K", "Q3_K"):
        if library is None:
            raise ValueError("The embedding and output matrices require --ggml-base")
        raw = np.empty(tensor.data.shape, dtype=np.uint8)
        for start in range(0, len(weight), 8192):
            raw[start:start+8192] = encode_endpoint(weight[start:start+8192], kind, library, workers)
        return raw
    if kind.name not in ("F16", "F32"):
        raise ValueError(f"Unsupported recipe tensor {name}")
    if mapping.transform == "a_log":
        # Preserve the few bytes where GPU exp and host libm can round differently.
        if not restore:
            _write(archive, name + ".exp", tensor.data.tobytes())
            record["exp_bytes"] = int(tensor.n_bytes)
            return None
        return np.frombuffer(_read(archive, name + ".exp", tensor.n_bytes), np.uint8)
    value = to_ggml(weight.float(), mapping.transform, config)
    return (value.half() if kind.name == "F16" else value).contiguous().numpy()


def _permutations(archive, meta, config, orders, restore):
    if meta["version"] == 1:
        return None
    shape = (config.num_hidden_layers, config.intermediate_size)
    key = "ffn-order.u32"
    if restore:
        data = _read(archive, key, 4 * shape[0] * shape[1])
        if hashlib.sha256(data).hexdigest() != meta["order_sha256"]:
            raise ValueError("Wrong FFN permutation hash")
        orders = np.frombuffer(data, dtype="<u4").reshape(shape)
    if (orders.shape != shape or orders.dtype.kind not in "iu"
            or not (np.sort(orders, axis=1) == np.arange(shape[1])).all()):
        raise ValueError("Expected one FFN permutation per layer")
    if not restore:
        data = orders.astype("<u4").tobytes()
        _write(archive, key, data)
        meta["order_sha256"] = hashlib.sha256(data).hexdigest()
    return torch.from_numpy(orders.astype(np.int64))


@torch.no_grad()
def _process(hf, file, archive, meta, library, workers, *, restore, orders=None):
    start = time.monotonic()
    active = meta.get("active", ACTIVE)
    if type(active) is not int or not 1 <= active <= GROUP:
        raise ValueError("Invalid recipe support size")
    schema = build_model(hf)
    reader = gguf.GGUFReader(file)
    index = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    rotation = PostRotation.from_reader(reader)
    mappings, tensors = audit_gguf(reader, schema)
    if rotation is None or rotation.names != {t.name for t in reader.tensors if t.tensor_type.name == "TQ1_0"}:
        raise ValueError("Expected an explicit-post ternary layout")
    permutations = _permutations(archive, meta, schema.config, orders, restore)
    with file.open("r+b" if restore else "rb") as out:
        if not restore:
            _write(archive, "header.bin", out.read(reader.data_offset))
        for i, mapping in enumerate(mappings, 1):
            name = mapping.source
            t = tensors[name]
            key = mapping.target
            if key.startswith("model."):
                key = "model.language_model." + key.removeprefix("model.")
            record = meta["tensors"].setdefault(name, {})
            with safe_open(hf / index[key], framework="pt") as source:
                weight = source.get_tensor(key)
                if weight.dtype != torch.bfloat16:
                    raise ValueError(f"Expected BF16 source tensor {key}")
                source_id = hashlib.sha256(weight.view(torch.uint8).numpy()).hexdigest()
                if restore and source_id != record["source_sha256"]:
                    raise ValueError(f"Incorrect BF16 source tensor {key}")
                if permutations is not None and ".mlp." in mapping.target:
                    layer = int(name.split(".")[1])
                    suffix = mapping.target.split(".", 3)[-1].removesuffix(".weight")
                    weight = permute_ffn(weight, suffix, permutations[layer])
                raw = _payload(archive, t, mapping, weight, schema.config, rotation, record,
                               library, workers, restore, active)
                del weight
            if restore:
                if raw.nbytes != t.n_bytes or hashlib.sha256(raw).hexdigest() != record["payload_sha256"]:
                    raise ValueError(f"Wrong rebuilt GGUF tensor {name}")
                out.seek(t.data_offset)
                out.write(raw)
            else:
                record.update(source_sha256=source_id, payload_sha256=hashlib.sha256(t.data).hexdigest())
                if raw is not None and hashlib.sha256(raw).hexdigest() != record["payload_sha256"]:
                    raise ValueError(f"Unexpected change outside trained trits or scales in {name}")
            del raw
            if i <= 2 or i % 25 == 0 or i == len(mappings):
                print(f"{i}/{len(mappings)} {name} elapsed={time.monotonic()-start:.1f}s", flush=True)


def pack_recipe(hf, model, output, library=None, workers=8, *, orders=None, active=ACTIVE):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    info = dict(version=2 if orders is not None else 1, model_bytes=model.stat().st_size,
                model_sha256=digest(model), tensors={})
    if active != ACTIVE:
        info["active"] = active
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "recipe.zip"
        with ZipFile(temp, "w") as archive:
            _process(hf, model, archive, info, library, workers, restore=False, orders=orders)
            _write(archive, "metadata.json", json.dumps(info, sort_keys=True))
        os.link(temp, output)
    return _report(info, output)


def restore_recipe(hf, recipe, output, library=None, workers=8):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder, ZipFile(recipe) as archive:
        temp = Path(folder) / "rebuilt.gguf"
        info = json.loads(_read(archive, "metadata.json", 4 << 20))
        if info["version"] not in (1, 2) or not 0 < info["model_bytes"] <= 8 << 30:
            raise ValueError("Wrong version or size for a Loyal 6GB recipe")
        with temp.open("wb") as f:
            f.write(_read(archive, "header.bin", 64 << 20))
            f.truncate(info["model_bytes"])
        _process(hf, temp, archive, info, library, workers, restore=True)
        if digest(temp) != info["model_sha256"]:
            raise ValueError("Rebuilt file does not match the original GGUF")
        os.link(temp, output)
    return _report(info, recipe)


def _report(info, recipe):
    records = list(info["tensors"].values())
    counts = {k: sum(r.get(k, 0) for r in records)
              for k in ("groups", "sign_corrections", "support_bytes", "scale_bytes", "exp_bytes")}
    return dict(recipe_bytes=recipe.stat().st_size, recipe_sha256=digest(recipe), tensors=len(records),
                version=info["version"], order_sha256=info.get("order_sha256"), active=info.get("active", ACTIVE),
                model_bytes=info["model_bytes"], model_sha256=info["model_sha256"], **counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("pack", "restore"))
    for key in ("hf", "input", "output", "ggml-base"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--active", type=int, help="Nonzeros per block when packing. Restore uses the archive metadata.")
    p.add_argument("--calibration", type=Path, help="ADMM fit report for a reordered student")
    p.add_argument("--moments", type=Path, help="Float moment directory used to reproduce the permutation")
    args = p.parse_args()
    before = time.monotonic()
    run = pack_recipe if args.mode == "pack" else restore_recipe
    options = {}
    if args.active is not None:
        if args.mode != "pack" or not 1 <= args.active <= GROUP:
            p.error("--active applies only to pack and must be between 1 and 256")
        options["active"] = args.active
    if args.moments or args.calibration:
        if not (args.mode == "pack" and args.moments and args.calibration):
            p.error("Supply both --moments and --calibration for packing a reordered student")
        from .ablation import calibration_orders
        fit = json.loads(args.calibration.read_text())
        calibrated = fit["solver"].get("active", ACTIVE)
        if args.active is not None and args.active != calibrated:
            p.error("Different support size in the calibration report")
        options["active"] = calibrated
        orders = calibration_orders(args.moments, fit)
        options["orders"] = np.stack([orders[i] for i in range(len(orders))])
    report = run(args.hf, args.input, args.output, args.ggml_base, args.workers, **options)
    report.update(mode=args.mode, input=str(args.input), output=str(args.output),
                  elapsed=time.monotonic()-before, workers=args.workers, threads=torch.get_num_threads())
    args.output.with_name(args.output.name + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
