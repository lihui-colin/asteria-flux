"""Measure how two student branches changed the same serialized FP16 scales."""
from collections import Counter, defaultdict
import math

import numpy as np


def _measure(blocks):
    first, *others = blocks
    if any(not np.array_equal(first[:, :52], b[:, :52]) for b in others):
        raise ValueError("The three models use different ternary codes")
    origin, focused, uniform = (b[:, 52:].copy().view("<f2").ravel().astype(np.float64) for b in blocks)
    if any(not np.isfinite(s).all() or np.any(s <= 0) for s in (origin, focused, uniform)):
        raise ValueError("Invalid scale in branch comparison")
    a, b = focused-origin, uniform-origin
    return dict(groups=origin.size, focused_changed=int(np.count_nonzero(a)), uniform_changed=int(np.count_nonzero(b)),
                different=int(np.count_nonzero(focused != uniform)), origin=float(np.sum(origin*origin)),
                a=float(np.sum(a*a)), b=float(np.sum(b*b)), inner=float(np.sum(a*b)),
                gap=float(np.sum((focused-uniform)**2)))


def _summary(stats):
    length = math.sqrt(stats["a"]*stats["b"])
    return dict(groups=stats["groups"], focused_changed=stats["focused_changed"],
                uniform_changed=stats["uniform_changed"], different=stats["different"],
                cosine=stats["inner"]/length if length else None,
                focused_relative_l2=math.sqrt(stats["a"]/stats["origin"]),
                uniform_relative_l2=math.sqrt(stats["b"]/stats["origin"]),
                gap_relative_l2=math.sqrt(stats["gap"]/stats["origin"]))


def inspect_tensors(general, focused, uniform):
    all_groups, layers, projections = Counter(), defaultdict(Counter), defaultdict(Counter)
    unchanged = 0
    for tensors in zip(general, focused, uniform, strict=True):
        first = tensors[0]
        if any(t.name != first.name or t.tensor_type != first.tensor_type or not np.array_equal(t.shape, first.shape)
               for t in tensors[1:]):
            raise ValueError(f"Inconsistent tensor layout at {first.name}")
        if first.tensor_type.name != "TQ1_0":
            if any(not np.array_equal(t.data.view(np.uint8), first.data.view(np.uint8)) for t in tensors[1:]):
                raise ValueError(f"Unexpected auxiliary change at {first.name}")
            unchanged += 1
            continue
        _, layer, projection, _ = first.name.split(".")
        stats = _measure([t.data.view(np.uint8).reshape(-1, 54) for t in tensors])
        for group in (all_groups, layers[layer], projections[projection]):
            group.update(stats)
    if not all_groups:
        raise ValueError("Missing ternary scales")
    return dict(overall=_summary(all_groups), unchanged_other_tensors=unchanged,
                layers={k: _summary(v) for k, v in layers.items()},
                projections={k: _summary(v) for k, v in projections.items()})


def compare_branches(general, focused, uniform):
    import gguf

    models = {"general": general, "focused": focused, "uniform": uniform}
    result = inspect_tensors(*(gguf.GGUFReader(m["path"]).tensors for m in models.values()))
    result["sha256"] = {k: m["sha256"] for k, m in models.items()}
    return result


def inspect_split(calibrated, trained, mlp, attention, *, separate_training=False):
    """Check frozen bytes and compare each selected family to the full update."""
    groups = {"mlp": {"ffn_gate", "ffn_up", "ffn_down"},
              "attention": {"ssm_out", "attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v", "attn_output"}}
    stats = {name: Counter() for name in groups}
    constant = 0
    for first, full, ff, att in zip(calibrated, trained, mlp, attention, strict=True):
        if any(t.name != first.name or t.tensor_type != first.tensor_type
               or not np.array_equal(t.shape, first.shape) for t in (full, ff, att)):
            raise ValueError(f"Different tensor layout for {first.name}")
        if first.tensor_type.name != "TQ1_0":
            if any(not np.array_equal(first.data.view(np.uint8), t.data.view(np.uint8)) for t in (full, ff, att)):
                raise ValueError(f"Different auxiliary tensor {first.name}")
            constant += 1
            continue
        kind = first.name.split(".")[-2]
        family = next((k for k, names in groups.items() if kind in names), None)
        if not family:
            raise ValueError(f"Unknown projection {first.name}")
        a, b = (t.data.reshape(-1, 54) for t in (first, full))
        if not np.array_equal(a[:, :52], b[:, :52]):
            raise ValueError(f"Different ternary codes in {first.name}")
        updated, frozen = (ff, att) if family == "mlp" else (att, ff)
        if not np.array_equal(first.data, frozen.data):
            raise ValueError(f"Incorrect scope for {first.name}")
        if separate_training:
            # The optimizer followed the scoped model's own gradients after step one.
            stats[family].update(_measure([a, updated.data.reshape(-1, 54), b]))
            stats[family].update(tensors=1)
            continue
        if not np.array_equal(full.data, updated.data):
            raise ValueError(f"Incorrect scope for {first.name}")
        count = int(np.count_nonzero((a[:, 52:] != b[:, 52:]).any(axis=1)))
        stats[family].update(tensors=1, groups=len(a), changed=count)
    if separate_training:
        result = {}
        for family, values in stats.items():
            if not values["focused_changed"] or not values["uniform_changed"]:
                raise ValueError(f"Missing updates in {family}")
            metrics = _summary(values)
            for key in ("changed", "relative_l2"):
                metrics["scoped_" + key] = metrics.pop("focused_" + key)
                metrics["all_" + key] = metrics.pop("uniform_" + key)
            result[family] = dict(metrics, tensors=values["tensors"])
        return dict(**result, unchanged_other_tensors=constant)
    if not all(row["changed"] for row in stats.values()):
        raise ValueError("Both projection families must have updates")
    return dict(**stats, unchanged_other_tensors=constant)


def _check_tool_runs(paths, hashes):
    """Bind each learned branch to the same parent, teacher, data and schedule."""
    from pathlib import Path

    from .evidence import snapshot_digest, training_config
    from .summarize import read

    parent = read(paths["trained"].with_suffix(".json"))
    if parent["output_sha256"] != hashes["trained"] or parent["source_sha256"] != hashes["calibrated"]:
        raise ValueError("Unexpected parent for tool branches")
    reference = None
    for key in ("specialized", "mlp", "attention"):
        path = paths[key]
        export = read(path.with_suffix(".json"))
        folder = path.parent / Path(export["weights"]).parent.name
        run = read(folder / "run.json")
        config = training_config(run)
        step = int(export["step"])
        scope = config.pop("tool_target", "all")
        if (scope != ("all" if key == "specialized" else key)
                or not config.get("focused") or config.get("init_sha256") != parent["weights_sha256"]
                or not config.get("starts_sha256") or not config.get("teacher_id")
                or config["source_sha256"] != hashes["calibrated"] or export["run_id"] != run["run_id"]
                or export["source_sha256"] != hashes["calibrated"] or export["output_sha256"] != hashes[key]
                or not 1 <= step <= config["steps"]
                or snapshot_digest(folder, run, step) != export["weights_sha256"]):
            raise ValueError(f"Wrong checkpoint or projection for tool branch {key}")
        if reference is None:
            reference = step, config
        elif reference != (step, config):
            raise ValueError(f"Different training inputs or schedule for tool branch {key}")
    return reference[0]


def inspect_interpolation(calibrated, trained, mixed, alpha):
    """Check saved FP16 scales against the geometric blend of both rounded endpoints.

    The model is actually built from the trained FP32 master. Rounding that
    endpoint before this independent check can shift the result by one ULP.
    """
    if not 0 < alpha < 1:
        raise ValueError("Expected an interior calibration weight alpha")
    groups = changed = adjacent = unchanged = 0
    for tensors in zip(calibrated, trained, mixed, strict=True):
        first = tensors[0]
        if any(t.name != first.name or t.tensor_type != first.tensor_type or not np.array_equal(t.shape, first.shape)
               for t in tensors[1:]):
            raise ValueError(f"Different tensor layout for {first.name}")
        if first.tensor_type.name != "TQ1_0":
            if any(not np.array_equal(first.data.view(np.uint8), t.data.view(np.uint8)) for t in tensors[1:]):
                raise ValueError(f"Different auxiliary tensor {first.name}")
            unchanged += 1
            continue
        blocks = [t.data.reshape(-1, 54) for t in tensors]
        if any(not np.array_equal(blocks[0][:, :52], b[:, :52]) for b in blocks[1:]):
            raise ValueError(f"Different ternary codes in {first.name}")
        scales = [b[:, 52:].copy().view("<f2").ravel() for b in blocks]
        if any(not np.isfinite(s).all() or np.any(s <= 0) for s in scales):
            raise ValueError(f"Invalid scale in {first.name}")
        a, b, c = scales
        expected = (a.astype(np.float64)**alpha * b.astype(np.float64)**(1-alpha)).astype("<f2")
        distance = np.abs(expected.view("<u2").astype(np.int32) - c.view("<u2"))
        if np.any(distance > 1) or np.any(c < np.minimum(a, b)) or np.any(c > np.maximum(a, b)):
            raise ValueError(f"Inconsistent interpolated scale in {first.name}")
        groups += len(a)
        changed += int(np.count_nonzero(a != c))
        adjacent += int(np.count_nonzero(distance))
    if not groups:
        raise ValueError("Missing ternary scales")
    return dict(alpha=alpha, groups=groups, exact=groups-adjacent, one_ulp=adjacent,
                changed=changed, unchanged_other_tensors=unchanged)


def main():
    import argparse
    from pathlib import Path

    import gguf

    from .compare import digest
    from .evidence import rotation_record
    from .summarize import read, save

    parser = argparse.ArgumentParser(description="Check complementary GGUF projection updates or a scale blend")
    for name in ("calibrated", "trained", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("mlp", "attention", "mixed"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--specialized", type=Path,
                        help="Full tool update trained from --trained alongside independent --mlp and --attention runs")
    parser.add_argument("--alpha", type=float, help="Weight of the calibrated endpoint in log space")
    args = parser.parse_args()
    if args.specialized:
        if args.mixed or args.alpha is not None or not (args.mlp and args.attention):
            parser.error("--specialized requires --mlp and --attention without interpolation")
        names = ("calibrated", "trained", "specialized", "mlp", "attention")
    elif args.mixed and args.alpha is not None and bool(args.mlp) == bool(args.attention):
        names = ("calibrated", "trained", "mixed")
        if args.mlp:
            names += ("mlp", "attention")
    elif args.mlp and args.attention and not args.mixed and args.alpha is None:
        names = ("calibrated", "trained", "mlp", "attention")
    else:
        parser.error("Supply --mlp and --attention, --mixed and --alpha, or both pairs")
    paths = {k: getattr(args, k) for k in names}
    hashes = {k: digest(path) for k, path in paths.items()}
    base = read(args.calibrated.with_suffix(".json"))
    if hashes["calibrated"] != base["sha256"] or base["solver"]["rotation"] != "independent":
        raise ValueError("Expected an independently calibrated base")
    for k in names[1:]:
        verified = read(paths[k].with_suffix(".verified.json"))
        if (verified["source_sha256"] != hashes["calibrated"] or verified["output_sha256"] != hashes[k]
                or verified["auxiliary"]):
            raise ValueError(f"Unverified model {k}")
    rotation = rotation_record(paths.values(), base["solver"])
    tensors = [gguf.GGUFReader(path).tensors for path in paths.values()]
    if args.specialized:
        step = _check_tool_runs(paths, hashes)
        report = dict(step=step, **inspect_split(*tensors[1:], separate_training=True))
    elif args.mixed:
        from .mix_scales import PROJECTION_FILTERS

        parent = read(args.trained.with_suffix(".json"))
        for key in names[2:]:
            child = read(paths[key].with_suffix(".json"))
            selectors = PROJECTION_FILTERS["all" if key == "mixed" else key]
            if (parent["output_sha256"] != hashes["trained"] or child["output_sha256"] != hashes[key]
                    or child["base_sha256"] != parent["weights_sha256"] or float(child["alpha"]) != args.alpha
                    or child["include"] != ",".join(selectors)):
                raise ValueError(f"Mismatched log-scale interpolation or checkpoint for {key}")
        report = inspect_interpolation(*tensors[:3], args.alpha)
        if args.mlp:
            # Frozen bytes come from the trained endpoint, selected bytes from the full mix.
            report["split"] = inspect_split(*tensors[1:])
    else:
        report = inspect_split(*tensors)
    save(args.output, dict(sha256=hashes, rotation=rotation, **report))
    print(report)


if __name__ == "__main__":
    main()
