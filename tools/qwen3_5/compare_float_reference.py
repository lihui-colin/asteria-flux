"""Compare saved standalone-model logits to independently decoded F32 llama.cpp logits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .verify_gguf import compare_logits, read_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-report", type=Path, required=True)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path("output/gguf_validation/float_comparison.json"))
    parser.add_argument("--max-abs", type=float, default=0.001)
    parser.add_argument("--max-rmse", type=float, default=0.0001)
    parser.add_argument("--max-kl", type=float, default=0.000001)
    args = parser.parse_args()
    torch.set_num_threads(16)
    source = json.loads(args.load_report.read_text())
    report = {"load_report": str(args.load_report), "source_sha256": source["sha256"],
              "packed_runtime_passed": source["passed"],
              "tolerances": {"max_abs": args.max_abs, "rmse": args.max_rmse, "per_token_kl": args.max_kl},
              "comparisons": []}
    for prefix in args.reference:
        ids, expected = read_reference(prefix)
        matching = [item for item in source["comparisons"] if item["token_ids"] == ids]
        if len(matching) != 1:
            raise ValueError("Expected one saved model output with exactly matching token IDs")
        metadata = json.loads(Path(str(prefix) + ".metadata.json").read_text())
        provenance = json.loads(Path(metadata["gguf_path"] + ".source.json").read_text())
        if provenance["source_sha256"] != source["sha256"]:
            raise ValueError("F32 reference was not derived from the loaded source GGUF")
        actual = torch.from_numpy(np.load(matching[0]["model_logits"], allow_pickle=False))
        metrics = compare_logits(actual, expected)
        metrics.update(reference=str(prefix), reference_metadata=metadata, source_provenance=provenance, token_ids=ids)
        metrics["passed"] = (metrics["max_abs_error"] <= args.max_abs and metrics["rmse"] <= args.max_rmse
                             and metrics["max_kl_reference_to_model"] <= args.max_kl)
        report["comparisons"].append(metrics)
        print(json.dumps(metrics), flush=True)
    report["passed"] = all(item["passed"] for item in report["comparisons"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
