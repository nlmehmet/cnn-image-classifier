"""Run a fixed, validation-selected CNN configuration across distinct seeds."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys


def summarize(runs, seeds):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("At least two distinct seeds required")
    if len(runs) != len(seeds):
        raise ValueError("Missing experiment results")
    for run, seed in zip(runs, seeds):
        if run.get("selection_metric") != "val_acc" or run["args"]["seed"] != seed:
            raise ValueError("Unexpected seed or selection metric")
        for key in ("best_val_acc", "test_acc"):
            value = run[key]
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid accuracy")
    return {key: {"mean": statistics.mean(run[key] for run in runs),
                  "sample_std": statistics.stdev(run[key] for run in runs),
                  "values": [run[key] for run in runs]}
            for key in ("best_val_acc", "test_acc")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--bn", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.)
    args = parser.parse_args(argv)
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("At least two distinct seeds required")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**32)")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or not 0 <= args.dropout < 1:
        parser.error("Invalid training configuration")
    output = args.output_dir.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("Choose a fresh output directory")
    root = Path(__file__).resolve().parent
    runs = []
    hashes = {}
    for seed in args.seeds:
        name = f"seed_{seed}"
        folder = output / name
        command = [sys.executable, str(root / "train.py"), "--name", name,
                   "--seed", str(seed), "--epochs", str(args.epochs),
                   "--batch-size", str(args.batch_size), "--workers", str(args.workers),
                   "--data-dir", str(args.data_dir.resolve()),
                   "--results-dir", str(folder / "results"),
                   "--models-dir", str(folder / "models"), "--dropout", str(args.dropout)]
        if args.augment:
            command.append("--augment")
        if args.bn:
            command.append("--bn")
        subprocess.run(command, check=True)
        result_path = folder / "results" / f"{name}.json"
        checkpoint_path = folder / "models" / f"{name}.pt"
        with result_path.open(encoding="utf-8") as stream:
            runs.append(json.load(stream))
        for path in (result_path, checkpoint_path):
            hashes[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    import torch
    import torchvision
    report = {
        "schema_version": 1,
        "seeds": args.seeds,
        "configuration": {"epochs": args.epochs, "batch_size": args.batch_size,
                          "workers": args.workers, "augment": args.augment,
                          "bn": args.bn, "dropout": args.dropout,
                          "val_fraction": .1, "lr": .001},
        "interpretation": "Seeds vary both data split and initialization; no selection across test scores.",
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "torchvision": torchvision.__version__},
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(root.glob("*.py"))},
        "artifact_sha256": hashes,
        "metrics": summarize(runs, args.seeds),
    }
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["metrics"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
