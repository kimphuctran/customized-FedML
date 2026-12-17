"""Run a local simulation or exchange artifacts between independent sites."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_npz
from .federation import (
    FederationConfig, aggregate, assess, calibrate, initialize, load_artifact,
    load_detector, local_update, read_training, save_artifact, save_detector, stage,
)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _output(path, detector, series, calibration_windows=None):
    arrays, report = assess(detector, series.test, series.labels)
    if calibration_windows is not None:
        report["calibration_windows"] = calibration_windows
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "scores.npz", **arrays)
    _json(path / "summary.json", report)
    return report


def _config(args):
    return FederationConfig(**(json.loads(args.config.read_text()) if args.config else {}))


def _settings(parser):
    parser.add_argument("--config", type=Path, help="JSON object of FederationConfig overrides")
    parser.add_argument("--channels", type=int, required=True)


def _runtime(parser):
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=1, help="CPU intra-op threads")


def parser():
    main = argparse.ArgumentParser(description=__doc__)
    sub = main.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init", help="initialize one global checkpoint")
    _settings(p)
    p.add_argument("--clients", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("client-update", help="train one client from a global checkpoint")
    _runtime(p)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--client", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("aggregate", help="accept one update per registered client")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--updates", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("evaluate", help="calibrate locally and evaluate final global model")
    _runtime(p)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--client", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score", help="score test rows with existing local detector")
    _runtime(p)
    p.add_argument("--detector", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("simulate", help="run the same protocol in a single process")
    _settings(p)
    _runtime(p)
    p.add_argument("--client", action="append", required=True, metavar="ID=NPZ")
    p.add_argument("--output", type=Path, required=True)
    return main


def run(args):
    if hasattr(args, "threads"):
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
    else:
        torch.set_num_threads(1)
    if args.command == "init":
        checkpoint = initialize(_config(args), args.channels, args.clients)
        save_artifact(args.output, checkpoint)
        return {"stage": stage(checkpoint), "step": checkpoint["step"],
                "session": checkpoint["session"]}
    if args.command == "client-update":
        checkpoint = load_artifact(args.checkpoint)
        update = local_update(checkpoint, args.client, read_training(args.data), args.device)
        save_artifact(args.output, update)
        return {key: value for key, value in update.items() if key != "state"}
    if args.command == "aggregate":
        checkpoint = load_artifact(args.checkpoint)
        result, report = aggregate(checkpoint, [load_artifact(p) for p in args.updates])
        save_artifact(args.output, result)
        return {**report, "next_stage": stage(result)}
    if args.command == "evaluate":
        checkpoint = load_artifact(args.checkpoint)
        detector, count = calibrate(checkpoint, args.client, read_training(args.data), args.device)
        report = _output(args.output, detector, load_npz(args.data, training=False), count)
        save_detector(args.output / "detector.pt", detector, args.client)
        return report
    if args.command == "score":
        detector = load_detector(args.detector, args.device)
        return _output(args.output, detector, load_npz(args.data, training=False))
    paths = {}
    for entry in args.client:
        client, sep, path = entry.partition("=")
        if not sep or not client or not path or client in paths:
            raise ValueError("unique --client ID=NPZ expected")
        paths[client] = Path(path)
    # Duplicate raw files would not represent independent clients.
    if len({p.resolve() for p in paths.values()}) != len(paths):
        raise ValueError("use distinct data files per simulated client")
    checkpoint = initialize(_config(args), args.channels, paths)
    training = {client: read_training(path) for client, path in paths.items()}
    history = []
    args.output.mkdir(parents=True, exist_ok=True)
    while stage(checkpoint) != "complete":
        updates = [local_update(checkpoint, client, training[client], args.device)
                   for client in checkpoint["clients"]]
        checkpoint, report = aggregate(checkpoint, updates)
        history.append(report)
        print(json.dumps(report), flush=True)
    save_artifact(args.output / "global.pt", checkpoint)
    reports = {}
    for i, client in enumerate(checkpoint["clients"]):
        detector, count = calibrate(checkpoint, client, training[client], args.device)
        dest = args.output / f"client_{i}"
        report = _output(dest, detector, load_npz(paths[client], training=False), count)
        save_detector(dest / "detector.pt", detector, client)
        reports[client] = {"directory": dest.name, **report}
    result = {"config": checkpoint["config"], "history": history, "clients": reports}
    _json(args.output / "summary.json", result)
    return result


def main():
    args = parser().parse_args()
    try:
        result = run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser().error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
