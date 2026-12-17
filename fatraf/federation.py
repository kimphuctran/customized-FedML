"""Synchronous, sample-weighted, two-stage FedAvg for a fixed client roster."""
from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import features, windows
from .detector import Config, Detector
from .metrics import evaluate, kqp
from .data import window_labels
from .models import make_autoencoder_model

FORMAT = 1


@dataclass(frozen=True)
class FederationConfig(Config):
    auto_rounds: int = 5
    rounds: int = 5
    # In federated runs these are LOCAL epochs per communication round.
    auto_epochs: int = 1
    epochs: int = 1
    lr: float = 0.001

    def __post_init__(self):
        super().__post_init__()
        for key in ("window", "latent", "layers", "width", "heads", "batch_size",
                    "epochs", "auto_epochs", "auto_rounds", "rounds", "cache_mb", "seed"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if min(self.auto_rounds, self.rounds) < 1:
            raise ValueError("both stages require at least one round")
        if not math.isfinite(self.lr) or self.lr <= 0 or not 0 <= self.seed < 2**31:
            raise ValueError("invalid learning rate or seed")


@dataclass
class LocalData:
    """Only this client's normal training rows; never derived from test labels."""
    fit: torch.Tensor
    calibration: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_training(cls, values, config, channels):
        values = features(values)
        if values.shape[1] != channels:
            raise ValueError("client channel count differs from federation configuration")
        split = int(len(values) * (1 - config.calibration))
        prefix, calibration = values[:split], values[split:]
        if len(prefix) < config.window or len(calibration) <= config.window:
            raise ValueError("client requires a fit window and at least two calibration windows")
        center = prefix.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = prefix.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale == 0] = 1.0
        fit = ((prefix.astype(np.float64) - center) / scale).astype(np.float32)
        if not np.isfinite(fit).all():
            raise ValueError("normalization produced nonfinite values")
        return cls(windows(fit, config.window), calibration.copy(), center, scale)


def read_training(path):
    """Read only training rows during a federated update."""
    with np.load(path, allow_pickle=False) as archive:
        if "training" not in archive:
            raise ValueError("NPZ requires 'training'")
        return features(archive["training"])


def _models(config, channels):
    ae = make_autoencoder_model(config.window, config.latent, channels, config.dropout)
    detector = Detector(config, channels, autoencoder=ae)
    return ae, detector


def _cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _state_ok(actual, expected):
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        raise ValueError("state parameter keys mismatch")
    for key, ref in expected.items():
        value = actual[key]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.shape != ref.shape or value.dtype != ref.dtype
                or not torch.isfinite(value).all()):
            raise ValueError(f"invalid state tensor: {key}")


def _digest(checkpoint):
    meta = {key: value for key, value in checkpoint.items() if key not in ("ae", "reconstructor")}
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for name in ("ae", "reconstructor"):
        for key, tensor in sorted(checkpoint[name].items()):
            digest.update(json.dumps([name, key, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def stage(checkpoint):
    config = FederationConfig(**checkpoint["config"])
    step = checkpoint["step"]
    if step < config.auto_rounds:
        return "ae"
    if step < config.auto_rounds + config.rounds:
        return "reconstructor"
    return "complete"


def _roster(clients):
    clients = list(clients)
    if (len(clients) < 2 or any(not isinstance(x, str) or not x.strip() for x in clients)
            or len(set(clients)) != len(clients)):
        raise ValueError("provide at least two unique, nonempty client IDs")
    return sorted(clients)


def initialize(config, channels, clients):
    if type(channels) is not int or channels < 1:
        raise ValueError("channels must be a positive integer")
    clients = _roster(clients)
    torch.manual_seed(config.seed)
    ae, detector = _models(config, channels)
    return {"format": FORMAT, "session": uuid.uuid4().hex, "config": asdict(config),
            "channels": channels, "clients": clients, "step": 0,
            "ae": _cpu_state(ae), "reconstructor": _cpu_state(detector.reconstructor)}


def restore(checkpoint):
    if (not isinstance(checkpoint, dict) or set(checkpoint) !=
            {"format", "session", "config", "channels", "clients", "step", "ae", "reconstructor"}
            or checkpoint["format"] != FORMAT):
        raise ValueError("unsupported federation checkpoint")
    config = FederationConfig(**checkpoint["config"])
    channels = checkpoint["channels"]
    if (type(channels) is not int or channels < 1
            or type(checkpoint["step"]) is not int
            or not 0 <= checkpoint["step"] <= config.auto_rounds + config.rounds
            or not isinstance(checkpoint["session"], str) or not checkpoint["session"]
            or checkpoint["clients"] != _roster(checkpoint["clients"])):
        raise ValueError("invalid federation checkpoint metadata")
    ae, detector = _models(config, channels)
    _state_ok(checkpoint["ae"], ae.state_dict())
    _state_ok(checkpoint["reconstructor"], detector.reconstructor.state_dict())
    ae.load_state_dict(checkpoint["ae"], strict=True)
    detector.reconstructor.load_state_dict(checkpoint["reconstructor"], strict=True)
    return config, ae, detector


@torch.no_grad()
def _latent_cache(encoder, fit, config, channels, device):
    if len(fit) * config.latent * channels * 4 > config.cache_mb * 1024**2:
        return None
    cache = torch.empty((len(fit), config.latent, channels), dtype=torch.float32)
    for start in range(0, len(fit), config.batch_size):
        stop = min(start + config.batch_size, len(fit))
        cache[start:stop] = encoder(fit[start:stop].to(device)).cpu()
    return cache


def local_update(checkpoint, client, training, device="cpu"):
    config, ae, detector = restore(checkpoint)
    current = stage(checkpoint)
    if current == "complete" or client not in checkpoint["clients"]:
        raise ValueError("completed federation or unknown client")
    data = LocalData.from_training(training, config, checkpoint["channels"])
    # Stable but distinct seed per client/round, independent of client ordering.
    key = f"{config.seed}:{checkpoint['step']}:{client}".encode()
    torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63)
    ae.to(device)
    detector.to(device)
    samples = data.fit
    if current == "ae":
        model, epochs = ae, config.auto_epochs
        def loss_fn(batch):
            return nn.functional.mse_loss(ae(batch), batch)
    else:
        ae.eval().requires_grad_(False)
        model, epochs = detector.reconstructor, config.epochs
        cached = _latent_cache(ae.encoder, samples, config, checkpoint["channels"], device)
        if cached is not None:
            samples = cached

        def loss_fn(batch):
            with torch.no_grad():
                z = ae.encoder(batch) if cached is None else batch
            return detector.errors(z).mean()

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    losses = []
    for _ in range(epochs):
        total = torch.zeros((), dtype=torch.float64, device=device)
        for indices in torch.randperm(len(samples)).split(config.batch_size):
            batch = samples[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += loss.detach().double() * len(indices)
        losses.append(total.item() / len(samples))
    state = _cpu_state(model)
    _state_ok(state, checkpoint[current])
    return {"format": FORMAT, "client": client, "base": _digest(checkpoint),
            "stage": current, "step": checkpoint["step"], "count": len(data.fit),
            "losses": losses, "state": state}


def aggregate(checkpoint, updates):
    """All registered clients must submit exactly one update of the current round.

    Validations precede averaging. Trainable tensors use a float64 accumulator;
    fixed buffers must equal the base and are copied, not averaged.
    """
    config, ae, detector = restore(checkpoint)
    current = stage(checkpoint)
    if current == "complete":
        raise ValueError("federation already complete")
    model = ae if current == "ae" else detector.reconstructor
    parameter_keys = set(dict(model.named_parameters()))
    base = checkpoint[current]
    fingerprint = _digest(checkpoint)
    seen = {}
    for update in updates:
        if (not isinstance(update, dict) or set(update) !=
                {"format", "client", "base", "stage", "step", "count", "losses", "state"}
                or update["format"] != FORMAT or update["base"] != fingerprint
                or update["step"] != checkpoint["step"] or update["stage"] != current):
            raise ValueError("wrong, stale or malformed client update")
        client = update["client"]
        if client not in checkpoint["clients"] or client in seen:
            raise ValueError("unknown or duplicate client update")
        count = update["count"]
        if type(count) is not int or not 0 < count <= 2**53:
            raise ValueError("client sample count must be a positive integer")
        losses = update["losses"]
        expected_epochs = config.auto_epochs if current == "ae" else config.epochs
        if (not isinstance(losses, list) or len(losses) != expected_epochs
                or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in losses)):
            raise ValueError("invalid client loss history")
        _state_ok(update["state"], base)
        for key in base.keys() - parameter_keys:
            if not torch.equal(update["state"][key], base[key]):
                raise ValueError(f"client modified immutable buffer {key}")
        seen[client] = update
    if set(seen) != set(checkpoint["clients"]):
        raise ValueError("missing client updates")
    ordered = [seen[client] for client in checkpoint["clients"]]
    total = sum(update["count"] for update in ordered)
    averaged = {}
    for key, value in base.items():
        if key not in parameter_keys:
            averaged[key] = value.clone()
            continue
        acc = torch.zeros_like(value, dtype=torch.float64, device="cpu")
        for update in ordered:
            acc.add_(update["state"][key].detach().cpu().double(), alpha=update["count"] / total)
        averaged[key] = acc.to(dtype=value.dtype)
    _state_ok(averaged, base)
    new = {**checkpoint, current: averaged, "step": checkpoint["step"] + 1}
    # Avoid aliasing other stage tensors with the input checkpoint.
    other = "reconstructor" if current == "ae" else "ae"
    new[other] = {key: value.clone() for key, value in checkpoint[other].items()}
    report = {"step": new["step"], "stage": current, "windows": total,
              "clients": {u["client"]: u["count"] for u in ordered},
              "weighted_loss": sum(u["losses"][-1] * (u["count"] / total) for u in ordered)}
    return new, report


def calibrate(checkpoint, client, training, device="cpu"):
    config, ae, detector = restore(checkpoint)
    if stage(checkpoint) != "complete" or client not in checkpoint["clients"]:
        raise ValueError("finish both stages and select a registered client")
    data = LocalData.from_training(training, config, checkpoint["channels"])
    detector.center.copy_(torch.from_numpy(data.center))
    detector.scale.copy_(torch.from_numpy(data.scale))
    detector.to(device).eval().requires_grad_(False)
    scores = detector.score(data.calibration)
    detector.threshold = (float(np.quantile(scores, 1 - config.q, method="higher"))
                          if config.method == "quantile" else kqp(scores, config.q))
    return detector, len(scores)


def assess(detector, test, labels=None):
    scores = detector.score(test)
    end = np.arange(detector.config.window - 1, len(test), dtype=np.int64)
    alarms = scores > detector.threshold
    arrays = {"start": end - detector.config.window + 1, "end": end,
              "score": scores, "alarm": alarms}
    summary = {"threshold": detector.threshold, "windows": len(scores),
               "alarms": int(alarms.sum())}
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != (len(test),) or not np.isin(labels, (0, 1)).all():
            raise ValueError("expected one binary label per test row")
        arrays["label"] = overlap = window_labels(labels, detector.config.window)
        arrays["end_label"] = labels[end].astype(bool)
        summary["overlap_metrics"] = evaluate(scores, overlap, detector.threshold)
        summary["endpoint_metrics"] = evaluate(scores, arrays["end_label"], detector.threshold)
    return arrays, summary


def save_artifact(path, obj):
    """Write a trusted tensor-only artifact atomically in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(obj, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_artifact(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_detector(path, detector, client):
    if detector.threshold is None or not math.isfinite(detector.threshold):
        raise ValueError("calibrated detector required")
    save_artifact(path, {"format": FORMAT, "kind": "fatraf-detector",
                         "config": asdict(detector.config), "channels": detector.channels,
                         "client": client, "threshold": detector.threshold,
                         "state": _cpu_state(detector)})


def load_detector(path, device="cpu"):
    artifact = load_artifact(path)
    if artifact.get("format") != FORMAT or artifact.get("kind") != "fatraf-detector":
        raise ValueError("unsupported detector artifact")
    config = FederationConfig(**artifact["config"])
    channels = artifact["channels"]
    if type(channels) is not int or channels < 1:
        raise ValueError("invalid channel count")
    detector = Detector(config, channels)
    _state_ok(artifact["state"], detector.state_dict())
    detector.load_state_dict(artifact["state"], strict=True)
    threshold = artifact["threshold"]
    if (type(threshold) not in (int, float) or not math.isfinite(threshold)
            or threshold < 0 or not (detector.scale > 0).all()):
        raise ValueError("invalid detector normalization or threshold")
    detector.threshold = float(threshold)
    return detector.to(device).eval().requires_grad_(False)
