"""Load preprocessed series and align point labels with stride-one windows."""

import csv
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Series:
    training: np.ndarray | None
    test: np.ndarray
    labels: np.ndarray | None
    columns: list[str] | None = None

    def __post_init__(self):
        self.test = features(self.test)
        if self.training is not None:
            self.training = features(self.training)
            if self.training.shape[1] != self.test.shape[1]:
                raise ValueError(
                    "training and test must have the same number of features"
                )
        if self.labels is not None:
            labels = np.asarray(self.labels)
            if labels.shape != (len(self.test),) or not np.isin(labels, (0, 1)).all():
                raise ValueError("expected one binary label per test row")
            self.labels = labels.astype(bool, copy=False)


def features(values):
    series = np.asarray(values)
    if series.ndim == 1:
        series = series[:, None]
    if series.ndim != 2 or not series.size or series.dtype.kind not in "iuf":
        raise ValueError("features must be a nonempty numeric vector or matrix")
    series = np.ascontiguousarray(series, dtype=np.float32)
    if not np.isfinite(series).all():
        raise ValueError("all features must be finite")
    return series


def _matches_raw_prefix(archive, test):
    prefix = archive["readings"][: len(test)]
    if prefix.shape != test.shape:
        return False
    std, mean = archive["train_std"], archive["train_m"]
    if std.shape != test.shape[1:] or mean.shape != test.shape[1:]:
        return False
    return np.allclose(test * std + mean, prefix)


def _index_labels(archive, test):
    indices = archive["idx_anomaly_test"]
    if test.ndim not in (1, 2):
        raise ValueError("test must be a vector or matrix")
    size = len(test)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("idx_anomaly_test must be a vector of integer indices")
    if np.any(indices < 0):
        # The bundled gesture archive uses negative offsets, while its raw
        # annotations and the matching ann_gun_CentroidA archive are zero-based.
        if (
            np.all(indices < 0)
            and "idx_anomaly" in archive
            and np.array_equal(indices + size, archive["idx_anomaly"])
            and {"readings", "train_std", "train_m"} <= set(archive.files)
            and _matches_raw_prefix(archive, test)
        ):
            warnings.warn(
                "Rebased negative indices verified against the raw test prefix",
                stacklevel=2,
            )
            indices = indices + size
        else:
            raise ValueError("negative anomaly indices cannot be verified")
    if np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("anomaly index outside the test series")
    points = np.zeros(size, dtype=bool)
    points[indices.astype(np.intp)] = True
    return points


def load_npz(path, *, training=True):
    with np.load(path, allow_pickle=False) as archive:
        if "test" not in archive or (training and "training" not in archive):
            raise ValueError(
                "expected 'test' and, for fitting, 'training' in the NPZ file"
            )
        test = archive["test"]
        if "idx_anomaly_test" in archive and "test_labels" in archive:
            raise ValueError("provide either idx_anomaly_test or test_labels")
        labels = (
            _index_labels(archive, test)
            if "idx_anomaly_test" in archive
            else archive.get("test_labels")
        )
        return Series(archive["training"] if training else None, test, labels)


def _csv(path, delimiter):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        header = [s.strip() for s in next(csv.reader(stream, delimiter=delimiter), [])]
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError(f"{path} requires a header with distinct, nonempty names")
        values = np.loadtxt(stream, delimiter=delimiter, comments=None, ndmin=2)
    if values.shape[1] != len(header):
        raise ValueError(f"column count differs from the header in {path}")
    return header, values


def load_csv(test_path, *, train_path=None, label_path=None, delimiter=";"):
    """Read numeric, headered files in the preprocessed SWaT/HAI layout."""
    if len(delimiter) != 1:
        raise ValueError("CSV delimiter must be one character")
    columns, test = _csv(test_path, delimiter)
    train = labels = None
    if train_path is not None:
        train_columns, train = _csv(train_path, delimiter)
        if train_columns != columns:
            raise ValueError("training and test CSV column names and order must match")
    if label_path is not None:
        names, values = _csv(label_path, delimiter)
        if len(names) != 1:
            raise ValueError("label CSV must have a single column")
        labels = values[:, 0]
    return Series(train, test, labels, columns)


def windows(series, width):
    """Return a view of shape (windows, time, channels), without copying overlaps."""
    if not 0 < width <= len(series):
        raise ValueError(
            f"need at least {width} samples in each split, got {len(series)}"
        )
    return torch.from_numpy(series).unfold(0, width, 1).transpose(1, 2)


def window_labels(labels, width):
    """Window i is positive iff any label in [i, i + width) is positive."""
    if not 0 < width <= len(labels):
        raise ValueError("window width must be positive and fit the label vector")
    counts = np.empty(len(labels) + 1, dtype=np.int64)
    counts[0] = 0
    np.cumsum(labels, out=counts[1:])
    return counts[width:] > counts[:-width]
