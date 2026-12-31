# customized-FedML — FATRAF 2.0

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

A corrected, standalone federated time-series anomaly detector for multivariate
and univariate signals, based on the ATRAF Transformer–Fourier architecture.
The maintained path is the `fatraf` Python package. It replaces the former
FATRAF Transformer server, client, simulator and inference launchers with a
synchronous FedAvg protocol. The old LockEdge, VAE-LSTM, RUL and FedML code
remain in the repository; those workflows are **not** validated by this release.

**Original ATRAF and FATRAF study**

Huong Thu Truong, Bac Phuong Ta, Quang Anh Le, Dan Minh Nguyen, Cong Thanh Le, Hoang Xuan Nguyen, Ha Thu Do, Hung Tai Nguyen, Kim Phuc Tran. [Light-weight federated learning-based anomaly detection for time-series data in industrial control systems](https://doi.org/10.1016/j.compind.2022.103692). *Computers in Industry*, 140 (2022), 103692.

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The actual quick simulation used three ECG clients, two autoencoder rounds and two reconstructor rounds. The dashboard shows endpoint precision, recall and F1, local thresholds and time-indexed anomaly scores. These are smoke-test results, not optimized benchmark figures.

[Quick-run summary](docs/quick-run-summary.json) · [Score plot](docs/images/fatraf-quick-run.png)

After running the ECG simulation described below, regenerate the plot:

```bash
python -m pip install matplotlib
python docs/plot_quick_run.py runs/ecg
```

## Install and run

Python 3.10+ and a compatible PyTorch CPU/CUDA installation are required.
From the root directory:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m fatraf --help
```

Run a short three-client simulation using the existing two-channel ECG archives:

```bash
DATA=FedML-Server/VAE-LSTM-related/datasets/NAB-known-anomaly
python -m fatraf simulate --channels 2 --config configs/quick.json \
  --client ecg1="$DATA/ecg_1.npz" \
  --client ecg2="$DATA/ecg_2.npz" \
  --client ecg4="$DATA/ecg_4.npz" --output runs/ecg
```

The quick configuration is a smoke test, not an optimized accuracy benchmark.
Omit `--config` for the default configuration (window 200, latent length 100,
five rounds per stage and one local epoch per round). A JSON configuration
accepts the fields of [FederationConfig](fatraf/federation.py) and
[Config](fatraf/detector.py), including `model` (`hybrid` or `transformer`),
`score_space` (`latent` or `decoded`), `method` (`quantile` or `kqp`),
`q`, `lr`, `batch_size`, `cache_mb`, and `seed`.
Use `--device cuda` on clients with a supported GPU and `--threads N` to
control CPU threading. CPU is the default.

## Federated operation on separate machines

Every site must use the same feature count, order, semantics and units.
Each client holds its own training data. The coordinator does not receive
raw rows, test labels or client normalization/threshold values.

1. Coordinator initializes a session:

```bash
python -m fatraf init --channels 2 --clients siteA siteB \
  --config configs/quick.json --output runs/global0.pt
```

2. Distribute that checkpoint to the sites using your own authenticated,
   confidential transfer mechanism. Each site runs its local command, with the
   same checkpoint and its own ID and data. For example, on siteA:

```bash
python -m fatraf client-update --checkpoint global0.pt \
  --client siteA --data local_A.npz --output updateA.pt
```

   On siteB, substitute `siteB`, `local_B.npz` and `updateB.pt`.
   Each client must keep its training dataset fixed throughout the federation.

3. Coordinator receives the two updates and commits that round:

```bash
python -m fatraf aggregate --checkpoint runs/global0.pt \
  --updates updateA.pt updateB.pt --output runs/global1.pt
```

   Repeat steps 2–3 with the newly issued checkpoint until the reported
   `next_stage` is `complete`. A fixed roster must participate every round.
   Missing, duplicate, stale and wrong-session updates are rejected. The
   aggregation is sample-weighted, not weighted by local epoch count. Retries
   must use the same base checkpoint; the coordinator should advance a session
   sequentially, not fork it. Use distinct filenames for successive rounds.

4. Only after both stages finish, evaluate on each local site and optionally
   deploy the calibrated detector to the same site.

```bash
python -m fatraf evaluate --checkpoint global4.pt --client siteA \
  --data local_A.npz --output runs/siteA
python -m fatraf score --detector runs/siteA/detector.pt \
  --data new_test.npz --output runs/siteA_replay
```

Here `global4.pt` is the fourth aggregate of the quick configuration. Use
your actual final checkpoint. Output directories contain `scores.npz`,
`summary.json` and (for evaluation) `detector.pt`. The latter includes local
normalization and the fixed threshold; do not share it with the coordinator
unless intended. Simulation creates a global checkpoint and numbered site
directories, mapped in the top-level summary.

## Input and evaluation contract

Each NPZ contains `training` (normal fitting and calibration series) and
`test` (scoring series) as finite arrays of shape (time, channels), or vectors
for one channel. For training-only updates the NPZ need only have `training`.
For score-only use only `test` is required. Optional `test_labels` (one 0/1
per row) or `idx_anomaly_test` (zero-based integer indices) enable evaluation.
Only one label representation may be supplied. The shipped preprocessed
archives are supported; this release does not certify their upstream
preprocessing or original split construction.

Training and calibration are split chronologically **before** constructing
overlapping windows. Each site fits its normalization on the fitting prefix;
the held-out suffix needs at least two full windows. Calibration has no
label access. The fitted normalization is also used for test scoring.
Anomaly scores correspond to complete windows and are available at their
inclusive end index; no forward-looking samples beyond that index are used.
The dense encoder mixes raw readings within the window, so the mask is a
**latent-token mask**, not a raw-time forecast mask.

- Stage 1: the server federates the autoencoder using reconstruction loss.
- Stage 2: the resulting shared encoder/decoder are frozen for every client;
  only the Transformer or Transformer–Fourier reconstructor is federated.
  Clients mask the central latent tokens, zero hidden inputs, mask attention
  keys, and optimize hidden-token reconstruction error.
- FedAvg: parameter tensors are averaged by the number of local fit windows
  (float64 accumulation); immutable buffers must match the base checkpoint.
- Each site calibrates its own threshold on held-out training scores, using
  an empirical quantile or normalized KQp. No test-label threshold search.
- The report gives continuous-score ROC AUC, precision, recall and F1 for
  both any-anomaly-in-window labels and endpoint labels. These are unadjusted:
  no anomaly-interval expansion, no oracle threshold, no point adjustment.
  Undefined AUC is null for a single class. Zero-denominator precision,
  recall or F1 is reported as zero.

See [verification notes](docs/fatraf-verification.md) for tested behavior and
limitations. Models and score calculations follow the consolidated
[ATRAF 2.0](https://github.com/telagment/ATRAF) implementation, adapted to
federated training.

## Deployment boundaries

This is synchronous FedAvg with artifact exchange, not a complete network
service. The server verifies schema, round, session fingerprint, roster and
tensor validity, but cannot independently verify clients' claimed sample
counts, identities or honest training. Transport authentication, encryption,
authorization, secure aggregation, differential privacy and Byzantine
resilience are not provided. Model updates may reveal training information.
Use only trusted artifact sources; tensor checkpoints are loaded with
`weights_only=True`, which is not a complete security boundary. Do not expose
these commands as an untrusted public upload service.

The old MQTT/HTTP FATRAF launchers now delegate to the corrected CLI. Their
former arguments and old checkpoints are incompatible. SCAFFOLD, legacy
network orchestration and the other historical model families are outside
the validated scope. Historical LockEdge and VAE instructions are in
[docs/legacy.md](docs/legacy.md), with obsolete dependencies separately in
`requirements-legacy.txt`.
