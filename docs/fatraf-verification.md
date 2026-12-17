# FATRAF 2.0 verification

Local CPU verification: Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.3.5,
SciPy 1.17.0. No GPU or physical edge devices were available.

## Executed checks

- `python -m unittest discover -s tests -v`: model gradients, inference
  determinism, linear decoder, FedAvg with unequal site sample counts,
  nonmutation, invariant update order, frozen encoder/decoder, stale and
  duplicate rejection, malformed tensors, immutable buffers, calibration
  isolation, mask invariance, cached versus uncached computation (numerical
  tolerance), both architectures, both scoring spaces, quantile/KQp,
  checkpoint reload and label-independent alarms.
- Separate command processes exchanged checkpoints and updates for two
  synthetic clients (53 and 69 fitting windows), one autoencoder round and
  one Transformer round. Used decoded scoring and KQp. Reloaded detector
  produced exactly identical saved score arrays in another process.
- Ran the repository ECG1/ECG2/ECG4 simulation using `configs/quick.json`
  (window 64, latent 32, two rounds per stage, one local epoch per round,
  CPU). The configuration was chosen as a short smoke test.

| stage | round | sample-weighted local loss (last local epoch) |
| --- | ---: | ---: |
| autoencoder | 1 | 0.979005 |
| autoencoder | 2 | 0.875617 |
| latent reconstruction | 3 | 1.798679 |
| latent reconstruction | 4 | 0.796669 |

There were 1,403, 1,888 and 2,025 fit windows respectively (5,316 total per
round). Stage losses are different objectives and are not directly comparable.
The held-out calibration sizes were 304, 425 and 459 windows.

| site | test windows | overlap F1 | overlap ROC AUC | endpoint F1 | endpoint ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| ECG1 | 1,778 | 0.4000 | 0.7159 | 0.4696 | 0.7599 |
| ECG2 | 1,224 | 0.4577 | 0.6492 | 0.5428 | 0.7488 |
| ECG4 | 1,058 | 0.0970 | 0.6030 | 0.0878 | 0.5189 |

These are measured, unadjusted metrics using site-local training-only
thresholds. Accuracy is uneven across sites; this is a successful execution
test, **not** a claim of superiority over centralized ATRAF, the historical
paper or other federated methods. No test-based selection of threshold or
configuration was performed. The source archives are preprocessed; their
original data collection and preprocessing have not been independently
audited. Comparisons across papers require identical splits, windows,
preprocessing, decision rules and label conventions.

## Remaining scope

No direct hardware, GPU, MQTT, HTTP, fault-tolerant networking, secure
aggregation, privacy guarantees or legacy SCAFFOLD verification. The older
LockEdge/VAE-LSTM/RUL workflows are preserved but not modernized. This
implementation relies on trusted participating clients with consistent
feature semantics and a fixed training set; it rejects incomplete rounds
rather than silently changing the participation policy. Further accuracy
optimization should use isolated validation time series, not the published
test labels.
