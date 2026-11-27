# bn-ssl-tsc

Code and results for the study *"Does Batch Normalization Handling Matter when
Fine-Tuning Self-Supervised Time Series Encoders? A Controlled Study In-Domain
and Under Cross-Dataset Transfer"*.

The repository compares six Batch Normalization (BN) handling strategies for
fine-tuning convolutional encoders pre-trained with self-supervised objectives
on UCR/UEA time series classification datasets, in two settings:

- **in-domain**: pre-training and fine-tuning on the same dataset (31 datasets);
- **transfer**: pre-training on a source dataset and fine-tuning on a different
  target of the same modality (8 source→target pairs).

Every comparison includes a supervised model trained from scratch with the same
backbone, labeled subset and optimization budget.

## Design

- **Pre-training on the fine-tuned encoder.** SSL is applied to the same
  backbone (FCN, ResNet1D, InceptionTime; LSTM-FCN optional) that is later
  fine-tuned, so its weights and BN running statistics are transferred.
- **Step-based budget.** epochs = max(20, ceil(min_steps / steps_per_epoch)),
  with at least 2,000 SSL steps and 1,000 fine-tuning steps, so that small
  datasets (e.g. GunPoint, 50 series) receive enough optimizer updates. The
  final model is evaluated (`--es none`); optional early stopping on a
  validation split (`--es val`) or on the training loss (`--es train`). The test
  set is never used for model selection.
- **Diagnostics in every run.** Number of parameters in the optimizer, relative
  change of the backbone weights, starting BN statistics, BN statistics drift
  (RMS), linear CKA between encoder features before and after fine-tuning, and
  SSL loss at the first and last epoch. `analyze.py` turns these into an
  integrity report.
- **Resumable runs** and cached pre-trained encoders.

### BN strategies (`bnft/strategies.py`)

| Strategy | BN mode | Running stats | gamma/beta | Other weights |
|---|---|---|---|---|
| BN-U | train | updated (momentum 0.1) | trainable | trainable |
| BN-LR | train | updated (momentum 0.1) | lr × 0.1 | trainable |
| BN-F | eval | frozen (pre-trained) | frozen | trainable |
| BN-P | eval | frozen (pre-trained) | trainable | trainable |
| AdaBN | eval | re-estimated once on unlabeled target data, then frozen | trainable (head-only warm-up for 5% of the budget) | trainable |
| IN-Adapt | BN replaced by InstanceNorm (initialised with the BN gamma/beta) | none | trainable | trainable |
| BN-LRM (optional) | train | momentum 0.01 | lr × 0.1 | trainable |

The learning rate does not control how fast the running statistics change; that
is set by `momentum`. BN-LR therefore slows only gamma/beta.

### SSL objectives (`bnft/ssl.py`)

- `tnc` (TNC-style): a discriminator separates (anchor, neighbour) window pairs
  from (anchor, distant or other-series) pairs. It does not implement the
  stationarity-based neighbourhood or the positive-unlabeled weighting of the
  original TNC.
- `contrastive` (TS-TCC-style): weak (jitter + scaling) and strong (segment
  permutation + jitter) views aligned with an NT-Xent loss. It does not
  implement the temporal-contrasting module of TS-TCC.
- `none`: supervised training from scratch (reference baseline, run with BN-U).

### Settings and label regimes

- Transfer pairs (`bnft/data.py: TRANSFER_PAIRS`): FordA↔FordB,
  ECG5000→ECG200, ECG5000→TwoLeadECG, ElectricDevices→Computers,
  FaceAll→FaceFour, Lightning7↔Lightning2.
- Each dataset is z-normalised with its own training statistics; AdaBN
  re-estimates BN statistics on the unlabeled target training split.
- Label regimes: `5shot`, `10shot` (k labeled series per class, capped at the
  class size) and `full`. Ratios such as `0.2` are also accepted.

## Setup (macOS, Apple Silicon or Intel)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1     # recommended on Apple Silicon
```

The device is chosen automatically (MPS > CUDA > CPU). MPS is not bit-for-bit
deterministic. Datasets are downloaded by `aeon` into `data_cache/` the first
time they are used.

## Reproducing the paper

```bash
python sanity_checks.py                     # offline, must end with ALL CHECKS PASSED
python -m pytest -q tests/                  # end-to-end test on synthetic data
python run_experiment.py --profile benchmark --seeds 42 7   # in-domain  -> results_benchmark/
python run_experiment.py --profile transfer                 # transfer   -> results_transfer/
python analyze.py --results results_benchmark results_transfer
python dataset_info.py                      # dataset metadata -> dataset_info.csv
```

The per-run results used in the paper are included in `results_benchmark/`
(7,254 runs) and `results_transfer/` (2,808 runs), so `analyze.py` can be run
without repeating the experiments.

### Profiles

| Profile | Settings | Backbones | SSL | Labels | Seeds |
|---|---|---|---|---|---|
| smoke | GunPoint, BasicMotions | FCN | tnc, contrastive, none | 10shot | 1 |
| audit (pilot) | 6 datasets | 4 | tnc, none | 5% / 20% / 100% | 3 |
| benchmark | 31 datasets, in-domain | FCN, ResNet1D, InceptionTime | tnc, contrastive, none | 5shot / 10shot / full | 3 (paper: 42, 7) |
| transfer | 8 pairs | FCN, ResNet1D, InceptionTime | tnc, contrastive, none | 5shot / 10shot / full | 3 |

Batch size 64. Any setting can be overridden, e.g. `--seeds 42 7`,
`--archs FCN ResNet1D`, `--pairs FordA:FordB`. Interrupting is safe: rerun the
same command and it continues where it stopped. Long runs on macOS:

```bash
nohup python run_experiment.py --profile transfer > transfer.log 2>&1 &
caffeinate -i -w $(pgrep -f "run_experiment.py --profile transfer") &
```

## Outputs

- `results_<profile>/raw_results.jsonl`: one row per run (metrics and diagnostics)
- `results_<profile>/config.json`: arguments used
- `<first results dir>/analysis/report.md`: integrity checks, macro-F1 tables,
  gain over supervised-from-scratch, diagnostics, and Friedman / Nemenyi CD /
  pairwise Wilcoxon-Holm tests with datasets (in-domain) or pairs (transfer) as
  blocks, plus CSV tables and figures
- `checkpoints/`: cached pre-trained encoders (not versioned)

## Repository layout

```
bnft/data.py         UCR/UEA loading, label regimes, transfer pairs
bnft/models.py       encoders (FCN, ResNet1D, InceptionTime, LSTM-FCN) + linear head
bnft/ssl.py          TNC-style and TS-TCC-style pre-training
bnft/strategies.py   BN strategies
bnft/train.py        fine-tuning loop and diagnostics
run_experiment.py    experiment driver (profiles, resume, checkpoint cache)
analyze.py           statistics, tables and figures
dataset_info.py      dataset metadata export
sanity_checks.py     offline checks of the strategy implementations
tests/               end-to-end test on synthetic data
```
