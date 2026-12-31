# IQCDNet for LEO modulation classification

IQCDNet classifies seven payload modulations from an 8192-sample frame. Known pilots drive joint CFO and Doppler-rate estimation. The classifier fuses compensated I/Q with 14 EVM features and 14 Gaussian mixture features. The default DCFT search uses 26 Doppler-rate candidates at 320 Hz/s and a 1024-point FFT.

[Reproduction protocol](docs/reproduction.md) · [Experiment settings](configs/experiment/iqcdnet.json) · [Runner](paper/run.py) · [Tests](tests/test_iqcdnet_paper.py)

## Start here

Run from the root of a source checkout in an isolated Python environment. Python 3.13 was used for local verification. Install a CUDA build of PyTorch first if training on a GPU.

```bash
python -m pip install -e ".[dev,paper]"
python -m pytest tests -q
python paper/run.py replay
```

The last command uses the records in [paper/reference](paper/reference) and writes tables and figures to `outputs/paper/reference/`. It requires no model files or raw data. The [guide](docs/reproduction.md) identifies the quantities recomputed from predictions and those read from summaries.

| Check | Paper run |
|---|---:|
| Lowest FFT cost satisfying the validation loss budget | Grid 4 |
| Largest simultaneous upper bound on the independent grid test within the design SNRs | 1.49 pp |
| Main test accuracy, five-seed mean ± sample SD | 89.77 ± 0.22% |
| Trainable parameters | 93,095 |

## Evaluate the saved models

The source checkout includes the 77-frame sample and reference records. Model inference requires the separate weight archive. Full evaluation also requires the data archive. Supply local paths to the archives below. The installer verifies SHA-256 digests and refuses to overwrite different files.

```bash
python paper/run.py install ../iqcdnet-weights.zip
python paper/run.py smoke
python paper/run.py install ../iqcdnet-data.tar
python paper/run.py screen --device cpu --workers 2
python paper/run.py main --device cpu --workers 2
```

`smoke` processes one real test frame per modulation and SNR. `screen` evaluates the seven grid candidates and Oracle compensation with five fixed Grid 3 models. `main` runs the five Grid 4 models on all 7,700 main test frames. Each starts from raw I/Q and known pilots.

## Train and evaluate the full experiment

Use a fresh checkout with the data asset only. The complete run uses CUDA and the original [DCS-Net implementation](https://github.com/Jwy-EE/DCS-Net/blob/63e15b9b49d21e740b07fc14c6e79bdc07e751ed/models/model.py). Its source is a separate dependency. Review its terms before use.

```bash
python paper/run.py install ../iqcdnet-data.tar
git clone https://github.com/Jwy-EE/DCS-Net.git external/DCS-Net
git -C external/DCS-Net checkout --detach 63e15b9b49d21e740b07fc14c6e79bdc07e751ed
python paper/run.py all --device cuda --workers 4 --jobs 1
```

The full run trains the models, generates additional evaluation frames, runs the ablations and benchmarks, and writes `outputs/paper/rerun/`. This is a large multi-stage experiment. Read the [stage map and resource notes](docs/reproduction.md) before starting. Full retraining is still under validation. A fresh fit can change the selected grid. If selection differs from Grid 4, the runner saves the measured losses and stops before fitting the default receiver.

Use `paper/run.py` for the final experiments. Earlier study notes under `experiments/` and standalone scripts may use a 48-feature model or earlier grids. The original module name `DRCDualNet` remains in use for checkpoint compatibility.
