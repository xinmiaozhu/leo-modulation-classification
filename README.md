# IQCDNet for LEO modulation classification

IQCDNet classifies seven payload modulations from an 8192-sample frame. Known pilots drive joint CFO and Doppler-rate estimation. The classifier fuses compensated I/Q with 14 EVM features and 14 Gaussian mixture features. The default DCFT search uses 26 Doppler-rate candidates at 320 Hz/s and a 1024-point FFT.

[Reproduction protocol](docs/reproduction.md) · [Experiment settings](configs/experiment/iqcdnet.json) · [Runner](paper/run.py) · [Tests](tests/test_iqcdnet_paper.py)

## Start here

Run from the root of a source checkout in an isolated Python environment. Python 3.13 was used for local verification. Install a CUDA build of PyTorch first if training on a GPU.

```bash
python -m pip install -e ".[dev,paper]"
python -m pytest tests -q
python paper/run.py smoke
```

The CPU smoke test generates separate training, validation and test frames, fits one model for one epoch, reloads it and runs inference on 77 frames. It checks the pipeline only. No downloaded data or checkpoints are required.

## Generate the inputs

```bash
python paper/run.py generate
```

This creates the main and calibration datasets in `data/processed/` and their split indices in `data/splits/`. The runner checks class and SNR balance, split membership and independence of the carrier draws. The other experiments generate their inputs at the relevant stage.

## Train and evaluate the full experiment

Start with a clean checkout. The full run includes `generate` and requires CUDA and the [DCS-Net implementation](https://github.com/Jwy-EE/DCS-Net/blob/63e15b9b49d21e740b07fc14c6e79bdc07e751ed/models/model.py). Review its terms before use.

```bash
git clone https://github.com/Jwy-EE/DCS-Net.git external/DCS-Net
git -C external/DCS-Net checkout --detach 63e15b9b49d21e740b07fc14c6e79bdc07e751ed
python paper/run.py all --device cuda --workers 4 --jobs 1
```

The full run trains the models, generates additional evaluation frames, runs the ablations and benchmarks, and writes `outputs/paper/rerun/`. This is a large multi-stage experiment. Read the [stage map and resource notes](docs/reproduction.md) before starting. Full retraining is still under validation. A fresh fit can change the selected grid. If selection differs from Grid 4, the runner saves the measured losses and stops before fitting the default receiver.

The repository contains code, configuration, tests and documentation. Datasets, checkpoints, predictions, tables and plots are generated locally and excluded from version control. The original module name `DRCDualNet` remains in use for checkpoint compatibility.
