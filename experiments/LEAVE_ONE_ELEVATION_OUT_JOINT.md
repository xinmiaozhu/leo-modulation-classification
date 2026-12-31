> **Legacy protocol.** This document describes an earlier experiment. Use the [IQCDNet reproduction guide](../docs/reproduction.md) for the final paper settings and stage order.

# Cross-elevation transfer in the default impaired channel

Script 48 now defaults to this campaign. It regenerates both training and test
waveforms and trains all 30 models from scratch. The earlier AWGN/coherent-rate
experiment is retained separately and is not reused as a default-channel result.

## Source and settings

The exact impairments come from the formal main dataset metadata in
`data/processed/leo_7mods_joint_practical.h5`. The pilot and DCFT configuration comes
from `data/features/dcft_acquisition/protocol_b_pilot.h5`.

- Rician fading with K = 10 dB and additive noise.
- Residual CFO sampled uniformly from -500 to 500 Hz for each frame.
- Fractional timing sampled uniformly from -0.5 to 0.5 samples for each frame.
- Random-walk phase noise with per-step standard deviation 0.0001 rad.
- DCFT acquisition uses 160 Hz/s coarse rate spacing, FFT size 2048 and two
  excluded peak bins. Centered-CFO unwrapping is disabled as in the main paper.
- The original pilot refinement settings are read from the formal cache. Residual
  CFO search is -550 to 550 Hz, rate search is -8160 to -180 Hz/s.
- N = 8192, sample rate 200 kHz, 64 known pilot symbols, 48 receiver-only descriptors.

Only the orbital Doppler-rate trajectories and existing complete-pass role
assignments are reused from the controlled trajectory dataset. Waveforms, payload,
noise, fading, residual CFO, timing and estimates are regenerated. Doppler rate
follows each pass instead of being uniformly sampled as in the main classification
dataset. Residual CFO and timing follow the main paper's per-frame nuisance model,
not a model of continuous tracking error across an entire pass.

## Partitioning and computation

The shared training-data container has 8,064 newly generated frames. Each of the
six folds excludes one of 20, 30, 45, 60, 75 and 90 degrees from training,
validation and reserved calibration. There are 4,200 training and 840 validation
frames per fold. Calibration is reserved but unused in classification evaluation.
All roles contain disjoint complete passes.

Independent testing uses -10, -7, ..., 20 dB. Every angle/class/SNR cell contains
four independent 24-frame passes. This gives 44,352 independent test frames and
7,392 test frames per held angle. Data seed 202611053 is separate from the earlier
AWGN experiment. Dataset and source hashes guard against accidental reuse.

The model and training configurations are unchanged from the main experiment.
Seeds are 41, 73, 107, 149 and 211. Each checkpoint is selected by non-target
validation accuracy. Descriptor normalization is fitted on that fold's training
indices and verified against the checkpoint before testing. Per-frame I/Q z-score
normalization follows the existing receiver. No ideal-channel weight is loaded.

## Commands

```powershell
# Run from the repository root.
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --smoke --workers 2 --device cuda --stages prepare train evaluate report
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --workers 6 --device cuda --stages prepare train evaluate report plot
```

Do not start a second copy while the campaign is running. The lock file records
the active process ID. After interruption, first confirm that the process has
exited before removing a stale lock. Rerunning resumes completed data blocks and
unfinished training from last.pt. The existing trainer does not promise bitwise
equivalence between resumed and uninterrupted training.

Plot only after all 30 runs are complete.

```powershell
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --stages plot
```

Inspect current status.

```powershell
Get-Content '.\outputs\results\leave_one_elevation_out_joint\status.json'
Get-Content '.\outputs\results\leave_one_elevation_out_joint\completeness.json'
```

Create `STOP_AFTER_RUN` in the result directory to request a graceful stop after
the current model and its evaluation. It does not interrupt data generation or
an epoch in progress. Remove it after the process has stopped to continue.

## Outputs

- `data/experiments/leave_one_elevation_out_joint` contains newly generated
  training and independent test waveforms, compensated I/Q, descriptors and metadata.
- `outputs/checkpoints/leave_one_elevation_out_joint` contains the new 30 models.
- `outputs/results/leave_one_elevation_out_joint` contains the frozen protocol,
  source checks, split indices, training/evaluation commands, per-frame predictions,
  verification records and macro summaries. No TeX is generated.
- `outputs/figures/paper/leave_one_elevation_out_joint_accuracy.pdf` and PNG are
  generated only after all formal results pass validation, using the current
  Fig. 8-derived style, full accuracy axis and transition-region inset.

The old controlled test can be explicitly invoked with `--controlled-awgn`.
It is not the default and must not be described as a joint-impairment experiment.
The obsolete trajectory_diagnostic script, output directory and temporary renders
have been deleted.
