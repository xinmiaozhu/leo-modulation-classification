> **Legacy protocol.** This document describes an earlier experiment. Use the [IQCDNet reproduction guide](../docs/reproduction.md) for the final paper settings and stage order.

# Controlled trajectory leave-one-elevation-out campaign

This document records the historical controlled-AWGN design. Its fixed-SNR data,
predictions and the 30 old checkpoints were removed on 2026-11-09 because the
manuscript uses the independently retrained joint-impairment campaign in
`LEAVE_ONE_ELEVATION_OUT_JOINT.md`. Commands below are historical descriptions;
their old checkpoints are no longer present. Only the original protocol and
split indices remain under `outputs/results/leave_one_elevation_out`, since
`src/experiments/elevation_joint.py` reads them to construct the current campaign.

## Independent fixed-SNR transfer figure

The new `--fixed-snr-test` branch reuses all 30 completed frozen models. It does
not invoke training or modify the old continuous-SNR experiment. The 11 exact
test SNR values are -10, -7, -4, -1, 2, 5, 8, 11, 14, 17 and 20 dB.

The default is four independent passes for each angle/class/SNR cell, with the
same 24 orbital sampling positions as the original simulator. Thus each cell has
96 frames, each angle has 7,392 frames, and the full set has 44,352 frames.
New payload, channel and noise random streams use data seed 202611052.
The SNR is fixed within each pass. Coherent pilot rate estimation, compensation
and receiver-only descriptors are recomputed. Descriptor construction is checked
against 12 original training-cache frames before evaluation.

Every frozen model evaluates only its omitted elevation. The original checkpoint
normalization is retained. No independent-test frame is used to select models,
fit normalization or modify training. Dataset hashes, model hashes and per-frame
prediction hashes are recorded. Exact raw-frame duplicates against the original
dataset and across the new angle datasets are rejected.

The single-panel figure adopts manuscript Fig. 8's palette, markers, filled/open
symbols, two-column Training / Test legend, typography, 600 dpi PNG export and
210.088 by 184.58284 point PDF page. `Rest / 20 degrees`, for example, denotes
training on the other five angles and testing the model on independent 20-degree
passes. The default main axis displays 0 to 100 percent with 1.5 percentage points of
headroom. An inset expands -4 to 2 dB and 82 to 100.5 percent. Use `--ymin 50`
only when an explicitly truncated main axis is desired. The code prints the number of points outside the
displayed range and records it in figure metadata.

Run from the project root. The smoke check uses separate output directories,
one seed, one pass per cell, and three sampled positions per pass.

```powershell
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --fixed-snr-test --smoke --workers 2 --device cuda --stages prepare evaluate report plot
```

Generate and evaluate the formal independent tests without retraining.

```powershell
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --fixed-snr-test --workers 6 --device cuda --passes-per-class-snr 4 --stages prepare evaluate report
```

Plot completed formal results only.

```powershell
& '.\.venv-cuda\Scripts\python.exe' '.\scripts\48_run_leave_one_elevation_out.py' --fixed-snr-test --stages plot --ymin 0
```

New data are under `data/experiments/leave_one_elevation_out_fixed_snr` and results
under `outputs/results/leave_one_elevation_out_fixed_snr`. The formal output is
`outputs/figures/paper/leave_one_elevation_out_fixed_snr_accuracy.pdf`, with PNG,
curve CSV and metadata JSON alongside it. The old continuous-SNR aggregate
numbers do not describe this new fixed-SNR test distribution and must not be
silently reused in the new figure caption or its results paragraph.

Rerunning preparation resumes by complete passes. Evaluation skips predictions
with valid completion records. A lock prevents concurrent writes. After a crash,
confirm that the recorded PID has exited before removing a stale lock. Changing
the data specification inside an existing formal directory is rejected.

## Retained training provenance

The old continuous-SNR figure, prediction files, numerical summaries and dedicated
execution/plotting functions have been removed. Script 48 now defaults to the
joint-impairment workflow. The old fixed-SNR branch is historical and requires
the explicitly selected controlled-AWGN mode and regenerated data/models.

The original protocol and split files remain under
`outputs/results/leave_one_elevation_out` because the current joint-impairment
experiment depends on them. Historical controlled-AWGN checkpoints and per-model
records have been removed. `src/experiments/elevation_holdout.py` and
`elevation_fixed_snr.py` remain because the current experiment imports their
shared split, waveform and descriptor helpers.

The six original training folds exclude their target angle from training,
validation and calibration. Each fold uses 4,200 training frames and 840 validation
frames, 100 maximum epochs and validation early stopping patience 25. Seeds are
41, 73, 107, 149 and 211. The old controlled-AWGN figure can no longer be
regenerated from cached weights. Calibration passes were reserved and unused
in classification evaluation.
