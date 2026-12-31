> **Legacy protocol.** This document describes an earlier experiment. Use the [IQCDNet reproduction guide](../docs/reproduction.md) for the final paper settings and stage order.

# Protocol B carrier compensation x input representation

The entry point is `scripts/47_run_carrier_representation_ablation.py`.
This experiment uses `data/processed/leo_7mods_joint_practical.h5` and
`data/splits/leo_7mods_joint_practical_splits.npz`, with 15,400 training,
7,700 validation, and 7,700 test frames. N is 8,192 and the sample rate is
200 kHz. No frame-length campaign data are used.

## Run and resume

From the repository root in PowerShell:

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
& $py scripts/47_run_carrier_representation_ablation.py --smoke --device cuda --workers 4
& $py scripts/47_run_carrier_representation_ablation.py --device cuda --workers 4
```

Formal processing requires a completed smoke experiment. The smoke experiment
uses subsets of the original splits, with two training and one validation/test
frame per modulation at -7, 2, and 20 dB. It trains all 12 cells for one epoch,
then performs all four frozen-model evaluations. These are plumbing checks,
not scientific results. Re-running the command resumes completed stages and
uses `last.pt` for interrupted training. A `campaign.lock` prevents concurrent
runners. After an externally killed process, remove that lock only after
verifying that its recorded PID and all child training processes have stopped.

For a hidden persistent run after smoke succeeds:

```powershell
$root = (Get-Location).Path
$logs = Join-Path $root 'outputs\results\carrier_representation_protocol_b'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
Start-Process -FilePath (Join-Path $root '.venv-cuda\Scripts\python.exe') `
  -ArgumentList @('scripts/47_run_carrier_representation_ablation.py', '--device', 'cuda', '--workers', '4') `
  -WorkingDirectory $root -WindowStyle Hidden `
  -RedirectStandardOutput (Join-Path $logs 'campaign.stdout.log') `
  -RedirectStandardError (Join-Path $logs 'campaign.stderr.log') -PassThru
Get-Content (Join-Path $logs 'status.json')
Get-Content (Join-Path $logs 'completeness.json')
```

## Locked conditions and audits

The formal cached acquisition estimates are from
`data/features/dcft_acquisition/protocol_b_pilot.h5`. The HDF5 run attributes
must specify DCFT acquisition, a rate step of 160 Hz/s, an FFT length of 2,048,
and `unwrap_centered_cfo=false`. The complete pilot estimator configuration is
recorded in `protocol.json`, and the estimates are snapshotted with source
SHA-256. There is no separate CFO fit or repeated joint estimation.

No compensation copies the received I/Q bit for bit. CFO-only applies the
shared CFO estimate and zero rate. Proposed applies the same CFO and the joint
rate estimate. Oracle uses the recorded simulator residual `fd0` and `mu`.
Only carrier phase is corrected. Each processed waveform is passed through
the existing exact-mixture 48-dimensional descriptor construction. Its pilot
gain, cross-fitted pilot residual, receiver SNR estimate, and candidate scores
are recomputed. No true SNR, CFO, or rate enters the descriptor function.

The Proposed waveform and descriptor are checked against the formal main
cache on 77 test frames stratified by modulation and SNR. All main cached
labels, SNRs, and joint estimates are also checked. The CD-only model must
have no raw I/Q branch, and its logits must be unchanged when I/Q is absent
or replaced by random inputs. Every evaluation verifies the exact test
indices, labels, SNRs, sample count, and reported accuracy.

Each representation uses its existing model YAML and `train_long.yaml`.
Seeds are 41, 73, 107, 149, and 211. CD statistics are fitted to that cell's
training inputs only. I/Q uses the paper's per-frame z-score normalization.
Checkpoints are chosen by validation accuracy. Reused Proposed checkpoints
must match the source paths, split hash, model/training settings, statistics,
checkpoint configuration, validation-best accuracy, and freshly recomputed
per-frame predictions. Otherwise the experiment stops with a specific error.

The frozen diagnostic uses only Proposed fusion checkpoints and the exact
normalization stored in those checkpoints. Changing the front end rebuilds
both I/Q and CD. This measures model sensitivity to front-end switching and
may include input distribution shift, not the separately trained effect.

## Outputs

All new results are under `outputs/results/carrier_representation_protocol_b`.
New checkpoints and features use the same campaign name under
`outputs/checkpoints` and `data/features`. Smoke uses a `_smoke` suffix.
Original results are retained. Each cell has `cell.json`, `test.csv`, and
`test.summary.json`, recording source data, split, front end, features,
checkpoint, normalization, and prediction provenance.

- `main_table.csv`: the 4 x 3 overall table, percent accuracy mean +/- sample SD.
  Incomplete entries explicitly show the completed seed count.
- `seed_accuracy.csv`, `accuracy_summary.csv`: overall and every SNR.
- `paired_seed_differences.csv`, `paired_difference_summary.csv`: signed carrier
  and representation differences, plus differences in differences.
- `frozen_*accuracy.csv`, `frozen_*summary.csv`: separate frozen-model results.
- `completeness.json`: every missing cell and frozen evaluation.
- `manuscript_results.md`: generated only when all 60 cells and 20 frozen
  evaluations are complete. No TeX is generated.

Differences are computed within matched seed before aggregation. Sample
standard deviation uses ddof=1. Oracle and fusion are not assumed to dominate.
