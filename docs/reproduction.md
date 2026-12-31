# Reproducing IQCDNet

Run every command from the checkout root. The [README](../README.md) includes installation and complete command sequences. A clean directory for each experiment prevents accidental reuse of old feature caches. The `paper` directory contains the final protocol. The numbered scripts and `src` also support earlier studies.

## Inputs and independence

| Input | Role | Size |
|---|---|---:|
| Main training split | Fit networks and descriptor normalization | 15,400 |
| Main validation split | Early stopping | 7,700 |
| Validation subset at −7, −4, −1, 2 and 5 dB | Compare grids with fixed Grid 3 classifiers | 3,500 |
| Independent calibration frames | Inject signed residual phase profiles for Fig. 5(a) | 3,500 |
| Main test split | Fig. 5, estimator and representation comparisons, benchmarks | 7,700 |
| Independent grid test | Confirm the selected receiver after refitting | 77,000 |

The main splits cover seven classes and 11 SNRs from −10 through 20 dB. The validation subset belongs to the validation split. The calibration set has independent carrier draws. The grid test uses ten additional blocks of 7,700 simulated frames. The per-modulation, frame-length, pilot-spacing, multipath and elevation studies use separate generators or dedicated evaluation sets.

`iqcdnet-data.tar` contains the two raw datasets and their split files. [The manifest](../paper/data_manifest.json) lists the individual hashes. `iqcdnet-weights.zip` contains ten checkpoints, normalization statistics, seed IDs, descriptor order and checkpoint hashes for Grids 3 and 4. The small sample shipped in the tree contains 77 main test frames and must be kept out of training.

| Asset | SHA-256 |
|---|---|
| `iqcdnet-data.tar` | `2ded9c5121d3410d54cb8cfdf167d3c19bffb18cc936b53cfa3cdb1300607d83` |
| `iqcdnet-weights.zip` | `9a18ab091b01f5419eeac6601ff988acb172aae5ceba61ab0c3466ed4d6cf881` |

## Stage map

Run `python paper/run.py STAGE --device cuda --workers 4 --jobs 1`, substituting one stage name at a time. `all` runs these stages in order. `--workers` controls supported CPU worker pools. `--jobs` sets concurrent IQCDNet seed fits on one device. Start with one trainer. The fine-SNR stage requires CUDA. Allow substantial local storage for intermediate HDF5 files and paired waveform caches. For example, each uncompressed 77,000-frame I/Q tensor alone occupies about 4.7 GiB. Set `IQ28_TMPDIR` to a writable local scratch directory if the shared memory space is small.

| Stage in order | Experiment and output |
|---|---|
| `theory` | Orbit geometry and Fresnel waveform checks for Figs. 1 and 4 |
| `grid3` | Fit the five classifiers used to screen grids |
| `screen` | Evaluate all seven grids and Oracle compensation on identical validation frames for Table II |
| `default` | Check the selection and refit the five Grid 4 models |
| `main` | Run the main receiver and compare frame IDs and predictions with the archive |
| `holdout` | Generate independent grid tests and paired confidence bounds |
| `features` | Prepare pilot estimates, compensated I/Q, feature caches and carrier protocol |
| `phase` | Compute exact and bounded peak errors, paired losses and injected-error tolerance for Fig. 5 |
| `frontends` | Compare four estimators with fixed classifiers for Table III. FrFT uses 26 angles and 1024 outputs |
| `carrier` | Build four compensation modes and plot main test frame 27409 for Fig. 8 |
| `ablation`, `iq_only` | Fit and evaluate the CD, fusion and I/Q variants for Table IV |
| `length`, `fine` | Train at four lengths and test at 1 dB intervals from −4 through 5 dB for Fig. 6 |
| `spacing` | Train separately at six pilot spacings and evaluate paired frames for Fig. 7 |
| `independent` | Per-class accuracy on 1,000 frames per class and SNR for Fig. 9 |
| `fir`, `confirm`, `fir_cpu` | Train six descriptors under flat fading, test transfer to three channels and measure extraction latency for Table V |
| `channel` | Compare unequalized and pilot-assisted FIR receivers for Fig. 11 |
| `elevation` | Hold out one maximum elevation per fold for Fig. 12 |
| `baselines`, `dcs`, `timing` | Train seven comparison models and measure single-thread CPU latency for Fig. 10 and Table VI |
| `report` | Collect fresh results and render plots under `outputs/paper/rerun/` |

The default receiver uses 28 features. A 48-column cache supports all six ablations. [The layout](../paper/layout.py) records the exact feature order. The extraction timing runs each descriptor directly. Table I describes the fixed protocol and is exported as JSON. Figs. 2 and 3 are supplied diagrams. Plotting code regenerates numerical panels and may differ from the final manuscript in layout.

## Training and grid selection

Training uses two acquisition paths to match the original experiments. The Grid 3 fit uses the batched pilot estimator from script 06 with 64 frames per batch. It reads the float32 estimates back from `grid3/training_pilot.h5` in raw frame order. The seven-grid validation and Grid 4 refit use the direct FFT search. Rounding the direct estimates to float32 can give different features from those computed by the batched estimator.

Each new fit records the grid, device, estimator, split sizes and a SHA-256 digest of the ordered training and validation inputs in `training_inputs.json`. The Grid 3 input digest in the paper environment is `20f020e30b52a1b637616beec7c24ff1ef2f1a5c0feb333f364b961f0920736d`. This check covers the training inputs. GPU training can still produce different validation predictions.

Inspect `outputs/results/grid4/screen/table_ii.csv` for per-SNR losses, cost and the selected grid. If the new fit selects another grid, the default stage stops to preserve that result. The remaining experiments implement the published Grid 4 receiver. To reproduce the archived selection, run `replay` or evaluate the saved Grid 3 models in a separate checkout.

## Reading the outputs

- `replay` produces `outputs/paper/reference/` independently of local training. It recalculates Table II from validation predictions, the independent bounds from paired predictions and archived bootstrap counts, Table V from per-channel seed summaries and measured extraction times, and Table VI from predictions, timing records and model metadata. Tables III and IV use the archived summaries. Fig. 10 is aggregated from the eight prediction files. Other numerical plots use archived observations or summaries and the geometry calculation.
- `report` expects all preceding stages. Intermediate products are under `outputs/results/grid4/` and the paths used by the supporting scripts in `data/` and `outputs/`. For an interrupted run, check the last stage and run the remaining stages individually. Only some training and generation stages support resuming. `features` regenerates its caches. Keep archived and newly trained checkpoints in separate checkouts.
- A grid qualifies when the mean paired accuracy loss against Oracle compensation is at most 2 percentage points at **each** design SNR. Selection minimizes estimated FFT work among qualifying grids. Cost percentages are relative to Grid 3. Phase calibration is a sensitivity analysis. It does not enter the selection rule.
- All five seeds (41, 73, 107, 149 and 211) receive equal weight. Reported SD uses the sample denominator. For Table V, first average the three multipath accuracies within each seed. Table VI adds the median front-end time to the median network time. Timings depend on hardware and load.
- For the independent test, each bootstrap replicate resamples paired frames within class and SNR, keeping the five predictions together. The simultaneous upper bounds use 20,000 replicates and Bonferroni correction over 11 SNRs. The 1.49 pp maximum applies only to the five design SNRs. The main test in Fig. 5(b) is a different sample.

## Numerical reproducibility

The original server used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.13.0+cu129, h5py 3.16.0 and pandas 3.1.2. The reported hardware included an RTX 5090 D v2 and an AMD Ryzen Threadripper 7960X. Use the source and assets with the same revision. Do not mix earlier caches or legacy configuration files into this experiment.

Local evaluation with the saved models reproduced 89.7714% on 7,700 frames. Two of the 38,500 CPU decisions differed from the archived GPU run at seed 107, on frames 26469 and 26753. The two differences canceled in aggregate accuracy. `main` reports differences by seed. A different implementation of multinomial sampling can also change the last digits of freshly drawn bootstrap bounds. Archived replicate counts are used only by `replay`. New training, timings and floating-point results may vary.
