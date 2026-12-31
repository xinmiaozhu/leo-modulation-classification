"""Fig. 7: spacing-specific IQCDNet training and matched CRN tests. Run from project root."""

from pathlib import Path
import os, sys

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[k] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(Path.cwd())]
os.environ.setdefault("TQDM_DISABLE", "1")
import gridtools as r
import numpy as np
import pandas as pd
from src.signal.signal_generator import LEOSignalGenerator, SignalSpec


p = r.p
SEEDS = [41, 73, 107, 149, 211]
COLS = list(map(str, SEEDS))
SNR = np.arange(-10, 21, 3)
SP = [16, 8, 12, 20, 24, 32]
MASTER = 704202612
N = 1000
CHUNK = 128
FIT_MASTER = 704202613


def check(ok, text):
    if not ok:
        raise ValueError(text)


def streams(label, rep, j):
    # No spacing in any key. Only AWGN depends on the SNR index.
    return tuple(np.random.default_rng([MASTER, label, rep, k]) for k in range(3)) + (
        np.random.default_rng([MASTER, label, rep, 3, j]),
    )


def design(n):
    i = np.arange(7 * n * len(SNR))
    return pd.DataFrame(
        dict(
            frame_index=i,
            label=i // (n * 11),
            replicate=i // 11 % n,
            snr_db=SNR[i % 11],
            scene_id=i // 11,
        )
    )


def generate(d, sp, split="test"):
    raw = dict(
        iq=np.empty((len(d), 2, 8192), np.float32),
        fd0=np.empty(len(d)),
        mu=np.empty(len(d)),
        timing=np.empty(len(d)),
        label=d.label.to_numpy(),
        snr_db=d.snr_db.to_numpy(),
    )
    for i, row in enumerate(d.itertuples(index=False)):
        idx, c, s = row.frame_index, row.label, row.snr_db
        if split == "test":
            rng, pay, channel, noise = streams(c, row.replicate, idx % 11)
            f, rate, tau = (
                rng.uniform(-500, 500),
                rng.uniform(-8160, -180),
                rng.uniform(-0.5, 0.5),
            )
        else:
            # Same parent frame and independent stream roles across all new spacings.
            pay, channel, noise = (
                np.random.default_rng(
                    [FIT_MASTER, 1 if split == "train" else 2, idx, k]
                )
                for k in range(3)
            )
            f, rate, tau = row.fd0, row.mu, row.timing
        raw["fd0"][i], raw["mu"][i], raw["timing"][i] = f, rate, tau
        spec = SignalSpec(
            modulation=p.CLASSES[c],
            num_symbols=1024,
            samples_per_symbol=8,
            sample_rate_hz=200000,
            carrier_frequency_hz=30e9,
            fd0_hz=f,
            mu_hz_per_s=rate,
            snr_db=float(s),
            target_num_samples=8192,
            channel_type="rician",
            rician_k_db=10.0,
            phase_noise_std_rad=1e-4,
            fractional_timing_offset_samples=tau,
            waveform_protocol="legacy",
            pilot_enabled=True,
            pilot_pattern="comb",
            pilot_interval_symbols=sp,
            pilot_guard_symbols=0,
            pilot_seed=2026,
        )
        x = LEOSignalGenerator(list(p.CLASSES), rng=pay).generate(
            spec, channel_rng=channel, noise_rng=noise
        )
        if i == 0:
            for key in ("pilot_indices", "pilot_symbols"):
                raw[key] = np.tile(getattr(x, key), (len(d), 1))
            check(np.array_equal(x.pilot_indices, np.arange(0, 1024, sp)), "Wrong comb")
            if sp == 16:
                with r.h5py.File(r.RAW) as f0:
                    check(
                        np.allclose(x.pilot_symbols, f0["pilot_symbols"][0]),
                        "Wrong pilots",
                    )
        raw["iq"][i] = x.iq
    return raw


def original_folds(smoke):
    out = {}
    with (
        r.h5py.File(r.RAW, "r") as src,
        np.load("data/splits/" + p.BASE + "_splits.npz") as ids,
    ):
        check(
            tuple(src["label_names"].asstr()[:]) == p.CLASSES,
            "Unexpected modulation order",
        )
        check(
            np.array_equal(
                np.sort(np.concatenate([ids[s] for s in ("train", "val", "test")])),
                np.arange(30800),
            ),
            "Invalid or overlapping original splits",
        )
        for name, n in (("train", 200), ("val", 100)):
            idx = np.sort(ids[name])
            check(
                np.array_equal(
                    idx, np.flatnonzero(src["dataset_split"][:] == name.encode())
                ),
                "Split mismatch",
            )
            d = pd.DataFrame(
                dict(
                    frame_index=idx,
                    label=src["label"][:][idx],
                    snr_db=src["snr_db"][:][idx],
                    fd0=src["fd0"][:][idx],
                    mu=src["mu"][:][idx],
                    timing=src["fractional_timing_offset_samples"][:][idx],
                )
            )
            counts = d.groupby(["label", "snr_db"]).size()
            check(
                len(counts) == 77
                and counts.eq(n).all()
                and np.array_equal(np.sort(d.snr_db.unique()), SNR),
                "Unbalanced " + name,
            )
            out[name] = (
                d.groupby("label")
                .head(2 if name == "train" else 1)
                .reset_index(drop=True)
                if smoke
                else d
            )
    return out
