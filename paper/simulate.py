"""Build the main and independent calibration datasets from the simulation protocol."""

import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from protocol import BASE, CAL_SNR, CLASSES

SNR = tuple(range(-10, 21, 3))


def generate_dataset(calibration, root=Path("data")):
    name = BASE + ("_calibration" if calibration else "")
    output = root / "processed" / (name + ".h5")
    splits = root / "splits" / (name + "_splits.npz")
    snrs = CAL_SNR if calibration else SNR
    seed = 424242 if calibration else 4201
    counts = (0, 0, 100) if calibration else (200, 100, 100)
    if not output.exists() and not splits.exists():
        options = (
            ["--test-only", "--samples-per-mod-snr", 100]
            if calibration
            else [
                "--train-samples-per-mod-snr",
                counts[0],
                "--val-samples-per-mod-snr",
                counts[1],
                "--test-samples-per-mod-snr",
                counts[2],
            ]
        )
        cmd = [
            sys.executable,
            "-B",
            "scripts/03_generate_snr_balanced_eval_dataset.py",
            "--output",
            output,
            "--splits-output",
            splits,
            "--seed",
            seed,
            "--modulations",
            *CLASSES,
            "--snr-db",
            *snrs,
            *options,
            "--fd0-min-hz",
            -500,
            "--fd0-max-hz",
            500,
            "--fractional-timing-min-samples",
            -0.5,
            "--fractional-timing-max-samples",
            0.5,
            "--channel-type",
            "rician",
            "--rician-k-db",
            10,
            "--phase-noise-std-rad",
            0.0001,
            "--phase-noise-mode",
            "random_walk",
            "--pilot-seed",
            2026,
            "--waveform-protocol",
            "legacy",
        ]
        subprocess.run(list(map(str, cmd)), check=True)
    if not (output.is_file() and splits.is_file()):
        raise FileNotFoundError(f"Incomplete dataset. Check {output} and {splits}.")
    with h5py.File(output, "r") as h, np.load(splits, allow_pickle=False) as z:
        n = sum(counts) * len(CLASSES) * len(snrs)
        meta = json.loads(h["meta/summary_json"][()])
        if (
            h["iq"].shape != (n, 2, 8192)
            or tuple(h["label_names"].asstr()[:]) != CLASSES
            or meta["dataset_type"] != "snr_balanced_split"
            or meta.get("generation_args", {}).get("seed", seed) != seed
            or tuple(meta["snr_db"]) != tuple(snrs)
        ):
            raise ValueError(f"Unexpected simulation inputs in {output}")
        start = 0
        for key, count in zip(("train", "val", "test"), counts):
            stop = start + count * len(CLASSES) * len(snrs)
            indices = np.arange(start, stop)
            np.testing.assert_array_equal(np.sort(z[key]), indices)
            np.testing.assert_array_equal(
                np.flatnonzero(h["dataset_split"][:] == key.encode()), indices
            )
            np.testing.assert_array_equal(
                h["label"][start:stop],
                np.repeat(np.arange(len(CLASSES)), count * len(snrs)),
            )
            np.testing.assert_array_equal(
                h["snr_db"][start:stop], np.tile(np.repeat(snrs, count), len(CLASSES))
            )
            start = stop
        print(f"Verified {n} frames in {output}")
        return set(zip(h["fd0"][:], h["mu"][:]))


def generate(root=Path("data")):
    main = generate_dataset(False, root)
    calibration = generate_dataset(True, root)
    if main.intersection(calibration):
        raise ValueError("Main and calibration datasets share carrier draws")
