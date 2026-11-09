"""Shared trajectory split, input and frozen-checkpoint verification utilities.

The retired continuous-SNR evaluation and plotting pipeline has been removed.
These helpers support the independent fixed-SNR campaign and split validation.
"""
from __future__ import annotations

import ast
import hashlib
import itertools
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ANGLES = (20, 30, 45, 60, 75, 90)
SEEDS = (41, 73, 107, 149, 211)
RAW = ROOT / "data/processed/pass_holdout/leo_orbital_pass_snr_balanced.h5"
IQ = ROOT / "data/features/pass_holdout/leo_orbital_pass_snr_balanced_iqcomp.h5"
CD = ROOT / "data/features/pass_holdout/leo_orbital_pass_snr_balanced_symbol_exact.h5"
PILOT = ROOT / "data/features/pass_holdout/leo_orbital_pass_snr_balanced_pilot_mu.h5"
EDGES = np.arange(-10, 21, 5)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def paths(smoke=False):
    name = "leave_one_elevation_out" + ("_smoke" if smoke else "")
    return (ROOT / "outputs/results" / name, ROOT / "outputs/checkpoints" / name)


def metadata():
    with h5py.File(RAW, "r") as f:
        return {key: f[key][:] for key in
                ("label", "snr_db", "track_id", "frame_id", "maximum_elevation_deg")}


def audit_split(groups, meta, held_angle, require_all=True):
    """Reject frame leakage, partial passes, and target-angle exposure."""
    for name, ids in groups.items():
        if not len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Empty or duplicated split {name}")
        if ids.min() < 0 or ids.max() >= len(meta["label"]):
            raise ValueError("Out-of-bounds indices")
        for tid in np.unique(meta["track_id"][ids]):
            expected = np.flatnonzero(meta["track_id"] == tid)
            if not np.array_equal(np.intersect1d(ids, expected), expected):
                raise ValueError(f"Partial pass {tid} in {name}")
        is_held = meta["maximum_elevation_deg"][ids] == held_angle
        if (name == "test" and not is_held.all()) or (name != "test" and is_held.any()):
            raise ValueError(f"Held-angle leakage in {name}")
    for a, b in itertools.combinations(groups, 2):
        if np.intersect1d(meta["track_id"][groups[a]], meta["track_id"][groups[b]]).size:
            raise ValueError(f"Shared passes between {a} and {b}")
    if require_all and len(np.unique(np.concatenate(list(groups.values())))) != len(meta["label"]):
        raise ValueError("Incomplete partition")
    return {name: dict(frames=len(ids), passes=len(np.unique(meta["track_id"][ids])),
                elevations=np.unique(meta["maximum_elevation_deg"][ids]).tolist(),
                class_counts=np.bincount(meta["label"][ids], minlength=7).tolist(),
                snr_bin_counts=np.histogram(meta["snr_db"][ids], bins=EDGES)[0].tolist())
            for name, ids in groups.items()}


def make_fold(base, meta, angle, smoke=False):
    eligible = meta["maximum_elevation_deg"] != angle
    groups = {name: np.sort(base[name][eligible[base[name]]])
              for name in ("train", "val", "calibration")}
    groups["seen_test"] = np.sort(base["test"][eligible[base["test"]]])
    groups["test"] = np.flatnonzero(~eligible)
    if smoke:
        # One full pass per class in each role tests the entire I/O pipeline.
        for name, ids in groups.items():
            selected = []
            for label in range(7):
                tracks = np.unique(meta["track_id"][ids[meta["label"][ids] == label]])
                selected.extend(ids[meta["track_id"][ids] == tracks[0]])
            groups[name] = np.sort(np.asarray(selected, dtype=np.int64))
    audit_split(groups, meta, angle, require_all=not smoke)
    return groups


def audit_inputs():
    """Check cached sample alignment and frame-local coherent compensation."""
    meta = metadata()
    with h5py.File(RAW) as raw, h5py.File(IQ) as iq, h5py.File(CD) as cd, h5py.File(PILOT) as pilot:
        build = ast.literal_eval(raw["meta/summary_json"][()].decode())["build_config"]
        front = json.loads(pilot.attrs["pilot_mu_config_json"])
        descriptor = json.loads(cd.attrs["config_json"])
        assert build["channel_type"] == "awgn" and build["target_num_samples"] == 8192
        assert np.all(raw["fd0"][:] == 0) and np.all(raw["timing_offset_samples"][:] == 0)
        assert front["pilot_weighting"] == "coherent" and front["fd0_min_hz"] == front["fd0_max_hz"] == 0
        assert descriptor["snr_source"] == "pilot_evm" and descriptor["fd0_key"] is None
        assert descriptor["pilot_evm_estimator"] == "two_fold_crossfit_gain_residual"
        assert cd["evm_features"].shape == (len(meta["label"]), 48)
        assert np.isfinite(cd["evm_features"][:]).all() and cd["symbol_valid"][:].all()
        for file in (iq, cd, pilot):
            for key in ("label", "snr_db", "track_id", "frame_id"):
                np.testing.assert_array_equal(file[key][:], meta[key])
        np.testing.assert_array_equal(iq["mu_hat"][:], pilot["pilot_mu_hat"][:])
        np.testing.assert_array_equal(cd["mu_hat"][:], pilot["pilot_mu_hat"][:])
        # Check every raw frame for exact duplicates before making any folds.
        hashes = []
        for start in range(0, len(meta["label"]), 128):
            hashes.extend(hashlib.sha256(frame.tobytes()).hexdigest()
                          for frame in raw["iq"][start:start+128])
        if len(set(hashes)) != len(hashes):
            raise ValueError("Exact duplicate raw I/Q frames found")
        errors = []
        for angle in ANGLES:
            candidates = np.flatnonzero(meta["maximum_elevation_deg"] == angle)
            for idx in candidates[np.linspace(0, len(candidates)-1, 3, dtype=int)]:
                x = raw["iq"][idx]
                z = x[0].astype(np.float64) + 1j*x[1].astype(np.float64)
                t = np.arange(x.shape[1]) / float(raw["fs"][idx])
                expected = z * np.exp(-1j * np.pi * float(pilot["pilot_mu_hat"][idx]) * t*t)
                cached = iq["iq_comp"][idx]
                error = np.max(np.abs(expected - (cached[0] + 1j*cached[1])))
                if error > 2e-5:
                    raise ValueError(f"Compensation cache mismatch {idx}: {error}")
                errors.append(float(error))
        # Identical class/SNR support across the six held-out angle test sets.
        reference = None
        for angle in ANGLES:
            ids = np.flatnonzero(meta["maximum_elevation_deg"] == angle)
            support = np.array(sorted(zip(meta["label"][ids], meta["snr_db"][ids])))
            if reference is None:
                reference = support
            else:
                np.testing.assert_array_equal(reference, support)
    return dict(dataset_config=build, coherent_frontend=front, descriptor_config=descriptor,
                unique_raw_frames=len(hashes), cache_max_abs_error=max(errors),
                identical_label_snr_support_across_held_angles=True)




def checkpoint_audit(path, split, seed):
    import torch
    from src.datasets.feature_dataset import compute_evm_stats
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    assert cfg["seed"] == seed and Path(cfg["splits"]).resolve() == Path(split).resolve()
    assert cfg["init_checkpoint"] is None and cfg["iq_source"] == "comp" and cfg["iq_normalize"] == "zscore"
    assert cfg["standardize_evm"] and cfg["model_config"]["use_evm_features"]
    assert not cfg["model_config"]["use_hoc_stream"] and not cfg["model_config"]["use_metadata"]
    with np.load(split) as f:
        expected = compute_evm_stats(CD, f["train"])
    for key in ("mean", "std"):
        np.testing.assert_array_equal(cfg["evm_stats"][key], expected[key])
    return dict(checkpoint=str(path), checkpoint_sha256=sha(path), epoch=ckpt["epoch"],
                training_seed=seed, train_only_cd_stats_verified=True,
                train_splits=str(split), train_splits_sha256=sha(split),
                normalization=cfg["evm_stats"])
