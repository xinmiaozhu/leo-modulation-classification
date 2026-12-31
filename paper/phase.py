#!/usr/bin/env python3
"""Frozen Protocol-B IQCDNet: paired Oracle, signed errors, and independent H_phi calibration."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import h5py
import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
BASE = "leo_7mods_joint_practical"
CAL_SNR = (-7, -4, -1, 2, 5)
CLASSES = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "16APSK", "32APSK")
DURATION = 8192 / 200000
FEATURES = Path("data/features/dcft_acquisition")
PILOT = FEATURES / "protocol_b_pilot.h5"
SYMBOL = FEATURES / "protocol_b_symbol_exact.h5"
DEFAULT_CK = Path("outputs/checkpoints/dcft_acquisition/protocol_b/proposed")
DT = 1 / 200000


def peak(a, b):
    """Exact continuous peak of |a*u+b*u**2| on [0,1], including b=0."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    u = np.clip(np.divide(-a, 2 * b, out=np.zeros_like(a), where=b != 0), 0, 1)
    return np.maximum(np.abs(a + b), np.abs(u * (a + b * u)))


def directions(levels):
    """Normalize each ray by H, not by |a|+|b|. Keep both global signs."""
    yield 0.0, "zero", 0.0, 0.0
    for h in levels[1:]:
        for j in range(5):
            for sf, sm in product((-1, 1) if j else (0,), (-1, 1) if j < 4 else (0,)):
                a, b = sf * j / 4, sm * (4 - j) / 4
                scale = h / float(peak(a, b))
                yield h, f"j{j}_f{sf:+d}_m{sm:+d}", a * scale, b * scale


def diagnostics(data, ef, em, mean_t):
    a, b = 2 * np.pi * DURATION * ef, np.pi * DURATION**2 * em
    upper = np.abs(a) + np.abs(b)
    h = peak(a, b)
    if not (np.isfinite(h).all() and np.all(h <= upper + 1e-10)):
        raise ValueError("Nonfinite or inconsistent residual phase")
    return data.assign(
        e_f_hz=ef,
        e_mu_hz_s=em,
        tbar_s=mean_t,
        e_nu_hz=ef + mean_t * em,
        opposite=(ef * em < 0),
        B_rad=upper,
        H_rad=h,
        endpoint_rad=np.abs(a + b),
        reduction_pct=100
        * np.divide(upper - h, upper, out=np.full_like(h, np.nan), where=upper > 0),
    )


def corr(x, y):
    return np.corrcoef(x, y)[0, 1] if np.std(x) and np.std(y) else np.nan


def phase_summary(d):
    f, m, nu = d.e_f_hz, d.e_mu_hz_s, d.e_nu_hz
    cov = np.cov(f, m)[0, 1]
    rhs = np.cov(nu, m)[0, 1] - np.cov(d.tbar_s * m, m)[0, 1]
    if not np.isclose(cov, rhs, atol=1e-8):
        raise ValueError("Centered frequency covariance identity failed")
    out = dict(
        n=len(d),
        pearson_f_mu=corr(f, m),
        pearson_nu_mu=corr(nu, m),
        spearman_f_mu=corr(f.rank(), m.rank()),
        cov_f_mu=cov,
        cov_rhs=rhs,
        opposite_pct=100 * d.opposite.mean(),
        zero_product_n=int((f * m == 0).sum()),
        median_reduction_pct=d.reduction_pct.median(),
    )
    for k in ("B_rad", "H_rad", "e_f_hz", "e_mu_hz_s"):
        for q in (90, 95):
            out[f"{k}_p{q}"] = np.quantile(np.abs(d[k]), q / 100)
    return out


def resamples(strata, replicates, seed):
    """One weight per frame, shared across methods, checkpoints and injections."""
    rng = np.random.default_rng(seed)
    _, groups = np.unique(strata, return_inverse=True, axis=0)
    indices = [np.flatnonzero(groups == j) for j in np.unique(groups)]
    for start in range(0, replicates, 256):
        size = min(256, replicates - start)
        w = np.empty((size, len(groups)), np.float32)
        for ix in indices:
            w[:, ix] = rng.multinomial(
                len(ix), np.full(len(ix), 1 / len(ix)), size=size
            )
        yield w


def paired_stats(d, diff, args):
    """diff is correct_oracle - correct_dcft, possibly averaged across fixed seeds."""
    strata = d[["snr_db", "label"]].to_numpy()
    boot = (
        np.concatenate([w @ diff for w in resamples(strata, args.reps, args.rng)])
        * 100
        / len(d)
    )
    lo, hi = np.quantile(boot, [0.025, 0.975])
    u = np.quantile(boot, 1 - 0.05 / 11, method="higher")
    # A zero-width empirical interval is not evidence of zero population loss.
    status = (
        "degenerate"
        if lo == hi
        else ("supported" if u <= 100 * args.delta else "inconclusive")
    )
    return dict(
        n=len(d),
        loss_pp=100 * diff.mean(),
        ci95_low_pp=lo,
        ci95_high_pp=hi,
        ucb_bonf11_pp=u if d.snr_db.nunique() == 1 else np.nan,
        within_budget=status if d.snr_db.nunique() == 1 else "overall",
    )


def thresholds(scores, levels, delta):
    """scores[...,0] is the paired zero-error baseline, then 16 directions per H."""
    scores = np.atleast_2d(scores)
    worst = scores[:, 1:].reshape(len(scores), len(levels) - 1, 16).min(axis=-1)
    ok = worst >= scores[:, :1] - delta - 1e-12
    return np.asarray(levels)[np.logical_and.accumulate(ok, axis=1).sum(axis=1)]


def read_frames(cal, smoke):
    suffix = "_calibration" if cal else ""
    name = BASE + suffix
    path = Path(f"data/processed/{name}.h5")
    with np.load(f"data/splits/{name}_splits.npz", allow_pickle=False) as z:
        idx = np.sort(z["test"])
        all_ix = np.concatenate([z[k] for k in ("train", "val", "test")])
    with h5py.File(path, "r") as f:
        if not np.array_equal(np.sort(all_ix), np.arange(len(f["label"]))):
            raise ValueError(f"Overlapping/incomplete splits in {name}")
        snrs = CAL_SNR if cal else tuple(range(-10, 21, 3))
        if (
            tuple(v.decode().upper() for v in f["label_names"][:]) != CLASSES
            or not np.array_equal(idx, np.flatnonzero(f["dataset_split"][:] == b"test"))
            or f["iq"].shape[1:] != (2, 8192)
        ):
            raise ValueError(f"Unexpected Protocol-B labels, split or shape in {name}")
        labels = f["label"][:][idx]
        snr = f["snr_db"][:][idx]
        cells = [idx[(labels == c) & (snr == r)] for c in range(7) for r in snrs]
        if any(len(x) != 100 for x in cells) or len(idx) != len(cells) * 100:
            raise ValueError(f"Expected 100 frames per SNR and class in {name}")
        if smoke:
            idx = np.sort([x[0] for x in cells])
        take = slice(idx[0], idx[-1] + 1) if np.all(np.diff(idx) == 1) else idx
        keys = (
            "label",
            "snr_db",
            "fd0",
            "mu",
            "pilot_indices",
            "pilot_symbols",
            "pilot_sample_indices",
            "fs",
            "T",
            "frame_id",
        )
        raw = {k: f[k][:][idx] for k in keys}
        if not (
            np.all(raw["fs"] == 200000)
            and np.allclose(raw["T"], DURATION)
            and np.all(raw["pilot_indices"] == np.arange(0, 1024, 16))
            and np.array_equal(raw["pilot_sample_indices"], 8 * raw["pilot_indices"])
        ):
            raise ValueError("Unexpected time base or pilot pattern")
        if cal:
            # IDs restart in the independent file. Compare physical draw signatures instead.
            with h5py.File(f"data/processed/{BASE}.h5", "r") as main:
                if set(zip(main["fd0"][:], main["mu"][:])).intersection(
                    zip(f["fd0"][:], f["mu"][:])
                ):
                    raise ValueError("Calibration and main data share (fd0, mu) draws")
        raw["iq"] = f["iq"][take]
    if not np.isfinite(raw["iq"]).all():
        raise ValueError("Nonfinite raw samples")
    d = pd.DataFrame(dict(frame_index=idx, label=raw["label"], snr_db=raw["snr_db"]))
    if not cal:
        with h5py.File(PILOT, "r") as est:
            if est.attrs.get("pilot_estimator_type") != "dcft_acquisition":
                raise ValueError("Expected DCFT estimates")
            for k in (
                "label",
                "snr_db",
                "fd0",
                "frame_id",
                "pilot_indices",
                "pilot_symbols",
                "pilot_sample_indices",
            ):
                if not np.array_equal(raw[k], est[k][:][idx]):
                    raise ValueError(f"DCFT/raw mismatch: {k}")
            if (
                not est["pilot_valid"][:][idx].all()
                or est["pilot_timing"][:][idx].any()
            ):
                raise ValueError("Invalid pilot estimates or nonzero timing")
            raw["fh"] = est["pilot_fd0_hat"][:][idx].astype(float)
            raw["mh"] = est["pilot_mu_hat"][:][idx].astype(float)
        d = diagnostics(
            d,
            raw["fd0"] - raw["fh"],
            raw["mu"] - raw["mh"],
            raw["pilot_sample_indices"].mean(1) * DT,
        )
    return d, raw


def compensated(raw, oracle):
    from src.experiments.carrier_representation import process_waveform

    result = np.empty_like(raw["iq"], dtype=np.float32)
    f, m = ("fd0", "mu") if oracle else ("fh", "mh")
    for i, iq in enumerate(raw["iq"]):
        result[i] = process_waveform(iq, 200000.0, raw[f][i], raw[m][i], "proposed")
    return result[:, 0] + 1j * result[:, 1]


def init_features(config):
    global RX
    from receiver import Receiver
    from src.experiments.frame_length import module

    RX = Receiver(module("29_validate_feature_degradation.py"), config)


def descriptors(batch):
    return np.stack([RX.vector(28, x, i, v) for x, i, v in zip(*batch)])


def predict(frames, raw, seeds, ctx):
    from src.datasets.feature_dataset import _preprocess_iq

    args, models, helper, device, pool = ctx
    batch = args.batch_size
    out = {seed: [] for seed in seeds}
    chunk = max(4, min(32, batch // max(1, args.workers)))
    tasks = (
        (
            frames[i : i + chunk],
            raw["pilot_indices"][i : i + chunk],
            raw["pilot_symbols"][i : i + chunk],
        )
        for i in range(0, len(frames), chunk)
    )
    parts = pool.map(descriptors, tasks) if pool else map(descriptors, tasks)
    # Feature workers never see labels, SNR or carrier truth. Compute once for all seeds.
    desc = np.vstack(list(parts))
    for start in range(0, len(frames), batch):
        sl = slice(start, start + batch)
        iq = np.stack(
            [
                _preprocess_iq(np.stack((x.real, x.imag)), "iq", "zscore")
                for x in frames[sl]
            ]
        )
        for seed in seeds:
            model, mc, stats, _ = models[seed]
            features = helper._standardize_evm(desc[sl], stats)
            out[seed].append(
                helper._predict_fixed_classifier(
                    model, mc, iq, features, device=device, batch_size=batch
                )
            )
    return {seed: np.concatenate(parts) for seed, parts in out.items()}


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, float_format="%.12g")
    tmp.replace(path)


def cached_predictions(folder, key, frames_fn, raw, ctx, tag):
    args, models, *_ = ctx
    pred = {}
    paths = {s: folder / f"{key}_{s}_{tag}_{models[s][3][:16]}.npy" for s in args.seeds}
    for s, path in paths.items():
        if path.exists():
            x = np.load(path, allow_pickle=False)
            if x.shape != (len(raw["label"]),) or not np.isin(x, np.arange(7)).all():
                raise ValueError(f"Bad cache {path}")
            pred[s] = x
    todo = [s for s in args.seeds if s not in pred]
    if todo:
        values = predict(frames_fn(), raw, todo, ctx)
        for s, x in values.items():
            tmp = paths[s].with_suffix(".tmp.npy")
            np.save(tmp, x)
            tmp.replace(paths[s])
            pred[s] = x
    return pred


def groups(df):
    yield from df.groupby("snr_db", sort=True)
    yield "all", df


def paired(d, raw, ctx, out, cache, tag):
    args = ctx[0]
    save(d, out / "phase_frames.csv")
    save(
        pd.DataFrame([dict(snr_db=r, **phase_summary(g)) for r, g in groups(d)]),
        out / "phase_summary.csv",
    )
    preds = {}
    for name in ("dcft", "oracle"):
        print(f"Paired {name}, {len(d)} frames", flush=True)
        preds[name] = cached_predictions(
            cache, name, lambda: compensated(raw, name == "oracle"), raw, ctx, tag
        )
    rows, frames, differences = [], [], []
    for seed in args.seeds:
        a, b = preds["oracle"][seed], preds["dcft"][seed]
        diff = (a == raw["label"]).astype(int) - (b == raw["label"]).astype(int)
        differences.append(diff)
        detail = d.assign(seed=seed, oracle_pred=a, dcft_pred=b, oracle_minus_dcft=diff)
        frames.append(detail)
        for r, g in groups(detail):
            v = g.oracle_minus_dcft.to_numpy()
            rows.append(
                dict(
                    seed=seed,
                    snr_db=r,
                    **paired_stats(g, v, args),
                    oracle_pct=100 * (g.oracle_pred == g.label).mean(),
                    dcft_pct=100 * (g.dcft_pred == g.label).mean(),
                    oracle_only=int((v > 0).sum()),
                    dcft_only=int((v < 0).sum()),
                )
            )
    if len(args.seeds) > 1:
        diff = np.mean(differences, axis=0)
        for r, g in groups(d):
            avg = pd.DataFrame([v for v in rows if v["snr_db"] == r])
            rows.append(
                dict(
                    seed="fixed_mean",
                    snr_db=r,
                    **paired_stats(g, diff[g.index], args),
                    oracle_pct=avg.oracle_pct.mean(),
                    dcft_pct=avg.dcft_pct.mean(),
                )
            )
    save(pd.concat(frames), out / "paired_frames.csv")
    result = pd.DataFrame(rows)
    save(result, out / "paired_summary.csv")
    print(result[result.snr_db == "all"].to_string(index=False), flush=True)


def calibrate(d, raw, ctx, out, cache, tag):
    args = ctx[0]
    levels = [0.0, 0.4, 0.8] if args.smoke else [i / 10 for i in range(13)]
    rays = list(directions(levels))
    meta = pd.DataFrame(rays, columns=["H_rad", "ray", "a", "b"])
    meta["B_rad"] = meta.a.abs() + meta.b.abs()
    meta["e_f_hz"] = meta.a / (2 * np.pi * DURATION)
    meta["e_mu_hz_s"] = meta.b / (np.pi * DURATION**2)
    save(meta, out / "injections.csv")
    base = compensated(raw, True)
    u = np.arange(base.shape[1], dtype=float) / base.shape[1]
    correct = {s: [] for s in args.seeds}
    for k, (h, ray, a, b) in enumerate(rays):

        def injected():
            return base * np.exp(1j * u * (a + b * u)).astype(np.complex64)

        pred = cached_predictions(
            cache, f"h{round(10 * h):02d}_{ray}", injected, raw, ctx, tag
        )
        for seed in args.seeds:
            correct[seed].append(pred[seed] == raw["label"])
        print(f"H calibration {k + 1}/{len(rays)} H={h:g} {ray}", flush=True)
    # One lower percentile per calibration SNR, with a familywise level of 0.05.
    lower_tail = 0.05 / len(CAL_SNR)
    rows, env = [], []
    save(d, out / "calibration_frames.csv")
    for s in args.seeds:
        np.save(out / f"correct_seed_{s}.npy", np.stack(correct[s], axis=1))
    # Average matched models BEFORE selecting the worst signed direction.
    for seed in ("fixed_mean",):
        values = np.mean([np.stack(correct[s], axis=1) for s in args.seeds], axis=0)
        for r, g in d.groupby("snr_db", sort=True):
            matrix = values[g.index].astype(float)
            point = matrix.mean(axis=0)
            limit = thresholds(point, levels, args.delta)[0]
            for j, h in enumerate(levels):
                col = 0 if not j else (j - 1) * 16 + 1
                worst = col if not j else col + np.argmin(point[col : col + 16])
                env.append(
                    dict(
                        seed=seed,
                        snr_db=r,
                        H_rad=h,
                        worst_ray=rays[worst][1],
                        oracle_pct=100 * point[0],
                        worst_pct=100 * point[worst],
                        loss_pp=100 * (point[0] - point[worst]),
                    )
                )
            boot = np.concatenate(
                [
                    thresholds(w @ matrix / len(g), levels, args.delta)
                    for w in resamples(
                        g[["label"]].to_numpy(), args.reps, args.rng + int(r) + 10
                    )
                ]
            )
            rows.append(
                dict(
                    seed=seed,
                    snr_db=r,
                    n=len(g),
                    H_star_rad=limit,
                    right_censored=limit == levels[-1],
                    H_lcb_bonf_rad=np.quantile(boot, lower_tail, method="lower"),
                )
            )
    result = pd.DataFrame(rows)
    save(result, out / "h_thresholds.csv")
    save(pd.DataFrame(env), out / "h_envelope.csv")
    print(result.to_string(index=False), flush=True)
    return result


def fingerprint(raw, idx, cfg, args):
    h = sha256(json.dumps([cfg, args.device, args.batch_size], sort_keys=True).encode())
    for path in [
        Path(__file__),
        ROOT / "paper/receiver.py",
        ROOT / "paper/descriptors.py",
        ROOT / "scripts/09_precompute_symbol_constellation.py",
        ROOT / "scripts/29_validate_feature_degradation.py",
        ROOT / "src/experiments/carrier_representation.py",
        ROOT / "src/datasets/feature_dataset.py",
    ]:
        h.update(path.read_bytes())
    for v in [idx, *raw.values()]:
        h.update(np.ascontiguousarray(v))
    return h.hexdigest()[:20]
