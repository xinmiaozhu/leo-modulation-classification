"""Paired data streams matching script 03, with separate long-delay test seed."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd

from src.signal.signal_generator import LEOSignalGenerator, SignalSpec
from src.signal.pilot_fir import MODS, compensate, equalize, crossfit, descriptor


def digest(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def sample(cfg, split, label, level, rep):
    long = split == "long"
    key = [cfg["long_seed" if long else "data_seed"],
           {"train":1, "val":2, "static":3, "long":3}[split], label, level, rep]
    streams = np.random.SeedSequence(key).spawn(4)
    rng, symbols, channel, noise = map(np.random.default_rng, streams)
    gains = np.asarray(cfg["power_db"])
    gains = gains - 10 * np.log10(sum(10 ** (gains / 10)))
    spec = SignalSpec(**cfg["signal"], modulation=MODS[label], snr_db=cfg["snr"][level],
                      mu_hz_per_s=rng.uniform(*cfg["mu"]), fd0_hz=rng.uniform(*cfg["cfo"]),
                      fractional_timing_offset_samples=rng.uniform(*cfg["timing"]),
                      multipath_delays=tuple(cfg["long" if long else "static"]),
                      multipath_gains_db=tuple(gains), multipath_doppler_hz=(0,0,0))
    gen = LEOSignalGenerator(modulations=list(MODS), rng=symbols)
    s = gen.generate(spec, channel_rng=channel, noise_rng=noise)
    # Replay the independent AWGN stream at the legacy calibration point.
    replay = np.random.default_rng(streams[3])
    power = s.info["snr_reference_signal_power"]
    measured = s.info["awgn_variance"] * np.mean(replay.standard_normal((2,8192)) ** 2)
    meta = dict(frame_id="_".join(map(str, key)), split=split, label=label,
                snr=spec.snr_db, signal_power=power, noise_power=measured,
                measured_db=10*np.log10(power/measured), raw_hash=digest(s.iq),
                payload_hash=digest(s.symbol_indices), cfo=s.info["fd0_frame_start_hz"],
                rate=spec.mu_hz_per_s, timing=spec.fractional_timing_offset_samples)
    return s, meta


def chunk(job):
    cfg, folder, split, number, keys = job
    path = folder / f"{number:04}.npz"
    if path.exists():
        return
    rows, arrays = [], []
    for key in keys:
        s, meta = sample(cfg, split, *key)
        p, b = s.pilot_indices, s.pilot_symbols
        x, est = compensate(s.iq, p, b)
        y, diag, matrix = equalize(x, p, b)
        residual, failures = crossfit(matrix, b)
        meta.update(diag, fold_failures=failures, x_hash=digest(x), y_hash=digest(y),
                    cfo_hat=est.fd0_hat_hz, rate_hat=est.mu_hat_hz_per_s)
        rows.append(meta)
        arrays.append((x, y, descriptor(x,p,b), descriptor(y,p,b,residual)))
    pd.DataFrame(rows).to_csv(path.with_suffix(".csv"), index=False)
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, ids=np.array([r["frame_id"] for r in rows]),
                 **dict(zip(("x","y","x_cd","y_cd"), map(np.stack, zip(*arrays)))))
    path.with_suffix(".tmp").replace(path)


def check_unique(table):
    for col in ("frame_id","payload_hash","raw_hash"):
        if table[col].duplicated().any():
            raise ValueError(f"Repeated physical frame: {col}")


def prepare(cfg, out, splits, workers):
    jobs = []
    for split in splits:
        folder = out / split
        folder.mkdir(exist_ok=True)
        keys = list(product(range(7),range(len(cfg["snr"])),range(cfg["counts"][split])))
        jobs.extend((cfg, folder, split, i//100, keys[i:i+100]) for i in range(0,len(keys),100))
    todo = [j for j in jobs if not (j[1] / f"{j[3]:04}.npz").exists()]
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, _ in enumerate(pool.map(chunk, todo), 1):
                print(f"Prepared {n}/{len(todo)} chunks", flush=True)
    for split in splits:
        folder = out / split
        df = pd.concat([pd.read_csv(p) for p in sorted(folder.glob("[0-9][0-9][0-9][0-9].csv"))])
        if len(df) != cfg["counts"][split]*7*len(cfg["snr"]):
            raise ValueError("Wrong frame count")
        df.to_csv(folder/"frames.csv", index=False)
        report = df.groupby("snr").agg({"measured_db":"mean","signal_power":"mean",
            "noise_power":"mean","condition":"median","rows":"min","fallback":"mean",
            "fold_failures":"mean"})
        report["fold_failures"] /= 2
        report.to_csv(folder/"diagnostics.csv")
    check_unique(pd.concat([pd.read_csv(p) for p in out.glob("*/frames.csv")]))

