import time, json, h5py
import phase as p
import numpy as np
import pandas as pd
from pathlib import Path
from src.drc_hoc.dcft_estimator import (
    DCFTPilotEstimator,
    DCFTConfig,
    PilotMuEstimatorConfig,
    make_grid,
)

RAW = Path("data/processed") / (p.BASE + ".h5")


def bank(raw):
    cfg = PilotMuEstimatorConfig(
        **json.loads(Path("configs/experiment/iqcdnet.json").read_text())["pilot"]
    )
    est = DCFTPilotEstimator(cfg, DCFTConfig())
    obs = [
        est.pilot._extract_pilot_observations(*args, 0)
        for args in zip(raw["iq"], raw["pilot_indices"], raw["pilot_symbols"])
    ]
    times = np.stack([x[1] for x in obs])
    assert np.allclose(times, times[0]) and np.allclose(
        np.diff(times), np.diff(times[0])[0]
    )
    return cfg, np.stack([x[0] for x in obs]), times[0]


def search(obs, step, nfft, lift=False):
    from scipy.fft import fft

    cfg, z, t = obs
    dt = float(np.median(np.diff(t)))
    center = t.mean()
    mu = make_grid(cfg.mu_min, cfg.mu_max, step)
    nu = np.fft.fftshift(np.fft.fftfreq(nfft, dt))
    f = nu[None, :] - mu[:, None] * center
    if lift:
        assert cfg.fd0_max_hz - cfg.fd0_min_hz < 1 / dt
        f = cfg.fd0_min_hz + np.remainder(f - cfg.fd0_min_hz, 1 / dt)
    valid = (f >= cfg.fd0_min_hz) & (f <= cfg.fd0_max_hz)
    chirp = np.exp(-1j * np.pi * mu[:, None] * (t - center) ** 2)
    out = []
    for start in range(0, len(z), 12):
        X = z[start : start + 12, None, :] * chirp
        S = np.abs(np.fft.fftshift(fft(X, nfft, axis=-1, workers=1), axes=-1))
        S[:, ~valid] = -1
        out.append(S.reshape(len(X), -1).argmax(1))
    j, k = np.unravel_index(np.concatenate(out), f.shape)
    fh, mh = f[j, k], mu[j]
    native = DCFTPilotEstimator(
        cfg,
        DCFTConfig(
            coarse_mu_step_hz_per_s=step, fft_size=nfft, unwrap_centered_cfo=lift
        ),
    )
    for i in range(min(5, len(z))):
        m, _, v, *_ = native._chirp_focus(z[i], t)
        assert np.isclose(m, mh[i]) and np.isclose(v, fh[i])
    # Timed independently of the batched implementation. Single frame, search only.
    samples = []
    for i in range(min(77, len(z))):
        start = time.perf_counter()
        native._chirp_focus(z[i], t)
        samples.append((time.perf_counter() - start) * 1e3)
    return (
        fh,
        mh,
        dict(
            step=step,
            nfft=nfft,
            nrate=len(mu),
            fft_work=len(mu) * nfft * np.log2(nfft),
            df=1 / (nfft * dt),
            nyquist=1 / (2 * dt),
            tbar=center,
            search_ms=np.median(samples),
            lift=lift,
        ),
    )


def synthetic(a, spacing):
    from src.signal.signal_generator import LEOSignalGenerator, SignalSpec

    count = 1 if a.smoke else 100
    y = np.repeat(np.arange(7), 11 * count)
    snr = np.tile(np.repeat(np.arange(-10, 21, 3), count), 7)
    d = pd.DataFrame(dict(frame_index=np.arange(len(y)), label=y, snr_db=snr))
    raw = dict(
        iq=np.empty((len(y), 2, 8192), np.float32),
        fd0=np.zeros(len(y)),
        mu=np.zeros(len(y)),
        label=y,
        snr_db=snr,
    )
    # Common random numbers across spacing. Pilot positions actually replace data.
    for i, (c, s) in enumerate(zip(y, snr)):
        rng, payload, channel, noise = [
            np.random.default_rng(k)
            for k in np.random.SeedSequence([a.stamp["holdout_seed"], i]).spawn(4)
        ]
        raw["fd0"][i] = rng.uniform(-500, 500)
        raw["mu"][i] = rng.uniform(-8160, -180)
        g = LEOSignalGenerator(list(p.CLASSES), rng=payload)
        spec = SignalSpec(
            modulation=p.CLASSES[c],
            num_symbols=1024,
            samples_per_symbol=8,
            sample_rate_hz=200000,
            carrier_frequency_hz=30e9,
            fd0_hz=raw["fd0"][i],
            mu_hz_per_s=raw["mu"][i],
            snr_db=float(s),
            target_num_samples=8192,
            channel_type="rician",
            rician_k_db=10.0,
            phase_noise_std_rad=1e-4,
            fractional_timing_offset_samples=rng.uniform(-0.5, 0.5),
            waveform_protocol="legacy",
            pilot_enabled=True,
            pilot_pattern="comb",
            pilot_interval_symbols=spacing,
            pilot_guard_symbols=0,
            pilot_seed=2026,
        )
        sample = g.generate(spec, channel_rng=channel, noise_rng=noise)
        if i == 0:
            for k in ("pilot_indices", "pilot_symbols"):
                raw[k] = np.tile(getattr(sample, k), (len(y), 1))
            assert np.array_equal(raw["pilot_indices"][0], np.arange(0, 1024, spacing))
            if spacing == 16 and not a.smoke:
                with h5py.File(RAW) as h:
                    assert np.allclose(raw["pilot_symbols"][0], h["pilot_symbols"][0])
        raw["iq"][i] = sample.iq
    return d, raw
