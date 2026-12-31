"""Width-specific online computation. No offline descriptor slicing in timing."""

import numpy as np
from layout import E, M, R
from core import valid as need
from receiver import evm14
import protocol as p


def mixture(rx, x, angles, noise):
    scale = max(float(noise), 1e-8)
    scores = []
    for name, angle in zip(p.CLASSES, angles):
        z = np.asarray(x, np.complex128) * np.exp(-1j * float(angle))
        d = np.abs(z[:, None] - rx.const[name][None, :]) ** 2
        u = -d / scale
        peak = u.max(axis=1)
        loglik = peak + np.log(np.mean(np.exp(u - peak[:, None]), axis=1) + 1e-300)
        scores.append(float(-scale * np.mean(loglik)))
    return evm14(np.asarray(scores, dtype=np.float64))


def ring(rx, x, angles):
    def one(name):
        return rx.sym._apsk_ring_metrics(
            x, rx.const[name], float(angles[p.CLASSES.index(name)])
        )

    a, b, c, d = one("16APSK")
    e, f, g, h = one("32APSK")
    # Under exact_mixture the two legacy penalty multipliers are exactly zero.
    w = float(rx.cfg["apsk_phase_weight"])
    u = float(rx.cfg["apsk_occupancy_weight"])
    v = a + w * b + u * d
    z = e + w * f + u * h
    return np.asarray(
        [a, b, c, e, f, g, a - e, b - f, g - c, d, h, d - h, v, z, v - z], np.float32
    )


def vector(rx, dim, z, ix, pilots):
    matched = np.convolve(z, rx.taps, mode="same")
    gain, noise, _ = rx.sym._estimate_gain_and_pilot_evm(
        matched, ix, pilots, timing=0, sps=8
    )
    x = rx.sym._extract_equalized_symbols(
        matched,
        gain,
        0,
        8,
        ix,
        symbol_trim=rx.cfg["symbol_trim"],
        max_symbols=rx.cfg["max_symbols"],
    )
    need(x.size >= 32, "Insufficient payload")
    x = rx.sym._prepare_symbols(x, center=True, power_normalize=True)
    scores, angles = rx.sym._score_evm_all_candidates(x, p.CLASSES, rx.const, rx.grid)
    basic = evm14(scores)
    if dim == 14:
        return basic
    if dim in (28, 33, 43, 48):
        cross, _ = rx.sym._estimate_crossfit_pilot_evm(
            matched, ix, pilots, timing=0, sps=8
        )
        if np.isfinite(cross):
            noise = cross
        mix = mixture(rx, x, angles, noise)
        if dim == 28:
            return np.concatenate((basic, mix))
    if dim == 33:
        amp = np.abs(x)
        stats = np.asarray(
            [
                noise if np.isfinite(noise) else 0.0,
                amp.mean(),
                amp.std(),
                np.quantile(amp, 0.25),
                np.quantile(amp, 0.75),
            ],
            np.float32,
        )
        return np.concatenate((basic, mix, stats))
    rings = ring(rx, x, angles)
    if dim == 29:
        return np.concatenate((basic, rings))
    if dim == 43:
        return np.concatenate((basic, mix, rings))
    need(dim == 48, dim)
    amp = np.abs(x)
    full = np.empty(48, np.float32)
    full[E] = basic
    full[M] = mix
    full[R] = rings
    full[19:24] = [
        noise if np.isfinite(noise) else 0.0,
        amp.mean(),
        amp.std(),
        np.quantile(amp, 0.25),
        np.quantile(amp, 0.75),
    ]
    return full
