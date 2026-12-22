"""Sample-spaced pilot regression after common DCFT acquisition."""
from importlib import import_module

import numpy as np

from src.signal.pulse_shape import rrc_filter
from src.signal.modulation import get_constellation
from src.utils.math_utils import to_complex, complex_to_iq
from src.drc_hoc.compensation import compensate_full_doppler
from src.drc_hoc.dcft_estimator import DCFTPilotEstimator, DCFTConfig
from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig

cd = import_module("scripts.09_precompute_symbol_constellation")
MODS = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "16APSK", "32APSK")
CONST = {m: get_constellation(m).astype(np.complex128) for m in MODS}
RRC = rrc_filter(beta=.35, span=8, sps=8)
OFFSETS = np.arange(-4, 5)
DCFT = DCFTPilotEstimator(PilotMuEstimatorConfig(
    fd0_min_hz=-550, fd0_max_hz=550, pilot_weighting="coherent"),
    DCFTConfig(coarse_mu_step_hz_per_s=160, fft_size=2048))


def compensate(iq, positions, pilots):
    est = DCFT.estimate(iq, positions, pilots).estimate
    x = compensate_full_doppler(to_complex(iq), 200000, est.fd0_hat_hz,
                                est.mu_hat_hz_per_s, centered=False)
    return complex_to_iq(x), est


def fir(x, w):
    h = len(w) // 2
    return np.convolve(x, w, "full")[h:h + len(x)]


def design(x, positions):
    r = np.convolve(x, RRC, "same")
    n = 8 * np.asarray(positions)
    guard = len(RRC) // 2 + OFFSETS[-1]
    valid = (n >= guard) & (n < len(x) - guard)
    return r[n[valid, None] - OFFSETS], valid


def fit(X, b):
    k = X.shape[1]
    unit = np.eye(k, dtype=complex)[k // 2]
    if len(b) < k or not np.isfinite(X).all() or not np.isfinite(b).all():
        return unit, np.inf, True
    gram = X.conj().T @ X
    gram += np.eye(k) * max(.01 * gram.trace().real / k, 1e-12)
    try:
        condition = np.linalg.cond(gram)
        w = np.linalg.solve(gram, X.conj().T @ b)
        if np.isfinite(w).all() and np.isfinite(condition):
            return w, condition, False
    except np.linalg.LinAlgError:
        pass
    return unit, np.inf, True


def equalize(iq, positions, pilots):
    x = to_complex(iq)
    X, valid = design(x, positions)
    w, condition, failed = fit(X, pilots[valid])
    return complex_to_iq(fir(x, w)), dict(rows=int(valid.sum()), condition=condition,
                                         fallback=int(failed)), (X, valid)


def held_predictions(X, targets, held):
    # Nominal pilot phase is fixed, never selected from held-out targets.
    b = targets[~held]
    train = X[~held]
    w, _, failed = fit(train, b)
    gain = np.vdot(b, train @ w) / (np.vdot(b, b).real + 1e-12)
    if not np.isfinite(gain) or abs(gain) < 1e-12:
        gain = 1.
        failed = True
    return (X[held] @ w) / gain, failed


def crossfit(matrix, pilots):
    X, valid = matrix
    targets = pilots[valid].astype(complex)
    parity = np.flatnonzero(valid) % 2
    errors, failures = [], 0
    for j in (0, 1):
        held = parity == j
        pred, failed = held_predictions(X, targets, held)
        failures += int(failed)
        errors.extend(abs(pred - targets[held]) ** 2)
    return float(np.mean(errors)), failures


def descriptor(iq, positions, pilots, residual=None):
    r = np.convolve(to_complex(iq), RRC, "same")
    gains = [cd._estimate_gain_and_pilot_evm(r, positions, pilots, t, 8) for t in range(8)]
    t = min(range(8), key=lambda i: gains[i][1])
    if residual is None:
        residual, _ = cd._estimate_crossfit_pilot_evm(r, positions, pilots, t, 8)
        if not np.isfinite(residual):
            residual = gains[t][1]
    z = cd._extract_equalized_symbols(r, gains[t][0], t, 8, positions, 8, 0)
    z = cd._prepare_symbols(z, True, True)
    evm, phase = cd._score_evm_all_candidates(z, MODS, CONST, np.array([0.]))
    features, _ = cd._evm_feature_vector(
        evm, MODS, residual, z, CONST, phase, candidate_score_mode="exact_mixture",
        apsk_phase_weight=1., apsk_occupancy_weight=.25)
    if features.shape != (48,) or not np.isfinite(features).all():
        raise ValueError("Invalid CD")
    return features
