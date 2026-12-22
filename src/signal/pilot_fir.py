"""Sample-spaced pilot FIR equalization of carrier-compensated I/Q."""
import numpy as np

from src.signal.pulse_shape import rrc_filter
from src.utils.math_utils import complex_to_iq, to_complex

RRC = rrc_filter(beta=.35, span=8, sps=8)
OFFSETS = np.arange(-4, 5)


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
