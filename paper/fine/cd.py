from front import D, L, fl, prefix, read, ref
import h5py, json, numpy as np, time
import os
from receiver import Receiver, IDX, compensate_full_doppler, to_complex
import multiprocessing as mp
from threadpoolctl import threadpool_limits

threadpool_limits(1)
with h5py.File(fl.paths(8192)["symbol"]) as h:
    cfg = json.loads(h.attrs["config_json"])
rx = Receiver(fl.module("29_validate_feature_degradation.py"), cfg)
from descriptors import evm14, mixture


def vector(z, ix, ps):
    matched = np.convolve(z, rx.taps, mode="same")
    best = np.inf
    for k in cfg["timing_phases"]:
        g, e, c = rx.sym._estimate_gain_and_pilot_evm(matched, ix, ps, k, 8)
        if c > 0 and e < best:
            gain, best, t = g, e, k
    noise, _ = rx.sym._estimate_crossfit_pilot_evm(matched, ix, ps, t, 8)
    x = rx.sym._extract_equalized_symbols(
        matched, gain, t, 8, ix, cfg["symbol_trim"], cfg["max_symbols"]
    )
    x = rx.sym._prepare_symbols(x, True, True)
    assert x.size >= 32
    scores, angles = rx.sym._score_evm_all_candidates(
        x, fl.MODULATIONS, rx.const, rx.grid
    )
    return np.concatenate(
        [evm14(scores), mixture(rx, x, angles, noise if np.isfinite(noise) else best)]
    )


def cd(r, z):
    return np.stack(
        [
            vector(
                compensate_full_doppler(
                    to_complex(x),
                    sample_rate_hz=200000.0,
                    fd0_hat_hz=float(f),
                    mu_hat_hz_per_s=float(m),
                    centered=False,
                ),
                pi,
                ps,
            )
            for x, pi, ps, (m, f) in zip(*r, z)
        ]
    )


est = [np.load(D / f"pilot{n}.npy", mmap_mode="r") for n in L]


def job(i):
    r = read(i)
    res = np.stack([cd(prefix(r, n), h[i]) for n, h in zip(L, est)])
    assert res.shape == (4, 100, 28) and np.isfinite(res).all()
    return i, res


if __name__ == "__main__":
    for n in L:
        q = fl.paths(n)
        r, ids = ref(n)
        with h5py.File(q["pilot"]) as h, h5py.File(q["symbol"]) as g:
            vec = cd(r, np.stack([h["pilot_mu_hat"][ids], h["pilot_fd0_hat"][ids]], 1))
            expected = g["evm_features"][ids][:, IDX]
            print("descriptor check", n, np.max(abs(vec - expected)))
            np.testing.assert_allclose(vec, expected, rtol=1.0e-6, atol=1.0e-6)
    assert (D / "pilot16384.npy").exists()
    start = time.time()
    data = np.empty((700, 4, 100, 28), "f")
    with mp.get_context("spawn").Pool(int(os.environ.get("IQCD_WORKERS", 4))) as pool:
        for j, (i, vec) in enumerate(pool.imap_unordered(job, range(700)), 1):
            data[i] = vec
            if j % 50 == 0 or j == 1:
                print(j, round(time.time() - start, 1))
    np.save(D / "cd.npy", data)
    (D / "cd.done").touch()
