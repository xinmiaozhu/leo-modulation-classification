"""Online extraction and batch-one, single-thread paired CPU profiling."""

import numpy as np
import h5py
import protocol as p
from src.experiments.frame_length import module
from src.drc_hoc.compensation import compensate_full_doppler
from src.drc_hoc.dcft_estimator import DCFTConfig, DCFTPilotEstimator
from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig
from src.utils.math_utils import to_complex

IDX = p.IDX


def evm14(e):
    # Seven raw EVM values in the Protocol-B order followed by seven contrasts.
    a, b = map(float, np.sort(e)[:2])
    u, v, x, y = map(float, e[3:7])
    return np.asarray(
        [
            *e,
            a,
            b,
            (b - a) / (abs(b) + 1e-12),
            u - v,
            u / (v + 1e-12),
            x - y,
            x / (y + 1e-12),
        ],
        np.float32,
    )


def norm_stats(st, n):
    cols = IDX if n == 28 else list(range(48))
    return {k: np.asarray(st[k], np.float32).reshape(48)[cols] for k in ("mean", "std")}


class Receiver:
    def __init__(self, h, cfg):
        self.h, self.cfg = h, cfg
        self.sym = h._load_symbol_helpers()
        self.const = {
            m: h.get_constellation(m).astype(np.complex128) for m in p.CLASSES
        }
        self.taps = h.rrc_filter(beta=cfg["rrc_beta"], span=cfg["rrc_span"], sps=8)
        self.grid = np.zeros(1, np.float64)
        self.dcft = DCFTPilotEstimator(
            PilotMuEstimatorConfig(
                sample_rate_hz=200000.0,
                samples_per_symbol=8,
                rrc_beta=0.35,
                rrc_span=8,
                timing_phases=(0,),
                mu_min=-8160.0,
                mu_max=-180.0,
                fd0_min_hz=-550.0,
                fd0_max_hz=550.0,
                pilot_weighting="coherent",
                min_pilots=8,
            ),
            DCFTConfig(coarse_mu_step_hz_per_s=320.0, fft_size=1024),
        )
        if (cfg["rrc_beta"], cfg["rrc_span"], cfg["symbol_trim"]) != (0.35, 8, 8):
            raise ValueError(
                "Expected default Protocol-B matched filter and symbol trim"
            )

    def front(self, raw, ix, pilots):
        q = self.dcft.estimate(raw, ix, pilots).estimate
        return compensate_full_doppler(
            to_complex(raw),
            sample_rate_hz=200000.0,
            fd0_hat_hz=q.fd0_hat_hz,
            mu_hat_hz_per_s=q.mu_hat_hz_per_s,
            centered=False,
        )

    def vector(self, n, z, ix, pilots):
        if n == 48:
            out, valid = self.h._build_evm_features_for_frame(
                z,
                pilot_indices=ix,
                pilot_symbols=pilots,
                symbol_helpers=self.sym,
                taps=self.taps,
                sps=8,
                modulations=p.CLASSES,
                constellations=self.const,
                config=self.cfg,
            )
            if not valid:
                raise ValueError("Invalid payload")
            return out
        if n != 28:
            raise ValueError(n)
        from descriptors import vector

        return vector(self, 28, z, ix, pilots)

    def check(self, z, ix, pilots):
        x = self.vector(28, z, ix, pilots)
        ref = self.vector(48, z, ix, pilots)[IDX]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite EVM")
        np.testing.assert_array_equal(x, ref)
        return x


def frames(a):
    bench = module("37_benchmark_paper_models.py")
    with h5py.File(p.RAW) as f, np.load("data/splits/" + p.BASE + "_splits.npz") as z:
        indices = bench._stratified_frontend_indices(
            f, 7 if a.smoke else 77, np.random.default_rng(42), z["test"]
        )
        return [
            (
                int(i),
                f["iq"][i].astype(np.float32),
                f["pilot_indices"][i],
                f["pilot_symbols"][i],
            )
            for i in indices
        ]


def check_features(a, rx):
    records = frames(a)
    with h5py.File(p.FEAT) as f, h5py.File(p.SYMBOL) as g:
        errors = []
        for i, raw, ix, pilots in records:
            iq = f["iq_comp"][i].astype(np.float64)
            z = iq[0] + 1j * iq[1]
            ev = rx.check(z, ix, pilots)
            cached = g["evm_features"][i][IDX]
            np.testing.assert_allclose(
                ev,
                cached,
                rtol=3e-4,
                atol=5e-6,
                err_msg=f"Cache and online EVM differ at {i}",
            )
            errors.append(float(np.max(abs(ev - cached))))
            rx.check(rx.front(raw, ix, pilots), ix, pilots)
    print(
        f"PASS online EVM28 == full[IDX], {len(records)} frames, max cache error {max(errors):.3g}"
    )
    return records
