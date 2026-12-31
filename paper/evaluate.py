"""Experiments using the frozen Grid 4 models."""

import numpy as np
import pandas as pd
import core as c
import gridtools as g
import phase
import protocol as p
from pipeline import CFG, inputs
from src.experiments import acquisition_paper as ap


def independent_bounds(data, draws=None):
    """Paired stratified bootstrap with a common draw for the five seeds."""
    seed_columns = list(map(str, p.SEEDS))
    y = data.label.to_numpy()
    actual = data[["actual_" + s for s in seed_columns]].to_numpy() == y[:, None]
    oracle = data[["oracle_" + s for s in seed_columns]].to_numpy() == y[:, None]
    if not np.array_equal(
        pd.crosstab(data.label, data.snr).values, np.full((7, 11), 1000)
    ):
        raise ValueError(
            "Expected exactly 1,000 independent test frames per modulation and SNR."
        )
    delta = oracle.sum(1) - actual.sum(1)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    rows = []
    for s in sorted(data.snr.unique()):
        ix = np.flatnonzero(data.snr == s)
        boot = np.zeros(20000)
        for lab in range(7):
            v, n = np.unique(delta[ix[y[ix] == lab]], return_counts=True)
            if len(v) == 1:
                boot += 1000 * v[0]
            elif draws is not None:
                # Exact replicate counts from the paper environment. The multinomial
                # sampler is version-dependent. Match the frame strata before reuse.
                key = f"s{int(s)}c{lab}"
                np.testing.assert_array_equal(draws[key + "freq"], n)
                counts = draws[key]
                assert (
                    counts.shape == (20000, len(v))
                    and (counts.sum(axis=1) == 1000).all()
                )
                boot += counts @ v
            else:
                boot += rng.multinomial(1000, n / 1000, len(boot)) @ v
        boot *= 100 / (len(ix) * len(seed_columns))
        rows.append(
            dict(
                snr=s,
                frames=len(ix),
                accuracy_pct=100 * actual[ix].mean(),
                loss_pp=20 * delta[ix].mean(),
                upper11_pp=np.quantile(boot, 1 - 0.05 / 11, method="higher"),
            )
        )
    return pd.DataFrame(rows)


def holdout(a):
    blocks = []
    for j, seed in enumerate(CFG["holdout_seeds"]):
        a.stamp["holdout_seed"] = seed
        d, r = g.synthetic(a, 16)
        frame = d[["label", "snr_db"]].rename(columns={"snr_db": "snr"}).copy()
        frame["fd0"] = r["fd0"]
        frame["mu"] = r["mu"]
        for name, grid in [("actual", 4), ("oracle", 0)]:
            x, e, _ = inputs(a, r, grid)
            for s, v in c.infer(a, a.models, x, e).items():
                frame[f"{name}_{s}"] = v
            del x, e
        blocks.append(frame)
        print("Independent block", j + 1, flush=True)
    data = pd.concat(blocks, ignore_index=True)
    assert not data.duplicated(["fd0", "mu"]).any()
    for path in (p.RAW, p.RAW.with_name(p.BASE + "_calibration.h5")):
        with c.h5py.File(path) as f:
            assert not set(zip(f["fd0"][:], f["mu"][:])).intersection(
                zip(data.fd0.astype("f"), data.mu.astype("f"))
            )
    data.to_csv(a.dest / "predictions.csv.gz", index=False)
    p.save(a, "bounds", independent_bounds(data))


def frontends(a):
    """Single-thread timing first, followed by four matched test evaluations."""
    ap.RESULTS = a.dest.resolve()
    ap.timing()
    timing = pd.read_csv(a.dest / "timing_samples.csv")
    assert len(timing) == 4 * 3 * 77
    rows = []
    d, r = p.read(a, "test", "phase")
    bank = ap.estimators()
    assert bank["frft_acquisition"].frft_config == ap.FrFTCaptureConfig(26, 1024)
    for name, estimator in bank.items():
        estimates = []
        for i in range(len(d)):
            item = ap.estimate_result(
                estimator, [r[k][i] for k in ("iq", "pilot_indices", "pilot_symbols")]
            )
            if not item.valid:
                raise ValueError((name, i))
            estimates.append([item.fd0_hat_hz, item.mu_hat_hz_per_s])
        f, m = np.array(estimates).T
        ef, em = f - r["fd0"], m - r["mu"]
        peak = phase.peak(2 * np.pi * p.DURATION * ef, np.pi * p.DURATION**2 * em)
        frame = d.assign(cfo_hat_hz=f, mu_hat_hz_per_s=m, peak=peak)
        p.save(a, name + "_est", frame)
        if name == "dcft_acquisition":
            _, x, e = c.original(a, "test")
            with c.h5py.File(p.PILOT) as h:
                np.testing.assert_allclose(
                    h["pilot_fd0_hat"][:][d.frame_index], f, atol=1.0e-4, rtol=0
                )
                np.testing.assert_array_equal(h["pilot_mu_hat"][:][d.frame_index], m)
        else:
            test = c.folder(a.dest / "test")
            frame.rename(columns={"frame_index": "index"}).to_csv(
                test / (name + ".csv"), index=False
            )
            ap.build_features(name)
            with c.h5py.File(ap.FEATURES / f"frontend_{name}.h5") as h:
                _, x, e = c.features(h, h, d)
        row = c.summary(a, name, d, c.infer(a, a.models, x, e))
        rows.append(
            dict(
                method=name,
                rate=np.quantile(abs(em), 0.95),
                cfo=np.quantile(abs(ef), 0.95),
                peak=np.quantile(peak, 0.95),
                accuracy=row.accuracy,
                sd=row.seed_sd,
                cpu_ms=timing.loc[timing.method == name, "cpu_ms"].median(),
            )
        )
        del x, e
    p.save(a, "table_iii", pd.DataFrame(rows))
