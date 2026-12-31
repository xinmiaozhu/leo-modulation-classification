from core import (
    Path,
    cache,
    g,
    h5py,
    hashlib,
    infer,
    json,
    jsonread,
    normalize,
    np,
    p,
    pd,
    pending,
    phase,
    slices,
    summary,
    tr,
    valid,
)

"""Locked FIR controls and a new, paired multipath test. Never fit a model on confirmation data."""

from descriptors import vector
from src.signal.pilot_fir import equalize
from src.signal.signal_generator import LEOSignalGenerator, SignalSpec

from layout import DIMS, COLS

CASES = ["reference", "long", "tv_fast"]


def gen(name, prof, key):
    rng, pay, ch, noise = [
        np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(4)
    ]
    ci, j = key[2:4]
    gains = np.asarray(prof["gains_db"])
    gains = gains - 10 * np.log10(np.sum(10 ** (gains / 10)))
    spec = SignalSpec(
        modulation=p.CLASSES[ci],
        num_symbols=1024,
        samples_per_symbol=8,
        sample_rate_hz=200000.0,
        carrier_frequency_hz=30e9,
        snr_db=float(-10 + 3 * j),
        mu_hz_per_s=float(rng.uniform(-8160, -180)),
        fd0_hz=float(rng.uniform(0, 0)),
        fractional_timing_offset_samples=float(rng.uniform(0, 0)),
        phase_noise_std_rad=0.0,
        phase_noise_mode="random_walk",
        rrc_beta=0.35,
        rrc_span=8,
        channel_type="time_varying_multipath"
        if any(prof["doppler_hz"])
        else "multipath",
        multipath_delays=tuple(prof["delays"]),
        multipath_gains_db=tuple(gains),
        multipath_doppler_hz=tuple(prof["doppler_hz"]),
        rician_k_db=10.0,
        target_num_samples=8192,
        compensate_constant_doppler=False,
        pilot_enabled=True,
        pilot_pattern="comb",
        pilot_interval_symbols=16,
        pilot_guard_symbols=0,
        pilot_modulation="QPSK",
        pilot_symbol_mode="pn",
        pilot_seed=2026,
        waveform_protocol="legacy",
    )
    return LEOSignalGenerator(list(p.CLASSES), rng=pay).generate(
        spec, channel_rng=ch, noise_rng=noise
    )


def batch(task):
    name, prof, i, keys = task
    samples = [gen(name, prof, k) for k in keys]
    r = dict(
        iq=np.stack([v.iq for v in samples]).astype("f"),
        pilot_indices=np.stack([v.pilot_indices for v in samples]).astype("int64"),
        pilot_symbols=np.stack([v.pilot_symbols for v in samples]).astype("complex64"),
    )
    fh, mh, _ = g.search(g.bank(r), 320, 1024, False)
    z = phase.compensated(dict(r, fh=fh, mh=mh), False)
    x = np.stack((z.real, z.imag), 1)
    eq = np.stack(
        [
            equalize(v, j, s)[0]
            for v, j, s in zip(x, r["pilot_indices"], r["pilot_symbols"])
        ]
    ).astype("f")
    e = np.stack(
        [
            vector(phase.RX, 48, w, j, s)
            for w, j, s in zip(
                eq[:, 0] + 1j * eq[:, 1], r["pilot_indices"], r["pilot_symbols"]
            )
        ]
    )
    np.testing.assert_array_equal(
        e[0],
        phase.RX.vector(
            48, eq[0, 0] + 1j * eq[0, 1], r["pilot_indices"][0], r["pilot_symbols"][0]
        ),
    )
    valid(np.isfinite(e).all() and np.isfinite(eq).all(), "holdout")
    return i, normalize(eq), e


def confirm(a):
    from channels import locate
    from grid_common import performance

    config = jsonread(Path("configs/experiment/channel_boundary_figure_test1000.json"))
    seed = a.stamp["multipath_seed"]
    valid(
        seed
        not in (
            config["data_seed"],
            jsonread(Path("configs/experiment/channel_boundary_figure.json"))[
                "data_seed"
            ],
        ),
        "Repeated seed",
    )
    models = a.fir_models
    lock = dict(
        seed=seed,
        chosen_dim=28,
        profiles=CASES,
        counts=1 if a.smoke else 1000,
        weights={f"{n}_{s}": v[3] for n, gp in models.items() for s, v in gp.items()},
    )
    path = a.dest / "locked.json"
    if path.exists():
        valid(lock == jsonread(path), path)
    else:
        tr.write(path, lock)
    token = hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest()
    rows = []
    pairs = []
    for name in CASES:
        prof = config["profiles"][name]
        original, ix = locate(a, name, False)

        with h5py.File(original) as h:
            valid("pair_key" in h and seed not in h["pair_key"][:, 0], name)
            # Reconstruct the initial test frames before changing the independent seed.
            for j in ix["test"][::11000]:
                sample = gen(name, prof, h["pair_key"][j].tolist())
                np.testing.assert_allclose(sample.iq, h["iq"][j], rtol=1e-5, atol=2e-6)
                np.testing.assert_array_equal(
                    sample.pilot_indices, h["pilot_indices"][j]
                )
        n = lock["counts"]
        idx = np.arange(77 * n)
        df = pd.DataFrame(
            dict(
                frame_index=idx,
                label=idx // (11 * n),
                snr_db=-10 + 3 * ((idx // n) % 11),
                replicate=idx % n,
            )
        )

        def keys(q):
            return [
                [seed, 3, int(y), int((sn + 10) // 3), int(rep)]
                for y, sn, rep in q[["label", "snr_db", "replicate"]].to_numpy()
            ]

        files = {i: a.dest / "cache" / name / f"{i:06}.npz" for i, _ in slices(df)}
        jobs = (
            (name, prof, i, keys(q)) for i, q in slices(df) if not files[i].exists()
        )
        for i, x, e in pending(a, batch, jobs):
            preds = {
                str(dim): np.stack(
                    list(infer(a, models[dim], x, e[:, COLS[dim]]).values())
                )
                for dim in DIMS
            }
            cache(files[i], idx=idx[i : i + len(x)], tag=token, **preds)
            if i % 6400 == 0:
                print("Independent", name, i, len(df), flush=True)
        vals = {n: [] for n in DIMS}
        for i, q in slices(df):
            with np.load(files[i]) as h:
                valid(
                    str(h["tag"]) == token and np.array_equal(h["idx"], q.frame_index),
                    files[i],
                )
                for dim in DIMS:
                    vals[dim].append(h[str(dim)])
        by = {n: np.hstack(v).T for n, v in vals.items()}
        for dim, arr in by.items():
            valid(arr.shape == (len(df), 5) and np.isin(arr, np.arange(7)).all(), name)
            t = summary(a, f"{name}_d{dim}", df, dict(zip(a.seeds, arr.T)))
            rows.append(
                dict(
                    test=name,
                    dim=dim,
                    accuracy=t.accuracy,
                    sd=t.seed_sd,
                    **{str(s): t[f"seed_{s}"] for s in a.seeds},
                )
            )
            if dim != 28:
                pairs.append(
                    performance(df, arr, by[28], f"28_minus_{dim}", a.reps).assign(
                        test=name
                    )
                )
    scores = pd.DataFrame(rows)
    p.save(a, "channels", scores)
    v = scores.groupby("dim")[[str(s) for s in a.seeds]].mean()
    p.save(
        a,
        "multipath_mean",
        v.assign(accuracy=v.mean(axis=1), sd=v.std(axis=1)).reset_index(),
    )
    p.save(a, "paired_28_minus_other", pd.concat(pairs, ignore_index=True))
