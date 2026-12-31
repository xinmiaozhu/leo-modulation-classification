from core import (
    IDX,
    Path,
    cache,
    combine,
    dataset,
    features,
    fit,
    folder,
    frame,
    g,
    h5py,
    infer,
    json,
    module,
    normalize,
    np,
    original,
    p,
    pd,
    pending,
    phase,
    slices,
    small,
    splits,
    sub,
    summary,
    valid,
)

"""Experiments using the 28-D branch. Read old descriptors only after validating the column order."""
import spacing as sp
from src.experiments import frame_length as fl
from src.experiments.carrier_representation import process_waveform

MODES = ("unequalized", "pilot_fir")


def from_raw(d, mode, fh, mh):
    out = []
    ev = []
    with h5py.File(p.RAW) as f:
        for i, j in enumerate(d.frame_index):
            q = process_waveform(
                f["iq"][j], 200000.0, fh[i], mh[i], mode, f["fd0"][j], f["mu"][j]
            )
            out.append(q)
            ev.append(
                phase.RX.vector(
                    28, q[0] + 1j * q[1], f["pilot_indices"][j], f["pilot_symbols"][j]
                )
            )
    return normalize(out), np.stack(ev)


def carrier_set(a, mode, k, ids):
    if mode == "proposed":
        # Default fusion is frozen. Read train/val IQ only for validating old fingerprints.
        if k != "test":
            d, _, e = p.read(a, k, "cd")
            return d, None, e[:, IDX]
        return original(a, k)
    with h5py.File(p.RAW) as h:
        d = frame(h, ids)
    if a.smoke:
        d = small(d, k)
    fn = Path("data/features/carrier_representation_protocol_b") / (mode + ".h5")
    if fn.exists():
        with h5py.File(fn) as h:
            valid(h.attrs.get("mode", mode) == mode, fn)
            return features(h, h, d)
    with h5py.File(p.PILOT) as f:
        ix = d.frame_index.to_numpy()
        return d, *from_raw(
            d, mode, f["pilot_fd0_hat"][:][ix], f["pilot_mu_hat"][:][ix]
        )


def ablation(a):
    ids = splits(Path(f"data/splits/{p.BASE}_splits.npz"))
    for mode in ("no_comp", "cfo_only", "proposed", "oracle"):
        data = {k: carrier_set(a, mode, k, ids[k]) for k in ("train", "val", "test")}
        d, x, e = data["test"]
        for kind in ("cd_only", "fusion"):
            name = mode + "_" + kind
            models = (
                a.models
                if name == "proposed_fusion"
                else fit(sub(a, name), data, kind == "cd_only")
            )
            summary(a, name, d, infer(a, models, x, e))
        del data


def length(a):
    for n in (2048, 4096, 8192, 16384):
        q = fl.paths(n)
        if not all(q[k].exists() for k in ("feature", "symbol", "splits")):
            if not q["splits"].exists():
                fl.prepare_source()
            fl.prepare_features(n, fl.NAME, a.device)
        ids = splits(q["splits"])
        data = {
            k: dataset(a, q["feature"], ids[k], k, q["symbol"])
            for k in ("train", "val", "test")
        }
        valid(all(x.shape[2] == n for _, x, e in data.values()), n)
        models = fit(sub(a, f"n{n}"), data)
        d, x, e = data["test"]
        summary(a, f"n{n}", d, infer(a, models, x, e))
        del data


def elevation(a):
    path = Path("data/experiments/leave_one_elevation_out_joint")
    res = Path("outputs/results/leave_one_elevation_out_joint")
    for angle in (20, 30, 45, 60, 75, 90):
        trn = path / "training.h5"
        test = path / f"test_{angle}.h5"
        ids = res / f"splits/holdout_{angle}.npz"
        if not all(f.exists() for f in (trn, test, ids)):
            from src.experiments import elevation_joint as el

            el.main(["--stages", "prepare", "--workers", str(max(1, a.workers))])
        ix = splits(ids)
        with h5py.File(trn) as h, h5py.File(test) as f:
            valid(
                all(
                    len(ix[k]) == n
                    and not np.any(h["maximum_elevation_deg"][:][ix[k]] == angle)
                    for k, n in [("train", 4200), ("val", 840)]
                ),
                ids,
            )
            valid(
                len(f["label"]) == 7392
                and np.all(f["maximum_elevation_deg"][:] == angle),
                test,
            )
        data = {k: dataset(a, trn, ix[k], k) for k in ("train", "val")}
        models = fit(sub(a, f"el{angle}"), data)
        d, x, e = dataset(a, test, None, "test")
        summary(a, f"el{angle}", d, infer(a, models, x, e))
        del data


def independent_job(ids):
    global MOD40
    if "MOD40" not in globals():
        MOD40 = module("40_plot_accuracy_vs_snr_by_modulation.py")
        with h5py.File(p.PILOT) as h:
            MOD40.initialize(
                dict(
                    data_seed=20261104,
                    samples_per_mod_snr=1000,
                    pilot_config=json.loads(h.attrs["pilot_mu_config_json"]),
                    dcft=json.loads(h.attrs["dcft_config_json"]),
                )
            )
    ix, t, names = MOD40.generate_batch(ids)
    valid([names[i] for i in IDX] == p.EVM_NAMES, "Fig. 9 descriptor")
    return ix, normalize(t["iq_comp"]), t["evm_features"], t["label"], t["snr_db"]


def independent(a):
    path = Path("data/experiments/protocol_b_modulation_independent_test/features.h5")
    new = []
    ds = []
    if path.is_file():
        with h5py.File(path) as h:
            d = frame(h)
            counts = d.groupby(["label", "snr_db"]).size()
            valid(len(counts) == 77 and counts.eq(1000).all(), path)
            if a.smoke:
                d = d.groupby(["label", "snr_db"]).head(1).reset_index(drop=True)
            for i, q in slices(d, 512):
                _, x, e = features(h, h, q, True)
                new.append(infer(a, a.models, x, e[:, IDX]))
    else:
        ids = np.arange(0, 77000, 1000 if a.smoke else 1)
        for ix, x, e, y, snr in pending(
            a, independent_job, (ids[i : i + 128] for i in range(0, len(ids), 128))
        ):
            new.append(infer(a, a.models, x, e[:, IDX]))
            ds.append(pd.DataFrame(dict(frame_index=ix, label=y, snr_db=snr)))
        d = pd.concat(ds, ignore_index=True)
    pr = combine(new)
    summary(a, "independent", d, pr)
    rows = []
    for (c, snr), ix in d.groupby(["label", "snr_db"]).indices.items():
        score = [100 * np.mean(v[ix] == c) for v in pr.values()]
        rows.append(
            dict(
                modulation=p.CLASSES[c],
                snr_db=snr,
                n=len(ix),
                accuracy=np.mean(score),
                sd=np.std(score, ddof=1) if len(score) > 1 else np.nan,
            )
        )
    p.save(a, "fig8", pd.DataFrame(rows))


def spacing_job(job):
    start, d, spc, k = job
    raw = sp.generate(d, spc, k)
    fh, mh, meta = g.search(g.bank(raw), 320, 2 * round(8192 / spc), False)
    z = phase.compensated(dict(raw, fh=fh, mh=mh), False)
    x = normalize(np.stack((z.real, z.imag), axis=1))
    e = phase.descriptors((z, raw["pilot_indices"], raw["pilot_symbols"]))
    H = phase.peak(
        2 * np.pi * p.DURATION * (raw["fd0"] - fh),
        np.pi * p.DURATION**2 * (raw["mu"] - mh),
    )
    valid(np.isfinite(e).all() and meta["nrate"] == 26, spc)
    return start, d.frame_index.to_numpy(), x, e, H


def spacing_data(a, spc, d, k):
    path = folder(a.dest / f"dp{spc}/cache/{k}")
    x = np.empty((len(d), 2, 8192), "f")
    e = np.empty((len(d), 28), "f")

    def missing():
        for i, q in slices(d):
            fn = path / f"{i:06d}.npz"
            if not fn.exists():
                yield i, q, spc, k
                continue
            with np.load(fn) as f:
                np.testing.assert_array_equal(f["idx"], q.frame_index)
                x[i : i + len(q)] = f["iq"]
                e[i : i + len(q)] = f["e"]

    for i, idx, xx, ee, _ in pending(a, spacing_job, missing()):
        cache(path / f"{i:06d}.npz", idx=idx, iq=xx, e=ee)
        x[i : i + len(idx)] = xx
        e[i : i + len(idx)] = ee
    valid(np.isfinite(x).all() and np.isfinite(e).all(), path)
    return d, x, e


def spacing(a):
    folds = sp.original_folds(a.smoke)
    d = sp.design(1 if a.smoke else 1000)
    rows = []
    for v in sp.SP:
        b = sub(a, f"dp{v}")
        if v == 16:
            models = a.models
        else:
            data = {k: spacing_data(a, v, t, k) for k, t in folds.items()}
            models = fit(b, data)
            del data
        out = folder(b.dest / "cache/test")
        files = {i: out / f"{i:06d}.npz" for i, _ in slices(d)}
        token = "-".join(m[3] for m in models.values())
        jobs = ((i, q, v, "test") for i, q in slices(d) if not files[i].exists())
        for i, idx, x, e, H in pending(a, spacing_job, jobs):
            pred = infer(a, models, x, e)
            cache(
                files[i], idx=idx, H=H, pred=np.stack(list(pred.values())), token=token
            )
            if i % 6400 == 0:
                print("CRN", v, i, len(d), flush=True)
        pred = []
        hh = []
        for i, q in slices(d):
            with np.load(files[i]) as f:
                valid(
                    str(f["token"]) == token
                    and np.array_equal(q.frame_index, f["idx"]),
                    files[i],
                )
                pred.append(f["pred"])
                hh.append(f["H"])
        pr = dict(zip(a.seeds, np.hstack(pred)))
        H = np.concatenate(hh)
        if v == 16:
            ref = pr
        summary(a, f"dp{v}", d, pr, None if v == 16 else ref)
        for snr, ix in d.groupby("snr_db").indices.items():
            rows.append(
                dict(
                    spacing=v,
                    snr_db=snr,
                    frames=len(ix),
                    pilots=len(range(0, 1024, v)),
                    nfft=2 * round(8192 / v),
                    H_p95=np.quantile(H[ix], 0.95),
                )
            )
    p.save(a, "spacing_phase", pd.DataFrame(rows))
