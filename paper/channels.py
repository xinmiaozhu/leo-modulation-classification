from core import (
    Path,
    cache,
    fit,
    folder,
    frame,
    g,
    h5py,
    infer,
    jsonread,
    normalize,
    np,
    p,
    pending,
    phase,
    slices,
    small,
    splits,
    sub,
    summary,
    valid,
)
from src.signal.pilot_fir import equalize
from src.plotting.channel_boundary import CURVES
import subprocess, sys, runpy

MODES = ("unequalized", "pilot_fir")


def locate(a, name, train):
    c = jsonread(
        Path(
            "configs/experiment/channel_boundary_figure"
            + ("" if train else "_test1000")
            + ".json"
        )
    )
    q = c["profiles"][name]
    suffix = "_training" if train else ""
    new = a.root / "channel_inputs" / ("generated" + suffix) / name
    for dr in [
        Path("outputs/results/channel_boundary_" + m + suffix) / name
        for m in reversed(MODES)
    ] + [new]:
        if (dr / "raw.h5").is_file() and (dr / "splits.npz").is_file():
            break
    else:
        folder(new)
        gains = np.asarray(q["gains_db"])
        gains = gains - 10 * np.log10(np.sum(10 ** (gains / 10)))
        split_args = runpy.run_path("scripts/19_run_channel_boundary.py")[
            "generation_split_arguments"
        ]
        args = [
            "--output",
            new / "raw.h5",
            "--splits-output",
            new / "splits.npz",
            "--snr-db",
            *c["snr_db"],
            *split_args(c, name),
            "--seed",
            c["data_seed"],
            "--paired-seeds",
            "--channel-type",
            "time_varying_multipath" if any(q["doppler_hz"]) else "multipath",
            "--multipath-delays",
            *q["delays"],
            "--multipath-gains-db",
            *gains,
            "--multipath-doppler-hz",
            *q["doppler_hz"],
            "--no-progress",
            "--overwrite",
        ]
        subprocess.run(
            [
                sys.executable,
                "scripts/03_generate_snr_balanced_eval_dataset.py",
                *map(str, args),
            ],
            check=True,
        )
        dr = new
    ids = splits(dr / "splits.npz")
    with h5py.File(dr / "raw.h5") as h:
        valid(
            tuple(h["label_names"].asstr()[:]) == p.CLASSES
            and h["iq"].shape == ((30800 if train else 77000), 2, 8192),
            dr,
        )
        valid(
            np.array_equal(np.unique(h["channel_delays"][0]), np.unique(q["delays"])),
            dr,
        )
        valid(np.all(h["pilot_indices"][0] == np.arange(0, 1024, 16)), dr)
    return dr / "raw.h5", ids


def process(task):
    path, i, idx = task
    take = slice(idx[0], idx[-1] + 1) if idx[-1] - idx[0] + 1 == len(idx) else idx
    with h5py.File(path) as h:
        raw = {k: h[k][take] for k in ("iq", "pilot_indices", "pilot_symbols")}
    fh, mh, _ = g.search(g.bank(raw), 320, 1024, False)
    z = phase.compensated(dict(raw, fh=fh, mh=mh), False)
    x = np.stack([z.real, z.imag], axis=1)
    eq = np.stack(
        [
            equalize(v, j, s)[0]
            for v, j, s in zip(x, raw["pilot_indices"], raw["pilot_symbols"])
        ]
    ).astype("f")
    out = {}
    for m, v in zip(MODES, (x, eq)):
        out[m] = normalize(v)
        out[m + "_e"] = phase.descriptors(
            (v[:, 0] + 1j * v[:, 1], raw["pilot_indices"], raw["pilot_symbols"])
        )
    valid(all(np.isfinite(y).all() for y in out.values()), path)
    return i, idx, out


def channel(a):
    models = {}
    for src in ("flat", "reference", "tv_slow"):
        path, ids = locate(a, src, True)
        if src == "flat" and not a.smoke:
            from pipeline import load

            models["pilot_fir", src] = load(a, "fir/d28")
        data = {m: {} for m in MODES if a.smoke or src != "flat" or m != "pilot_fir"}
        for k in ("train", "val"):
            with h5py.File(path) as h:
                d = frame(h, ids[k])
            valid(len(d) == (15400 if k == "train" else 7700), path)
            if a.smoke:
                d = small(d, k)
            dr = folder(a.dest / "cache" / src / k)
            files = {i: dr / f"{i:06d}.npz" for i, _ in slices(d)}
            jobs = (
                (path, i, q.frame_index.to_numpy())
                for i, q in slices(d)
                if not files[i].exists()
            )
            for i, idx, out in pending(a, process, jobs):
                cache(files[i], idx=idx, **out)
            for m in data:
                x = np.empty((len(d), 2, 8192), "f")
                e = np.empty((len(d), 28), "f")
                for i, q in slices(d):
                    with np.load(files[i]) as h:
                        valid(np.array_equal(h["idx"], q.frame_index), files[i])
                        x[i : i + len(q)] = h[m]
                        e[i : i + len(q)] = h[m + "_e"]
                data[m][k] = (d, x, e)
        for m in list(data):
            models[m, src] = fit(sub(a, m + "/" + src), data.pop(m))
    for name in ("flat", "reference", "long", "tv_fast"):
        path, ids = locate(a, name, False)
        with h5py.File(path) as h:
            d = frame(h, ids["test"])
        valid(
            len(d) == 77000 and d.groupby(["label", "snr_db"]).size().eq(1000).all(),
            path,
        )
        if a.smoke:
            d = small(d)
        dr = folder(a.dest / "cache/test" / name)
        files = {i: dr / f"{i:06d}.npz" for i, _ in slices(d)}
        pairs = [(m, src) for src, t, *_ in CURVES if name == t for m in MODES]
        token = "-".join(v[3] for key in pairs for v in models[key].values())
        jobs = (
            (path, i, q.frame_index.to_numpy())
            for i, q in slices(d)
            if not files[i].exists()
        )
        for i, idx, out in pending(a, process, jobs):
            pred = {
                m + "_" + s: np.stack(
                    list(infer(a, models[m, s], out[m], out[m + "_e"]).values())
                )
                for m, s in pairs
            }
            cache(files[i], idx=idx, token=token, **pred)
            if i % 6400 == 0:
                print("Channel", name, i, len(d), flush=True)
        for m, s in pairs:
            vals = []
            for i, q in slices(d):
                with np.load(files[i]) as h:
                    valid(
                        np.array_equal(h["idx"], q.frame_index)
                        and str(h["token"]) == token,
                        files[i],
                    )
                    vals.append(h[m + "_" + s])
            summary(a, m + "_" + s + "_" + name, d, dict(zip(a.seeds, np.hstack(vals))))
