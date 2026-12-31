from layout import COLS, DIMS, TEST
from core import (
    cache,
    frame,
    g,
    h5py,
    infer,
    normalize,
    np,
    pending,
    phase,
    slices,
    sub,
    summary,
)
import channels, transfer as tf, parallel, cpu_time
from src.signal.pilot_fir import equalize


def chunk(task):
    fn, i, ix = task
    with h5py.File(fn) as h:
        r = {k: h[k][ix] for k in ("iq", "pilot_indices", "pilot_symbols")}
    f, m, _ = g.search(g.bank(r), 320, 1024, False)
    z = phase.compensated(dict(r, fh=f, mh=m), False)
    x = np.stack([z.real, z.imag], axis=1)
    y = np.stack(
        [
            equalize(v, j, s)[0]
            for v, j, s in zip(x, r["pilot_indices"], r["pilot_symbols"])
        ]
    ).astype("f")
    e = np.stack(
        [
            tf.vector(phase.RX, 48, v[0] + 1j * v[1], j, s)
            for v, j, s in zip(y, r["pilot_indices"], r["pilot_symbols"])
        ]
    )
    np.testing.assert_array_equal(
        e[0],
        phase.RX.vector(
            48, y[0, 0] + 1j * y[0, 1], r["pilot_indices"][0], r["pilot_symbols"][0]
        ),
    )
    return i, ix, normalize(y), e


def fold(a, train, key):
    fn, ids = channels.locate(a, "flat", train)
    with h5py.File(fn) as h:
        d = frame(h, ids[key])
    assert len(d) == dict(train=15400, val=7700, test=77000)[key]
    files = {i: a.dest / "cache" / key / f"{i:06d}.npz" for i, q in slices(d)}
    jobs = (
        (fn, i, q.frame_index.to_numpy()) for i, q in slices(d) if not files[i].exists()
    )
    for i, ix, x, e in pending(a, chunk, jobs):
        cache(files[i], idx=ix, x=x, e=e)
    x = np.empty((len(d), 2, 8192), "f")
    e = np.empty((len(d), 48), "f")
    for i, q in slices(d):
        with np.load(files[i]) as b:
            np.testing.assert_array_equal(b["idx"], q.frame_index)
            x[i : i + len(q)] = b["x"]
            e[i : i + len(q)] = b["e"]
    assert np.isfinite(x).all() and np.isfinite(e).all()
    return d, x, e


def fir(a, load):
    ds = {k: fold(a, True, k) for k in ("train", "val")}
    sch = parallel.Scheduler(a.jobs, a.device)
    try:
        for dim in [28, 33, 43, 48, 14, 29]:
            data = {k: (d, x, e[:, COLS[dim]]) for k, (d, x, e) in ds.items()}
            e = np.asfortranarray(data["train"][2], dtype=np.float32)
            mean, std = e.mean(0), e.std(0)
            st = dict(mean=mean, std=np.where(std <= 1e-8, 1.0, std + 1e-8).astype("f"))
            sch.fit(sub(a, f"d{dim}"), data, dict(a.model_config, evm_dim=dim), st)
    finally:
        sch.close()
    d, x, e = fold(a, False, "test")
    for dim in DIMS:
        models = load(a, "fir/d" + str(dim), dim)
        pred = {s: [] for s in a.seeds}
        for i, q in slices(d, 512):
            for s, v in infer(
                a, models, x[i : i + len(q)], e[i : i + len(q), :][:, COLS[dim]]
            ).items():
                pred[s].append(v)
        summary(a, f"flat_d{dim}", d, {s: np.concatenate(v) for s, v in pred.items()})


def confirm(a, load):
    a.fir_models = {n: load(a, f"fir/d{n}", n) for n in DIMS}
    tf.confirm(a)


def fir_cpu(a, load):
    models = {n: load(a, f"fir/d{n}", n, "cpu") for n in DIMS}
    a.inputs = {}
    for name in TEST:
        path, ids = channels.locate(a, name, False)
        with h5py.File(path) as h:
            a.inputs["test", name] = path, frame(h, ids["test"])
    a.root = a.dest
    cpu_time.measure(a, models, False)
