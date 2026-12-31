from core import p, phase, np, pd, h5py, valid as need
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

SEEDS = p.SEEDS


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    phase.save(df, path)


def check_pred(df, d):
    need(
        len(df) == len(d)
        and np.array_equal(
            df[["frame_index", "label", "snr_db"]].values,
            d[["frame_index", "label", "snr_db"]].values,
        ),
        "prediction/frame order",
    )
    x = df[list(map(str, SEEDS))].values
    need(np.isin(x, range(7)).all(), "invalid predictions")
    return x.astype(int)


def dump(path, d, pred):
    df = d[["frame_index", "label", "snr_db"]].copy()
    for s in SEEDS:
        df[str(s)] = pred[s]
    x = check_pred(df, d)
    save(df, path)
    return x


def subset(r, idx):
    return {k: v[idx] for k, v in r.items()}


def rows(d):
    yield "all", np.arange(len(d))
    yield from d.groupby("snr_db").indices.items()


def performance(d, y, ref, name, reps):
    # Paired frame bootstrap, conditional on the five fixed checkpoints.
    # Resample counts of distinct five-seed differences within class x SNR.
    target = d.label.values[:, None]
    ok = y == target
    delta = (ref == target).sum(1) - ok.sum(1)
    out = []
    for sn, ix in rows(d):
        scores = 100 * ok[ix].mean(0)
        rng = np.random.default_rng(646464)
        b = np.zeros(reps)
        for ids in d.iloc[ix].groupby(["label", "snr_db"]).indices.values():
            v, n = np.unique(delta[ix[ids]], return_counts=True)
            if len(v) == 1:
                b += len(ids) * v[0]
            else:
                b += rng.multinomial(len(ids), n / n.sum(), reps) @ v
        b *= 100 / (len(ix) * len(SEEDS))
        l, h = np.quantile(b, [0.025, 0.975])
        u, u77 = np.quantile(b, [1 - 0.05 / 11, 1 - 0.05 / 77], method="higher")
        out.append(
            dict(
                method=name,
                snr=sn,
                n=len(ix),
                accuracy=scores.mean(),
                seed_sd=scores.std(ddof=1),
                **{"seed_" + str(s): v for s, v in zip(SEEDS, scores)},
                loss_pp=20 * delta[ix].mean(),
                lo_pp=l,
                hi_pp=h,
                upper11_pp=u,
                upper77_pp=u77,
                degenerate=bool(l == h),
                harm_pct=100 * ((ref[ix] == target[ix]) & ~ok[ix]).mean(),
                rescue_pct=100 * ((ref[ix] != target[ix]) & ok[ix]).mean(),
            )
        )
    return pd.DataFrame(out)


def read_data(a, k):
    d, raw = p.read(a, k, "phase")
    idx = d.frame_index.values
    with h5py.File(p.PILOT) as h:
        need(h.attrs.get("pilot_estimator_type") == "dcft_acquisition", p.PILOT)
        for key in ("label", "snr_db", "pilot_indices", "pilot_symbols", "fd0"):
            need(np.array_equal(h[key][:][idx], raw[key]), key)
        need(
            h["pilot_valid"][:][idx].all() and not h["pilot_timing"][:][idx].any(),
            "invalid pilot",
        )
        raw.update(
            fh=h["pilot_fd0_hat"][:][idx].astype(float),
            mh=h["pilot_mu_hat"][:][idx].astype(float),
        )
    need(
        np.all(raw["pilot_indices"] == np.arange(0, 1024, 16))
        and np.isfinite(raw["iq"]).all(),
        "Protocol B",
    )
    return d, raw


def start_pool(a):
    if a.pool is None and a.workers:
        a.pool = ProcessPoolExecutor(
            a.workers,
            mp_context=mp.get_context("spawn"),
            initializer=phase.init_features,
            initargs=(a.cfg,),
        )


def stop_pool(a):
    if a.pool is not None:
        a.pool.shutdown(wait=True, cancel_futures=True)
    a.pool = None
