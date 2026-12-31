import os, json, copy, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch, h5py
import protocol as p, training as tr, receiver as rx, phase, gridtools as g
from src.models.drc_dualnet import DRCDualNet
from src.experiments.frame_length import module

HERE = Path(__file__).resolve().parent

IDX = rx.IDX


def folder(path):
    path.mkdir(exist_ok=True, parents=True)
    return path


def sub(a, name):
    b = copy.copy(a)
    b.dest = folder(a.dest / name)
    return b


def valid(v, msg):
    if not v:
        raise ValueError(str(msg))


def jsonread(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original(a, split):
    d, x, e = p.read(a, split)
    return d, x, e[:, IDX]


def fit(a, data, cd=False):
    data = {k: data[k] for k in ("train", "val")}
    e = np.asfortranarray(data["train"][2], dtype=np.float32)
    valid(e.shape[1] == 28 and np.isfinite(e).all(), a.dest)
    mean, std = e.mean(0), e.std(0)
    st = dict(mean=mean, std=np.where(std <= 1e-8, 1.0, std + 1e-8).astype("f"))
    mc = dict(a.model_config, evm_dim=28, use_iq_stream=not cd)
    return a.scheduler.fit(a, data, mc, st)


@torch.no_grad()
def infer(a, models, x, e):
    return {
        s: a.helper._predict_fixed_classifier(
            m,
            c,
            x,
            a.helper._standardize_evm(e, st),
            device=a.dev,
            batch_size=a.batch_size,
        )
        for s, (m, c, st, _) in models.items()
    }


def summary(a, name, d, pred, ref=None):
    valid(
        list(pred) == a.seeds
        and all(len(v) == len(d) and np.isin(v, range(7)).all() for v in pred.values()),
        name,
    )
    df = pd.DataFrame(p.stats(a, name, d, pred, ref))
    p.save(a, name + "_summary", df)
    return df.iloc[0]


def normalize(x):
    return np.stack([p._preprocess_iq(v, "iq", "zscore") for v in x]).astype("f")


def frame(h, ids=None):
    ids = np.arange(len(h["label"])) if ids is None else np.sort(ids)
    return pd.DataFrame(
        dict(
            frame_index=ids,
            label=h["label"][:][ids].astype(int),
            snr_db=h["snr_db"][:][ids],
        )
    )


def small(d, k="test"):
    return d.groupby("label").head(2 if k == "train" else 1).reset_index(drop=True)


def slices(d, n=128):
    for i in range(0, len(d), n):
        yield i, d.iloc[i : i + n]


def features(f, h, d, full=False):
    ids = d.frame_index.to_numpy()
    valid(np.all(np.diff(ids) > 0), f.filename)
    take = slice(ids[0], ids[-1] + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
    for w in (f, h):
        for k in ("label", "snr_db"):
            valid(np.array_equal(w[k][take], d[k]), f"{w.filename} {k}")
        for k in ("done", "external_mu_valid", "symbol_valid"):
            if k in w:
                valid(w[k][take].all(), f"Incomplete {w.filename} {k}")
        if "label_names" in w:
            valid(tuple(w["label_names"].asstr()[:]) == p.CLASSES, w.filename)
    names = h["evm_feature_names"].asstr()[:]
    valid([names[i] for i in IDX] == p.EVM_NAMES, h.filename)
    e = h["evm_features"][take].astype("f")
    x = normalize(f["iq_comp"][take])
    valid(
        e.shape == (len(d), 48) and np.isfinite(e).all() and np.isfinite(x).all(),
        f.filename,
    )
    return d, x, e if full else e[:, IDX]


def dataset(a, file, ids, k, symbol=None):
    with h5py.File(file) as f, h5py.File(symbol or file) as h:
        d = frame(f, ids)
        if a.smoke:
            d = small(d, k)
        return features(f, h, d)


def splits(path):
    with np.load(path) as z:
        out = {
            k: np.sort(z[k])
            for k in z.files
            if k in ("train", "val", "test", "calibration")
        }
    x = np.concatenate(list(out.values()))
    valid(len(np.unique(x)) == len(x) and x.min() >= 0, path)
    return out


def combine(parts):
    return {s: np.concatenate([q[s] for q in parts]) for s in parts[0]}


def pending(a, fn, jobs):
    if not a.pool:
        yield from map(fn, jobs)
        return
    jobs = iter(jobs)
    while group := list(itertools.islice(jobs, 2 * a.workers)):
        yield from a.pool.map(fn, group)


def cache(path, **data):
    folder(path.parent)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def calibration(a):
    ctx = (a, a.models, a.helper, a.dev, a.pool)
    for flag in (False, True):
        d, raw = phase.read_frames(flag, a.smoke)
        tag = phase.fingerprint(raw, d.frame_index.to_numpy(), a.cfg, a)
        with torch.inference_mode():
            df = (phase.calibrate if flag else phase.paired)(
                d, raw, ctx, a.dest, folder(a.dest / "cache"), tag
            )
        if flag:
            p.save(a, "calibration", df.assign(H_lcb_rad=df["H_lcb_bonf_rad"]))
            hits = np.mean(
                [np.load(a.dest / f"correct_seed_{s}.npy") for s in a.seeds], axis=0
            )
            inj = pd.read_csv(a.dest / "injections.csv")
            vals = []
            for snr, q in d.groupby("snr_db"):
                acc = hits[q.index].mean(0) * 100
                vals.append(inj.assign(snr_db=snr, accuracy=acc, loss_pp=acc[0] - acc))
            p.save(a, "signed_directions", pd.concat(vals, ignore_index=True))
        else:
            t = pd.read_csv(a.dest / "paired_frames.csv")
            lim = lambda u: dict(
                frames=u.frame_index.nunique(),
                pairs=len(u),
                harm=int((u.oracle_minus_dcft > 0).sum()),
                rescue=int((u.oracle_minus_dcft < 0).sum()),
                flips=int((u.oracle_pred != u.dcft_pred).sum()),
                loss_pp=100 * u.oracle_minus_dcft.mean(),
            )
            p.save(
                a,
                "paired_audit",
                pd.DataFrame([dict(snr_db=s, **lim(v)) for s, v in phase.groups(t)]),
            )
