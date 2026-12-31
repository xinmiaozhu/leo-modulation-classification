"""Protocol-B data and stratified paired comparisons, adapted from P1."""

from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from src.datasets.feature_dataset import _preprocess_iq

BASE = "leo_7mods_joint_practical"
CAL_SNR = (-7, -4, -1, 2, 5)
CLASSES = ("BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "16APSK", "32APSK")
DURATION = 8192 / 200000
FEATURES = Path("data/features/dcft_acquisition")
PILOT = FEATURES / "protocol_b_pilot.h5"
SYMBOL = FEATURES / "protocol_b_symbol_exact.h5"
DEFAULT_CK = Path("outputs/checkpoints/dcft_acquisition/protocol_b/proposed")
SEEDS = [41, 73, 107, 149, 211]
GROUPS = dict(
    EVM=[*range(7), *range(14, 19), 24, 25],
    MIX=[*range(7, 14), *range(38, 45)],
    STATS=list(range(19, 24)),
    RING=[*range(26, 38), 45, 46, 47],
)
assert sorted(sum(GROUPS.values(), [])) == list(range(48))
RAW = Path("data/processed") / (BASE + ".h5")
FEAT = FEATURES / "protocol_b_iqcomp.h5"


def save(a, name, df):
    df.to_csv(a.dest / (name + ".csv"), index=False, float_format="%.10g")


def _check_cache(h, raw, idx, field, shape):
    """Both incremental caches and single-pass exports are valid Protocol B files."""
    n = len(raw["label"])
    for name, expected in [("label", (n,)), ("snr_db", (n,)), (field, (n, *shape))]:
        if name not in h or h[name].shape != expected:
            actual = h[name].shape if name in h else "missing"
            raise ValueError(
                f"{h.filename}: {name} expected {expected}, found {actual}"
            )
    for name in ("label", "snr_db", "frame_id"):
        if (
            name in h
            and name in raw
            and not np.array_equal(h[name][:][idx], raw[name][:][idx])
        ):
            raise ValueError(f"{h.filename}: {name} differs from the raw split")
    # done is a progress bitmap, not part of every HDF5 export. An explicit
    # incomplete row must never be ignored, even if it already contains data.
    markers = ["done", "external_mu_valid"]
    if field == "evm_features":
        markers.append("symbol_valid")
    present = [k for k in markers if k in h]
    for name in present:
        flag = h[name][()]
        if np.ndim(flag) == 0:
            flag = np.full(len(idx), flag)
        elif flag.shape in ((n,), (n, 1)):
            flag = flag.reshape(n)[idx]
        else:
            raise ValueError(f"{h.filename}: invalid shape for {name}: {flag.shape}")
        bad = idx[flag != 1]
        if len(bad):
            raise ValueError(
                f"{h.filename}: {name} failed for {len(bad)} rows, first indices {bad[:5]}"
            )
    print(
        f"{h.filename}: {len(idx)} rows, markers={present}, checking {field} values",
        flush=True,
    )


def _values(h, key, take, idx):
    values = h[key][take].astype(np.float32, copy=False)
    # Check before standardization so an unwritten zero-filled row cannot pass.
    for start in range(0, len(idx), 128):
        block = values[start : start + 128].reshape(-1, int(np.prod(values.shape[1:])))
        ok = np.isfinite(block).all(axis=1) & np.any(block != 0, axis=1)
        if not ok.all():
            bad = idx[start : start + len(block)][~ok]
            raise ValueError(
                f"{h.filename}: nonfinite or empty {key} at indices {bad[:5]}"
            )
    return values


def read(a, split, what="comp"):
    with np.load("data/splits/" + BASE + "_splits.npz") as z:
        idx = np.sort(z[split])
        assert np.array_equal(
            np.sort(np.concatenate([z[k] for k in ["train", "val", "test"]])),
            np.arange(30800),
        )
    with h5py.File(RAW) as raw:
        assert np.array_equal(
            idx, np.flatnonzero(raw["dataset_split"][:] == split.encode())
        )
        assert tuple(m.decode().upper() for m in raw["label_names"][:]) == CLASSES
        expected = 200 if split == "train" else 100
        counts = pd.crosstab(raw["label"][:][idx], raw["snr_db"][:][idx])
        if (
            counts.shape != (7, 11)
            or list(counts.columns) != list(range(-10, 21, 3))
            or not (counts == expected).all().all()
        ):
            raise ValueError("Unexpected class/SNR distribution in " + split)
        if a.smoke or getattr(a, "probe", False):
            n = 2 if split == "train" else 1
            ix = pd.DataFrame(
                {"i": idx, "c": raw["label"][:][idx], "s": raw["snr_db"][:][idx]}
            )
            idx = ix.groupby(["c", "s"]).head(n).i.to_numpy()
        take = (
            slice(int(idx[0]), int(idx[-1]) + 1) if np.all(np.diff(idx) == 1) else idx
        )
        d = pd.DataFrame(
            dict(
                frame_index=idx,
                label=raw["label"][:][idx],
                snr_db=raw["snr_db"][:][idx],
            )
        )
        if what == "phase":
            return d, {
                k: raw[k][take]
                for k in (
                    "iq",
                    "fd0",
                    "mu",
                    "pilot_indices",
                    "pilot_symbols",
                    "label",
                    "snr_db",
                )
            }
        with h5py.File(FEAT) as f, h5py.File(SYMBOL) as g:
            _check_cache(f, raw, idx, "iq_comp", (2, 8192))
            _check_cache(g, raw, idx, "evm_features", (48,))
            if "evm_feature_names" not in g:
                raise ValueError(
                    f"{g.filename}: missing evm_feature_names, cannot verify descriptor groups"
                )
            names = list(g["evm_feature_names"].asstr()[:])
            if (
                len(names) != 48
                or names[19] != "pilot_evm"
                or names[45] != "apsk16_complexity_score"
                or names != NAMES
            ):
                raise ValueError(f"{g.filename}: incompatible descriptor ordering")
            X = (
                None
                if what == "cd"
                else (
                    _values(raw, "iq", take, idx)
                    if what == "raw"
                    else _values(f, "iq_comp", take, idx)
                )
            )
            E = _values(g, "evm_features", take, idx)
    if what in ("check", "cd"):
        return d, X, E
    for j in range(len(X)):
        X[j] = _preprocess_iq(X[j], "iq", "zscore")
    assert np.isfinite(X).all() and np.isfinite(E).all()
    return d, X, E


def stats(a, key, d, preds, ref=None):
    frame = d.copy()
    for s, v in preds.items():
        frame[str(s)] = v
    save(a, key + "_pred", frame)
    y = d.label.to_numpy()
    ok = np.stack([v == y for v in preds.values()]).astype(float) * 100
    groups = {"all": np.ones(len(d), bool), "transition": np.isin(d.snr_db, CAL_SNR)}
    groups.update({f"snr_{x:g}": d.snr_db == x for x in sorted(d.snr_db.unique())})
    groups.update({m: y == i for i, m in enumerate(CLASSES)})
    rows = []
    for g, ix in groups.items():
        if not np.any(ix):
            continue
        avg = ok[:, ix].mean(1)
        r = dict(
            method=key,
            subset=g,
            n=int(ix.sum()),
            accuracy=avg.mean(),
            seed_sd=avg.std(ddof=1) if len(avg) > 1 else np.nan,
            **{f"seed_{s}": v for s, v in zip(preds, avg)},
        )
        if ref is not None:
            base = np.stack([ref[s] == y for s in preds]).astype(float) * 100
            diff = (base - ok)[:, ix]
            r.update(
                loss_pp=diff.mean(),
                loss_seed_sd=diff.mean(1).std(ddof=1) if len(diff) > 1 else np.nan,
                harm_pct=np.mean(diff > 0) * 100,
                rescue_pct=np.mean(diff < 0) * 100,
            )
            if ix.sum():
                # Resample frames within class and SNR, with all checkpoints kept together.
                q = d[ix].groupby(["label", "snr_db"]).indices
                z = np.zeros(200 if a.smoke else 20000)
                rng = np.random.default_rng(42826)
                for inds in q.values():
                    values, counts = np.unique(
                        diff[:, inds].mean(0), return_counts=True
                    )
                    z += rng.multinomial(len(inds), counts / len(inds), len(z)) @ values
                r.update(
                    zip(
                        ["lo95", "hi95", "upper11"],
                        np.quantile(
                            z / ix.sum(), [0.025, 0.975, 1 - 0.05 / 11], method="higher"
                        ),
                    )
                )
        rows.append(r)
    print(key, round(rows[0]["accuracy"], 4), flush=True)
    return rows


from names48 import NAMES

IDX = GROUPS["EVM"] + GROUPS["MIX"]
EVM_NAMES = [NAMES[i] for i in IDX]
