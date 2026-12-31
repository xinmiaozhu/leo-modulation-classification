"""Paper stages. Paths are relative to the project root, never to another campaign."""

from pathlib import Path
from types import SimpleNamespace
import json
import h5py
import numpy as np
import pandas as pd
import torch
import core as c
import phase, parallel, protocol as p, training, gridtools
from layout import COLS
from grid_common import start_pool, stop_pool

CFG = c.jsonread(Path("configs/experiment/iqcdnet.json"))
ROOT = Path("outputs/results/grid4")


def setup(stage, device, workers, jobs):
    helper = c.module("29_validate_feature_degradation.py")
    cfg = CFG["receiver"]
    phase.init_features(cfg)
    a = SimpleNamespace(
        root=ROOT,
        dest=c.folder(ROOT / stage),
        device=device,
        dev=torch.device(device),
        workers=workers,
        jobs=jobs,
        seeds=p.SEEDS,
        smoke=False,
        local=False,
        batch_size=128,
        reps=20000,
        delta=0.02,
        rng=646464,
        stamp={"multipath_seed": 2026122719},
        pool=None,
        cfg=cfg,
        rx=phase.RX,
        helper=helper,
        scheduler=parallel.Scheduler(jobs, device),
        model_config=CFG["model"],
        checkpoint_root=p.DEFAULT_CK,
    )
    a.tag = training.digest(p.PILOT) if p.PILOT.exists() else None
    return a


def load(a, where, dim=28, device=None):
    models = {}
    for s in a.seeds:
        dr = a.root / where / "weights" / str(s)
        meta = c.jsonread(dr / "finished.json")
        mc = meta["model_config"]
        if (
            meta["seed"] != s
            or meta["indices"] != COLS[dim]
            or mc["evm_dim"] != dim
            or meta["features"] != [p.NAMES[i] for i in COLS[dim]]
            or training.digest(dr / "best.pt") != meta["sha256"]
        ):
            raise ValueError(f"Checkpoint identity mismatch in {dr}")
        m = c.DRCDualNet(**mc)
        m.load_state_dict(training.load(dr / "best.pt"), strict=True)
        stats = {k: np.asarray(v, "f") for k, v in meta["evm_stats"].items()}
        for k in ("mean", "std"):
            if stats[k].shape != (dim,) or not np.isfinite(stats[k]).all():
                raise ValueError(f"Bad normalization in {dr}")
        if np.any(stats["std"] <= 0):
            raise ValueError("Nonpositive descriptor scale")
        models[s] = m.to(device or a.dev).eval(), mc, stats, meta["sha256"]
    return models


def inputs(a, raw, grid):
    if grid:
        f, m, detail = gridtools.search(
            gridtools.bank(raw), *CFG["grids"][grid - 1], False
        )
        raw = dict(raw, fh=f, mh=m)
    else:
        detail = {}
    return (*encode(a, raw, oracle=not grid), detail)


def encode(a, raw, *, oracle=False):
    frames = phase.compensated(raw, oracle)
    tasks = (
        (
            frames[i : i + 16],
            raw["pilot_indices"][i : i + 16],
            raw["pilot_symbols"][i : i + 16],
        )
        for i in range(0, len(frames), 16)
    )
    desc = np.vstack(list((a.pool.map if a.pool else map)(phase.descriptors, tasks)))
    iq = c.normalize(np.stack((frames.real, frames.imag), axis=1))
    return iq, desc


def training_estimates(path, grid):
    """Check that the cached estimates follow the raw frame order before indexing."""
    with h5py.File(path) as h, h5py.File(p.RAW) as raw:
        dcft = json.loads(h.attrs["dcft_config_json"])
        if (dcft["coarse_mu_step_hz_per_s"], dcft["fft_size"]) != tuple(grid) or dcft[
            "unwrap_centered_cfo"
        ]:
            raise ValueError("Unexpected training acquisition grid")
        if not np.array_equal(h["frame_id"][:], raw["frame_id"][:]):
            raise ValueError("Training estimates are out of frame order")
        if not h["pilot_valid"][:].all():
            raise ValueError("Invalid training pilot estimate")
        f, m = h["pilot_fd0_hat"][:], h["pilot_mu_hat"][:]
        for values in (f, m):
            if (
                values.shape != raw["frame_id"].shape
                or values.dtype != np.float32
                or not np.isfinite(values).all()
            ):
                raise ValueError("Expected finite float32 carrier estimates per frame")
        return f, m


def fit_grid(a, number):
    # Grid 3 was fitted on the batched CUDA estimates stored by script 06.
    # Screening and the independent Grid 4 refit used the direct FFT search.
    if number == 3:
        from prepare import acquire

        grid = CFG["grids"][2]
        pilot = a.dest / "training_pilot.h5"
        acquire(a.device, pilot, *grid)
        f, m = training_estimates(pilot, grid)
    elif number != 4:
        raise ValueError("Training is defined only for Grids 3 and 4")
    data = {}
    for key in ["train", "val"]:
        d, r = p.read(a, key, "phase")
        if number == 3:
            ids = d.frame_index.to_numpy()
            x, e = encode(a, dict(r, fh=f[ids], mh=m[ids]))
        else:
            x, e, _ = inputs(a, r, number)
        data[key] = d, x, e
    training.write(
        a.dest / "training_inputs.json",
        dict(
            grid=number,
            device=a.device,
            estimator="batched_hdf5" if number == 3 else "direct_fft",
            fingerprint=training.fingerprint(data),
            frames={k: len(v[0]) for k, v in data.items()},
        ),
    )
    c.fit(a, data)


def pick(frame):
    eligible = frame.loc[frame.worst_pp <= CFG["budget_pp"]]
    if eligible.empty:
        raise ValueError("No feasible search grid")
    return int(eligible.sort_values(["fft_cost", "grid"]).iloc[0].grid)


def screen(a):
    models = load(a, "grid3")
    d, r = p.read(a, "val", "phase")
    ids = np.flatnonzero(d.snr_db.isin(p.CAL_SNR))
    d = d.iloc[ids].reset_index(drop=True)
    assert d.shape[0] == 3500 and pd.crosstab(d.label, d.snr_db).eq(100).all().all()
    r = {k: v[ids] for k, v in r.items()}
    rows = []
    for i in range(8):
        x, e, info = inputs(a, r, i)
        pred = c.infer(a, models, x, e)
        c.summary(a, "oracle" if i == 0 else f"grid{i}", d, pred)
        acc = np.mean(
            np.column_stack(list(pred.values())) == d.label.values[:, None], axis=1
        )
        if i == 0:
            oracle = acc
            continue
        delta = 100 * (oracle - acc)
        losses = {f"loss_{s}": float(delta[d.snr_db == s].mean()) for s in p.CAL_SNR}
        rows.append(
            dict(
                grid=i,
                step=info["step"],
                rates=info["nrate"],
                fft=info["nfft"],
                fft_cost=int(info["fft_work"]),
                **losses,
                worst_pp=max(losses.values()),
                accuracy_pct=100 * acc.mean(),
                search_ms=info["search_ms"],
            )
        )
    result = pd.DataFrame(rows)
    result["relative_cost_pct"] = 100 * result.fft_cost / result.fft_cost.iloc[2]
    result["selected"] = result.grid == pick(result)
    p.save(a, "table_ii", result)
    print(result.to_string(index=False))


def main_test(a, quick=False):
    models = load(a, "default")
    if quick:
        with np.load("data/iqcdnet_sample.npz", allow_pickle=False) as sample:
            d = pd.DataFrame(
                dict(
                    frame_index=sample["idx"],
                    label=sample["label"],
                    snr_db=sample["snr_db"],
                )
            )
            r = {k: sample[k] for k in ("iq", "pilot_indices", "pilot_symbols")}
    else:
        d, r = p.read(a, "test", "phase")
    x, e, _ = inputs(a, r, 4)
    pred = c.infer(a, models, x, e)
    if quick:
        for i in range(7):
            y = a.rx.front(r["iq"][i], r["pilot_indices"][i], r["pilot_symbols"][i])
            a.rx.check(y, r["pilot_indices"][i], r["pilot_symbols"][i])
    row = c.summary(a, "iqcdnet", d, pred)
    print("Frames:", len(d), "Mean accuracy (%):", row.accuracy)
    ref = (
        pd.read_csv("paper/reference/timing/proposed_pred.csv.gz")
        .set_index("frame_index")
        .loc[d.frame_index]
    )
    np.testing.assert_array_equal(ref.label, d.label)
    changed = [int(np.count_nonzero(pred[s] != ref[str(s)].values)) for s in a.seeds]
    print("Prediction differences from the archived run by seed:", changed)
    if quick and any(changed):
        raise ValueError("Receiver replay differs from reference")


def run(stage, device, workers, jobs):
    import studies, channels, fir_stages, compare3

    a = setup(stage, device, workers, jobs)
    if stage in (
        "independent",
        "ablation",
        "spacing",
        "timing",
        "phase",
        "frontends",
        "holdout",
    ):
        a.models = load(a, "default")
    if stage in (
        "grid3",
        "screen",
        "default",
        "main",
        "holdout",
        "spacing",
        "channel",
        "fir",
        "confirm",
        "phase",
        "independent",
    ):
        start_pool(a)
    try:
        if stage == "grid3":
            fit_grid(a, 3)
        elif stage == "screen":
            screen(a)
        elif stage == "default":
            selected = pick(pd.read_csv(a.root / "screen/table_ii.csv"))
            if selected != 4:
                raise ValueError(
                    f"Validation selected Grid {selected}, but the paper uses Grid 4. "
                    "Review screen/table_ii.csv and the Grid 3 training inputs before refitting."
                )
            fit_grid(a, 4)
        elif stage in ("main", "smoke"):
            main_test(a, stage == "smoke")
        elif stage == "phase":
            c.calibration(a)
        elif stage == "channel":
            channels.channel(a)
        elif stage in ("fir", "confirm", "fir_cpu"):
            getattr(fir_stages, stage)(a, load)
        elif stage in ("dcs", "iq_only", "timing"):
            getattr(compare3, stage)(a)
        elif stage in ("length", "spacing", "ablation", "elevation", "independent"):
            getattr(studies, stage)(a)
        elif stage in ("frontends", "holdout"):
            import evaluate

            getattr(evaluate, stage)(a)
        else:
            raise ValueError(stage)
    finally:
        a.scheduler.close()
        stop_pool(a)
