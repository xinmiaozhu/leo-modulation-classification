"""Fast checks on the final paper protocol. No external archives or CUDA needed."""

from pathlib import Path
import sys
import json
import h5py
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from src.drc_hoc.dcft_estimator import DCFTConfig, FrFTCaptureConfig
from src.experiments import acquisition_paper, frame_length
from src.models.drc_dualnet import DRCDualNet
import pipeline, layout, phase, reporting, evaluate, descriptors, core, training, gridtools


def test_grid4_defaults():
    assert pipeline.CFG["dcft"] == DCFTConfig().to_dict()
    assert acquisition_paper.estimators()[
        "frft_acquisition"
    ].frft_config == FrFTCaptureConfig(26, 1024)
    for n in (2048, 4096, 8192, 16384):
        ratio = max(1, n / 8192)
        assert frame_length.frontend_settings(n) == dict(
            coarse_mu_step=320 / ratio**2,
            fft_size=1024 * ratio,
            unwrap_centered_cfo=True,
        )
    model = DRCDualNet(**pipeline.CFG["model"])
    assert model.constellation_stream.net[0].in_features == 28
    assert sum(v.numel() for v in model.parameters()) == 93095


def test_online_widths():
    phase.init_features(pipeline.CFG["receiver"])
    a = SimpleNamespace(smoke=True, stamp={"holdout_seed": 12345})
    _, d = gridtools.synthetic(a, 16)
    for i in range(0, 77, 11):
        pi, ps = d["pilot_indices"][i], d["pilot_symbols"][i]
        z = phase.RX.front(d["iq"][i], pi, ps)
        all_scores = phase.RX.vector(48, z, pi, ps)
        for n, idx in layout.COLS.items():
            assert len(idx) == len(set(idx)) == n
            np.testing.assert_array_equal(
                descriptors.vector(phase.RX, n, z, pi, ps), all_scores[idx]
            )


def test_peak_directions():
    rays = list(phase.directions([0, 0.1, 1.2]))
    assert len(rays) == 33
    for h, _, a, b in rays:
        np.testing.assert_allclose(phase.peak(a, b), h)


def test_validation_selection_only():
    budget = pipeline.CFG["budget_pp"]
    t = pd.DataFrame(
        dict(
            grid=[1, 2, 3],
            fft_cost=[400, 200, 100],
            worst_pp=[-0.1, budget, budget + 0.01],
        )
    )
    assert pipeline.pick(t) == 2
    assert pipeline.pick(t.assign(worst_pp=0)) == 3
    with pytest.raises(ValueError):
        pipeline.pick(t.assign(worst_pp=budget + 0.01))


def test_holdout_paired_bounds():
    labels = np.repeat(np.arange(7), 11000)
    frame = pd.DataFrame(
        {"label": labels, "snr": np.tile(np.repeat(np.arange(-10, 21, 3), 1000), 7)}
    )
    for seed in pipeline.p.SEEDS:
        frame[f"oracle_{seed}"] = labels
        frame[f"actual_{seed}"] = labels
    # One of five classifiers always misses at just one SNR. Every resample
    # retains the same error fraction because all frames are paired.
    frame.loc[frame.snr == -7, "actual_41"] = (frame.label + 1) % 7
    bounds = evaluate.independent_bounds(frame)
    expected = np.where(bounds.snr == -7, 20.0, 0.0)
    np.testing.assert_allclose(bounds.loss_pp, expected)
    np.testing.assert_allclose(bounds.upper11_pp, expected)
    with pytest.raises(ValueError):
        evaluate.independent_bounds(frame.iloc[1:])


def test_aggregation_averages_channels_within_each_seed(tmp_path):
    for folder in ["fir", "confirm", "fir_cpu"]:
        (tmp_path / folder).mkdir()
    pd.DataFrame(dict(test="all", dim=layout.DIMS, descriptor_ms=1.0)).to_csv(
        tmp_path / "fir_cpu/latency.csv", index=False
    )
    for n in layout.DIMS:
        pd.DataFrame([dict(subset="all", accuracy=80)]).to_csv(
            tmp_path / f"fir/flat_d{n}_summary.csv", index=False
        )
        for i, name in enumerate(["reference", "long", "tv_fast"]):
            row = {f"seed_{s}": 60 + 10 * i + k for k, s in enumerate(pipeline.p.SEEDS)}
            pd.DataFrame([dict(subset="all", **row)]).to_csv(
                tmp_path / f"confirm/{name}_d{n}_summary.csv", index=False
            )
    result = reporting.descriptors(tmp_path)
    np.testing.assert_allclose(result.multipath_pct, 72.0)
    np.testing.assert_allclose(result.seed_sd, np.std(np.arange(5), ddof=1))


def test_benchmarks_use_current_predictions_and_timings(tmp_path):
    folder = tmp_path / "timing"
    folder.mkdir()
    meta = dict(
        method="proposed", display_label="IQCDNet", parameter_count=5, estimated_mmacs=7
    )
    pd.DataFrame([meta]).to_csv(folder / "table_vi_grid4.csv", index=False)
    pd.DataFrame(dict(common_ms=[1, 2, 3], zscore_ms=1, evm28_ms=2)).to_csv(
        folder / "component_times.csv", index=False
    )
    pd.DataFrame(dict(method="proposed", inference_ms=[1, 2, 6])).to_csv(
        folder / "network_times.csv", index=False
    )
    data = pd.DataFrame(
        dict(
            frame_index=np.arange(7700),
            label=np.repeat(np.arange(7), 1100),
            snr_db=np.tile(np.repeat(np.arange(-10, 21, 3), 100), 7),
        )
    )
    for seed in pipeline.p.SEEDS:
        data[str(seed)] = data.label
    data.loc[data.snr_db == -10, "41"] = (data.label + 1) % 7
    data.to_csv(folder / "proposed_pred.csv", index=False)
    table, curve = reporting.benchmarks(tmp_path)
    np.testing.assert_allclose(curve.accuracy, [80] + [100] * 10)
    np.testing.assert_allclose(table.mean_percent, curve.accuracy.mean())
    assert table.estimated_e2e_ms.item() == 7


def test_generated_pass_folds():
    from src.experiments import elevation_joint as el

    cfg = json.loads((ROOT / "paper/elevation/geometry.json").read_text())
    meta = el.trajectory_metadata(cfg)
    base = el.pass_splits(meta, cfg["seed"])
    for angle in el.ANGLES:
        groups = el.make_fold(base, meta, angle)
        assert len(groups["train"]) == 4200 and len(groups["val"]) == 840
        for subset in ("train", "val", "calibration"):
            assert not np.any(meta["maximum_elevation_deg"][groups[subset]] == angle)
        assert np.all(meta["maximum_elevation_deg"][groups["test"]] == angle)


def test_fit_and_reload(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    a = pipeline.setup("trial", "cpu", 0, 1)
    a.smoke = True
    a.seeds = [41]
    try:
        rng = np.random.default_rng(42)
        data = {
            k: (
                pd.DataFrame({"label": np.arange(14) % 7}),
                rng.normal(size=(14, 2, 512)).astype("f"),
                rng.normal(size=(14, 28)).astype("f"),
            )
            for k in ("train", "val")
        }
        trained = core.fit(a, data)
        loaded = pipeline.load(a, "trial")
        assert trained[41][3] == loaded[41][3]
        _, x, e = data["val"]
        np.testing.assert_array_equal(
            core.infer(a, trained, x, e)[41], core.infer(a, loaded, x, e)[41]
        )
    finally:
        a.scheduler.close()


def test_grid3_training_cache(tmp_path, monkeypatch):
    raw = tmp_path / "raw.h5"
    path = tmp_path / "pilots.h5"
    monkeypatch.setattr(pipeline.p, "RAW", raw)
    with h5py.File(raw, "w") as h:
        h["frame_id"] = [9, 4]
    with h5py.File(path, "w") as h:
        h.attrs["dcft_config_json"] = json.dumps(
            dict(coarse_mu_step_hz_per_s=160, fft_size=1024, unwrap_centered_cfo=False)
        )
        h["pilot_valid"] = [True, True]
        h["frame_id"] = [9, 4]
        h["pilot_fd0_hat"] = np.array([1.1, -0.3], dtype="f")
        h["pilot_mu_hat"] = np.array([-160, -320], dtype="f")
    f, m = pipeline.training_estimates(path, [160, 1024])
    assert f.dtype == m.dtype == np.float32
    with pytest.raises(ValueError, match="grid"):
        pipeline.training_estimates(path, [320, 1024])
    with h5py.File(path, "r+") as h:
        h["frame_id"][:] = [4, 9]
    with pytest.raises(ValueError, match="frame order"):
        pipeline.training_estimates(path, [160, 1024])


def test_grid3_uses_stored_estimates_only_for_training(tmp_path, monkeypatch):
    import prepare

    a = SimpleNamespace(device="cuda", dest=tmp_path)
    calls = []
    ids = {"train": [2, 0], "val": [1]}
    f = np.array([1.125, 1.25, 1.5], dtype="f")
    m = np.array([-160, -320, -480], dtype="f")

    def read(a, split, mode):
        assert mode == "phase"
        return pd.DataFrame({"frame_index": ids[split]}), dict(
            rows=np.asarray(ids[split])
        )

    def encode(a, raw):
        idx = raw["rows"]
        np.testing.assert_array_equal(raw["fh"], f[idx])
        np.testing.assert_array_equal(raw["mh"], m[idx])
        return f[idx, None], m[idx, None]

    def direct(a, raw, grid):
        assert grid == 4
        calls.append(grid)
        idx = raw["rows"]
        return f[idx, None], m[idx, None], {}

    monkeypatch.setattr(prepare, "acquire", lambda *args: calls.append(args))
    monkeypatch.setattr(pipeline, "training_estimates", lambda *args: (f, m))
    monkeypatch.setattr(pipeline.p, "read", read)
    monkeypatch.setattr(pipeline, "encode", encode)
    monkeypatch.setattr(pipeline, "inputs", direct)
    monkeypatch.setattr(core, "fit", lambda a, data: calls.append(tuple(data)))
    pipeline.fit_grid(a, 3)
    assert calls == [
        ("cuda", tmp_path / "training_pilot.h5", 160, 1024),
        ("train", "val"),
    ]
    assert json.loads((tmp_path / "training_inputs.json").read_text())["frames"] == {
        "train": 2,
        "val": 1,
    }
    calls.clear()
    pipeline.fit_grid(a, 4)
    assert calls == [4, 4, ("train", "val")]
