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
import pipeline, layout, phase, reporting, evaluate, descriptors, core, training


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
    with np.load("data/iqcdnet_sample.npz") as d:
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
    t = reporting.selection()
    assert pipeline.pick(t) == 4
    assert t.rates.tolist() == [101, 51, 51, 26, 26, 14, 14]
    np.testing.assert_allclose(
        t.worst_pp.round(3), [1.486, 1.886, 1.514, 1.829, 2.286, 2.8, 4.371]
    )
    assert pipeline.pick(t.assign(worst_pp=[0, 0, 0, 0, 2, 3, 4])) == 5
    with pytest.raises(ValueError):
        pipeline.pick(t.assign(worst_pp=2.001))


def test_holdout_and_seed_aggregation():
    ref = reporting.REF
    with np.load(ref / "bootstrap.npz", allow_pickle=False) as draws:
        t = evaluate.independent_bounds(pd.read_csv(ref / "holdout.csv.gz"), draws)
    assert round(t[t.snr.isin(phase.CAL_SNR)].upper11_pp.max(), 2) == 1.49
    assert round(t[t.snr == -10].upper11_pp.item(), 2) == 2.19
    v = reporting.descriptors(ref).set_index("dim")
    assert round(v.loc[28, "seed_sd"], 2) == 1.76
    vi, _ = reporting.benchmarks(ref)
    assert vi.mean_percent.round(2).tolist() == [
        86.53,
        85.33,
        86.12,
        75.75,
        85.38,
        81.36,
        87.49,
        89.77,
    ]
    assert round(vi.set_index("method").loc["tldnn", "sample_sd_percent"], 2) == 1.83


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
