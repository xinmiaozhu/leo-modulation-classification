"""Rebuild paper tables from archived observations or a fresh full run."""

from pathlib import Path
import numpy as np
import pandas as pd
from pipeline import CFG, ROOT, pick
from evaluate import independent_bounds
from protocol import SEEDS, CAL_SNR
from layout import DIMS

COLS = [str(s) for s in SEEDS]
REF = Path("paper/reference")


def predictions(file, base=None):
    z = pd.read_csv(file)
    if base is not None:
        pd.testing.assert_frame_equal(
            z[["frame_index", "label", "snr_db"]],
            base[["frame_index", "label", "snr_db"]],
            check_dtype=False,
        )
    assert z.frame_index.is_unique and z[COLS].isin(range(7)).all().all()
    return z, z[COLS].values == z.label.values[:, None]


def selection():
    d, oracle = predictions(REF / "screen/validation_oracle_pred.csv.gz")
    assert len(d) == 3500 and pd.crosstab(d.label, d.snr_db).eq(100).all().all()
    times = pd.read_csv(REF / "screen/search.csv").set_index("method")
    rows = []
    for j, (step, nfft) in enumerate(CFG["grids"], 1):
        name = f"g{step}_{nfft}"
        _, correct = predictions(REF / f"screen/validation_{name}_pred.csv.gz", d)
        delta = 100 * (oracle.mean(1) - correct.mean(1))
        loss = {f"loss_{s}": delta[d.snr_db == s].mean() for s in CAL_SNR}
        rates = 1 + int(
            np.ceil((CFG["pilot"]["mu_max"] - CFG["pilot"]["mu_min"]) / step)
        )
        rows.append(
            dict(
                grid=j,
                step=step,
                rates=rates,
                fft=nfft,
                fft_cost=int(rates * nfft * np.log2(nfft)),
                **loss,
                worst_pp=max(loss.values()),
                accuracy_pct=100 * correct.mean(),
                search_ms=times.loc[name, "search_ms"],
            )
        )
    t = pd.DataFrame(rows)
    t["relative_cost_pct"] = 100 * t.fft_cost / t.fft_cost.iloc[2]
    t["selected"] = t.grid == pick(t)
    return t


def descriptors(root):
    def overall(file):
        return pd.read_csv(root / file).set_index("subset").loc["all"]

    latency = (
        pd.read_csv(root / "fir_cpu/latency.csv").query("test=='all'").set_index("dim")
    )
    rows = []
    for n in DIMS:
        flat = overall(f"fir/flat_d{n}_summary.csv").accuracy
        a = np.array(
            [
                [
                    overall(f"confirm/{name}_d{n}_summary.csv")[f"seed_{s}"]
                    for s in SEEDS
                ]
                for name in ["reference", "long", "tv_fast"]
            ]
        ).mean(0)
        rows.append(
            dict(
                dim=n,
                flat_pct=flat,
                multipath_pct=a.mean(),
                seed_sd=a.std(ddof=1),
                extract_ms=latency.loc[n, "descriptor_ms"],
            )
        )
    return pd.DataFrame(rows)


def benchmarks(root):
    timing = root / "timing"
    ref = root == REF
    meta = pd.read_csv(timing / ("models.csv" if ref else "table_vi_grid4.csv"))
    sample = pd.read_csv(timing / "component_times.csv")
    neural = (
        pd.read_csv(timing / "network_times.csv")
        .groupby("method")
        .inference_ms.median()
    )
    rows = []
    curves = []
    base = None
    for r in meta.itertuples():
        n = r.method
        d, ok = predictions(timing / (n + "_pred.csv" + (".gz" if ref else "")), base)
        base = d
        assert len(d) == 7700
        acc = 100 * ok.mean(0)
        front = sample.common_ms + (
            sample.none_ms if n == "tldnn" else sample.zscore_ms
        )
        if n == "proposed":
            front += sample.evm28_ms
        rows.append(
            dict(
                method=n,
                display_label=r.display_label,
                mean_percent=acc.mean(),
                sample_sd_percent=acc.std(ddof=1),
                parameter_count=r.parameter_count,
                estimated_mmacs=r.estimated_mmacs,
                network_cpu_median_ms=neural[n],
                estimated_e2e_ms=front.median() + neural[n],
            )
        )
        curves.append(
            d.assign(accuracy=100 * ok.mean(1))
            .groupby("snr_db")
            .accuracy.mean()
            .reset_index()
            .assign(model=r.display_label)
        )
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def ablation(root):
    if root == REF:
        return pd.read_csv(root / "report/Table_IV.csv")
    rows = []
    for mode in ("no_comp", "cfo_only", "proposed", "oracle"):
        for rep in ("iq_only", "cd_only", "fusion"):
            stage = "iq_only" if rep == "iq_only" else "ablation"
            t = (
                pd.read_csv(root / stage / f"{mode}_{rep}_summary.csv")
                .set_index("subset")
                .loc["all"]
            )
            rows.append(
                dict(
                    mode=mode, representation=rep, mean=t.accuracy, sample_sd=t.seed_sd
                )
            )
    return pd.DataFrame(rows)


def settings():
    """Table I contains protocol constants, including the simulated CFO prior."""
    a, rx, pilot = CFG["scenario"], CFG["receiver"], CFG["pilot"]
    symbols = a["frame_samples"] // rx["samples_per_symbol"]
    return dict(
        **a,
        sample_rate_hz=rx["sample_rate_hz"],
        frame_symbols=symbols,
        pilot_count=len(range(0, symbols, a["pilot_spacing_symbols"])),
        rrc_beta=rx["rrc_beta"],
        rrc_span_symbols=rx["rrc_span"],
        classes=rx["modulations"],
        rate_uniform_hz_s=[pilot["mu_min"], pilot["mu_max"]],
        dcft=CFG["dcft"],
        calibration_snr_db=list(CAL_SNR),
        calibration_frames=len(CAL_SNR)
        * len(rx["modulations"])
        * a["calibration_per_class_snr"],
    )


def publish(ref):
    import json
    from plots import render

    root = REF if ref else ROOT
    out = Path("outputs/paper") / ("reference" if ref else "rerun")
    out.mkdir(exist_ok=True, parents=True)
    (out / "table_i.json").write_text(
        json.dumps(settings(), indent=2) + "\n", encoding="utf-8"
    )
    ii = selection() if ref else pd.read_csv(root / "screen/table_ii.csv")
    if ref:
        with np.load(root / "bootstrap.npz", allow_pickle=False) as draws:
            bounds = independent_bounds(pd.read_csv(root / "holdout.csv.gz"), draws)
    else:
        bounds = independent_bounds(pd.read_csv(root / "holdout/predictions.csv.gz"))
    iii = pd.read_csv(root / "frontends/table_iii.csv")
    iv = ablation(root)
    v = descriptors(root)
    vi, curves = benchmarks(root)
    if ref:
        assert pick(ii) == 4
        assert np.isclose(
            bounds.loc[bounds.snr.isin(CAL_SNR), "upper11_pp"].max(), 1.4914285714
        )
        np.testing.assert_allclose(
            vi.mean_percent.round(2),
            [86.53, 85.33, 86.12, 75.75, 85.38, 81.36, 87.49, 89.77],
        )
        assert len(iv) == 12 and len(iii) == 4
        assert (
            round(vi.set_index("method").loc["tldnn", "sample_sd_percent"], 2) == 1.83
        )
        np.testing.assert_allclose(
            v.multipath_pct.round(2), [63.97, 73.59, 64.78, 72.24, 72.32, 74.74]
        )
    for name, t in [
        ("table_ii", ii),
        ("independent_grid_test", bounds),
        ("table_iii", iii),
        ("table_iv", iv),
        ("table_v", v),
        ("table_vi", vi),
        ("fig10", curves),
    ]:
        t.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
    print("Selected grid:", pick(ii))
    print(vi.to_string(index=False))
    render(root, out, curves)
    print("Results:", out.resolve())
