"""Build tables and numerical plots from the current experiment outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
from pipeline import CFG, ROOT, pick
from evaluate import independent_bounds
from protocol import SEEDS, CAL_SNR
from layout import DIMS

COLS = [str(s) for s in SEEDS]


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
    meta = pd.read_csv(timing / "table_vi_grid4.csv")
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
        d, ok = predictions(timing / f"{n}_pred.csv", base)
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


def publish():
    import json
    from plots import render

    root = ROOT
    out = Path("outputs/paper/rerun")
    out.mkdir(exist_ok=True, parents=True)
    (out / "table_i.json").write_text(
        json.dumps(settings(), indent=2) + "\n", encoding="utf-8"
    )
    ii = pd.read_csv(root / "screen/table_ii.csv")
    bounds = independent_bounds(pd.read_csv(root / "holdout/predictions.csv.gz"))
    iii = pd.read_csv(root / "frontends/table_iii.csv")
    iv = ablation(root)
    v = descriptors(root)
    vi, curves = benchmarks(root)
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
