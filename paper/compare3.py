from core import np, os, p, pd, summary
from pathlib import Path
from src.experiments import carrier_representation as cr
import bench


def dcs(a):
    import dcs_adapter as dc

    a.official = Path("external/DCS-Net/models/model.py")
    cls = dc.get_dcs(a)
    ds = {k: p.read(a, k) for k in ("train", "val", "test")}
    e = ds["train"][2]
    st = dict(mean=e.mean(0), std=e.std(0) + 1e-8)
    ctx = (a, {s: (None, None, st, a.tag) for s in a.seeds}, a.helper, a.dev, None)
    pred = {s: dc.fit(a, ctx, ds, "comp", s, cls) for s in a.seeds}
    summary(a, "dcs_comp", ds["test"][0], pred)


def iq_only(a):
    paths = cr.paths()
    cr.MODES = ("no_comp", "cfo_only", "proposed", "oracle")
    cr.REPS = {"iq_only": cr.REPS["iq_only"]}
    # The combined report is produced after merging all three representations.
    cr.report = lambda paths: None
    cr.train_cells(paths, a.device, False)
    for mode in cr.MODES:
        pred = {}
        for s in a.seeds:
            df = cr.validate_predictions(
                cr.cell_directory(paths, mode, "iq_only", s) / "test.csv", paths
            )
            pred[s] = df.pred.to_numpy()
        d = df.rename(columns={"index": "frame_index"})[
            ["frame_index", "label", "snr_db"]
        ]
        summary(a, mode + "_iq_only", d, pred)


def baseline_rows(a):
    d = pd.read_csv(a.root / "main/iqcdnet_pred.csv")[
        ["frame_index", "label", "snr_db"]
    ]
    rows = []
    for m in [
        "mcnet",
        "satellite_cnn",
        "iqformer",
        "starnet",
        "stfgcn",
        "tldnn",
        "dcs_comp",
        "proposed",
    ]:
        if m in ("proposed", "dcs_comp"):
            z = pd.read_csv(
                a.root
                / (
                    "main/iqcdnet_pred.csv"
                    if m == "proposed"
                    else "dcs/dcs_comp_pred.csv"
                )
            )
            np.testing.assert_array_equal(z[d.columns], d)
            pred = {s: z[str(s)].values for s in a.seeds}
        else:
            pred = {}
            for s in a.seeds:
                file = (
                    Path("outputs/results/dcft_acquisition/protocol_b")
                    / m
                    / f"seed_{s}_test.csv"
                )
                z = (
                    pd.read_csv(file)
                    .sort_values("index")
                    .rename(columns={"index": "frame_index"})
                )
                np.testing.assert_array_equal(z[d.columns], d)
                assert np.all(z.correct == (z.label == z.pred))
                pred[s] = z.pred.values
        assert all(len(y) == 7700 and np.isin(y, range(7)).all() for y in pred.values())
        rows.extend(p.stats(a, m, d, pred))
    return pd.DataFrame(rows)


def timing(a):
    os.environ["IQCD_DCS_CK"] = str(a.root / "dcs/weights/comp/41/best.pt")
    rows = baseline_rows(a)
    p.save(a, "benchmark", rows)
    bench.timing(a)
    table = pd.read_csv(a.dest / "table_v.csv")
    for i, key in table.method.items():
        z = rows[(rows.method == key) & (rows.subset == "all")].iloc[0]
        table.loc[i, ["mean_percent", "sample_sd_percent", "count"]] = [
            z.accuracy,
            z.seed_sd,
            5,
        ]
    p.save(a, "table_v", table)
    p.save(a, "table_vi_grid4", table)
