from pathlib import Path

"""Regenerate the numerical figures by their published numbers."""
import sys, subprocess
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.plotting.channel_boundary import CURVES


def render(root, out, curves):
    def run(script, *args):
        subprocess.run(
            [sys.executable, "-B", "scripts/" + script, *map(str, args)], check=True
        )

    import shutil

    for diagram in Path("paper/diagrams").glob("*.pdf"):
        shutil.copyfile(diagram, out / diagram.name)
    run(
        "27_validate_leo_orbit_geometry.py",
        "--output",
        out / "fig01.pdf",
        "--table-output",
        out / "orbit.csv",
    )
    run(
        "28_validate_fresnel_margin_theory.py",
        "--replot-from",
        root / "fresnel",
        "--figure",
        out / "fig04.pdf",
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "pdf.fonttype": 42,
            "lines.linewidth": 1.05,
            "lines.markersize": 3,
        }
    )

    def chart(y):
        fig, ax = plt.subplots(figsize=(3.55, 2.68), layout="constrained")
        ax.set(xlabel="SNR (dB)", ylabel=y)
        ax.grid(ls=":", lw=0.45)
        ax.tick_params(direction="in")
        return fig, ax

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)

    def summary(stage, name):
        t = pd.read_csv(root / stage / (name + "_summary.csv"))
        t = t[t.subset.str.startswith("snr_")].copy()
        t["snr_db"] = t.subset.str[4:].astype(float)
        return t.sort_values("snr_db")

    def accuracy(name, series, zoom=False):
        fig, ax = chart("Accuracy (%)")
        series = list(series)
        for i, (label, t) in enumerate(series):
            t = t.sort_values("snr_db")
            ax.plot(
                t.snr_db,
                t.accuracy,
                marker="os^DvXP*"[i],
                ls="--" if i % 2 else "-",
                markerfacecolor="white",
                label=label,
            )
        ax.set(xticks=range(-10, 21, 3), ylim=(0, 104), xlim=(-10.7, 20.7))
        ax.legend(
            loc="lower right", fontsize=6.6, ncol=2, handlelength=1.8, columnspacing=0.9
        )
        if zoom:
            axin = ax.inset_axes([0.46, 0.38, 0.5, 0.37])
            for line in ax.lines:
                axin.plot(
                    *line.get_data(),
                    marker=line.get_marker(),
                    ls=line.get_linestyle(),
                    color=line.get_color(),
                    ms=2.5,
                    markerfacecolor="white",
                )
            axin.set(xlim=(-4, 5), ylim=(70, 101), xticks=[-4, -1, 2, 5])
            axin.tick_params(labelsize=6, direction="in", pad=1)
            axin.grid(ls=":", lw=0.4)
            ax.indicate_inset_zoom(axin, edgecolor="0.4", lw=0.6)
        save(fig, name)

    cal = pd.read_csv(root / "phase/calibration.csv").query("seed=='fixed_mean'")
    t = pd.read_csv(root / "phase/phase_summary.csv")
    t["snr_db"] = pd.to_numeric(t.snr_db, errors="coerce")
    x = cal.merge(t, on="snr_db", validate="one_to_one")
    fig, ax = chart("Phase error (rad)")
    for col, mark, label in [
        ("B_rad_p95", "s", r"P95 of $B_\phi$"),
        ("H_rad_p95", "o", r"P95 of $H_\phi$"),
        ("H_star_rad", "^", r"Tolerance $h^\star$"),
    ]:
        ax.plot(x.snr_db, x[col], marker=mark, label=label)
    ax.set_xticks(x.snr_db)
    ax.legend()
    save(fig, "fig05a")
    t = (
        pd.read_csv(root / "phase/paired_summary.csv")
        .query("seed=='fixed_mean'")
        .copy()
    )
    t["snr_db"] = pd.to_numeric(t.snr_db, errors="coerce")
    t = t.dropna(subset=["snr_db"])
    fig, ax = chart("Accuracy loss (pp)")
    ax.errorbar(
        t.snr_db,
        t.loss_pp,
        yerr=[t.loss_pp - t.ci95_low_pp, t.ci95_high_pp - t.loss_pp],
        fmt="o-",
        mfc="white",
        capsize=2,
        label="Mean and 95% CI",
    )
    ax.plot(
        t.snr_db,
        t.ucb_bonf11_pp,
        "^",
        mfc="white",
        label="Simultaneous 95% upper bound",
    )
    ax.axhline(2, ls="--", color="k", label="2 pp budget")
    ax.set_xticks(t.snr_db)
    ax.legend(fontsize=6.3)
    save(fig, "fig05b")
    dense = pd.read_csv(root / "fine/accuracy.csv")
    lines = []
    for n in (2048, 4096, 8192, 16384):
        coarse = summary("length", f"n{n}")
        fine = dense[dense.N == n].rename(columns={"accuracy_pct": "accuracy"})
        assert sorted(fine.snr_db) == list(range(-4, 6))
        merged = pd.concat(
            [coarse[~coarse.snr_db.between(-4, 5)], fine], ignore_index=True
        )
        lines.append((f"$N={n}$", merged))
    accuracy("fig06", lines, True)
    accuracy(
        "fig07",
        [(f"$D_p={s}$", summary("spacing", f"dp{s}")) for s in (8, 12, 16, 20, 24, 32)],
        True,
    )
    t = pd.read_csv(root / "report/fig8.csv")
    for mode, g in t.groupby("mode"):
        fig, ax = plt.subplots(figsize=(2.2, 2.2), layout="constrained")
        ax.scatter(g.in_phase, g.quadrature, s=3, alpha=0.65)
        ax.set(
            xlabel="In-phase",
            ylabel="Quadrature",
            aspect="equal",
            xlim=(-2, 2),
            ylim=(-2, 2),
        )
        ax.grid(ls=":", lw=0.4)
        save(fig, "fig08_" + mode)
    accuracy(
        "fig09",
        pd.read_csv(root / "independent/fig8.csv").groupby("modulation", sort=False),
    )
    accuracy("fig10", curves.groupby("model", sort=False))
    for mode, suffix in [("unequalized", "a"), ("pilot_fir", "b")]:
        accuracy(
            "fig11" + suffix,
            [
                (label, summary("channel", f"{mode}_{train}_{test}"))
                for train, test, label, *_ in CURVES
            ],
        )
    accuracy(
        "fig12",
        [
            (str(n) + "°", summary("elevation", f"el{n}"))
            for n in (20, 30, 45, 60, 75, 90)
        ],
    )
