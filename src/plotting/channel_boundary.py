"""Single-panel channel-boundary figure in the paper-baseline visual style."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from src.plotting.common import (
    IEEE_TRANS_PALETTE, boxed_legend, format_ieee_axis,
    set_ieee_trans_style, set_panel_aspect_10_9,
)

# Labels read as training channel / test channel. All use the same
# unequalized, carrier-compensated neural receiver; no descriptor-only scores.
CURVES = (
    ("flat", "flat", "Flat / Flat", "black", "o", True),
    ("flat", "reference", "Flat / Static", "gray", "s", False),
    ("reference", "reference", "Static / Static", "red", "^", True),
    ("flat", "long", "Flat / Long", "orange", "D", False),
    ("reference", "long", "Static / Long", "blue", "v", True),
    ("flat", "tv_fast", "Flat / Fast", "purple", "X", True),
    ("tv_slow", "tv_fast", "Slow / Fast", "green", "P", False),
)


def aggregate_curves(neural: pd.DataFrame, *, receiver: str = "unequalized") -> pd.DataFrame:
    required = {"train_condition", "test_condition", "receiver", "snr_db", "seed", "n", "accuracy"}
    missing = required.difference(neural.columns)
    if missing:
        raise ValueError(f"Missing neural result columns: {sorted(missing)}")
    data = neural.loc[neural.snr_db.astype(str) != "all"].copy()
    data = data.loc[data.receiver == receiver]
    for key in ("snr_db", "seed", "n", "accuracy"):
        data[key] = pd.to_numeric(data[key], errors="raise")
    if not np.isfinite(data[["snr_db", "seed", "n", "accuracy"]].to_numpy()).all():
        raise ValueError("Non-finite result values cannot be plotted.")
    if not data.accuracy.between(0, 1).all() or (data.n <= 0).any():
        raise ValueError("Accuracy must be in [0,1] and test counts must be positive.")
    seeds, snrs = sorted(data.seed.unique()), sorted(data.snr_db.unique())
    if not seeds or not snrs:
        raise ValueError("No per-SNR neural results found.")
    rows = []
    counts = {}
    for train, test, label, _, _, _ in CURVES:
        selected = data.loc[(data.train_condition == train) & (data.test_condition == test)
                            & (data.receiver == receiver)]
        if selected.duplicated(["seed", "snr_db"]).any():
            raise ValueError(f"Duplicate seed/SNR rows for {label}")
        if sorted(selected.snr_db.unique()) != snrs:
            raise ValueError(f"Missing SNR points for {label}")
        for snr in snrs:
            group = selected.loc[selected.snr_db == snr]
            if sorted(group.seed.unique()) != seeds or group.n.nunique() != 1:
                raise ValueError(f"Unbalanced or missing seed results for {label} at SNR={snr}")
            count = int(group.n.iloc[0])
            if snr in counts and counts[snr] != count:
                raise ValueError("Curves must use equal test counts at each SNR.")
            counts[snr] = count
            rows.append({"train_condition": train, "test_condition": test,
                         "receiver": receiver, "display_label": label,
                         "snr_db": float(snr), "model_seed_count": len(seeds),
                         "model_seeds": ",".join(str(int(seed)) for seed in seeds),
                         "test_frames_per_seed": count,
                         "accuracy_percent": 100 * group.accuracy.mean(),
                         "seed_std_pp": 100 * group.accuracy.std(ddof=1) if len(seeds) > 1 else 0.})
    return pd.DataFrame(rows)


def plot_channel_boundary(neural: pd.DataFrame, output: str | Path, *, dpi: int = 600,
                          receiver: str = "unequalized") -> Path:
    """Use the exact main-axis typography/geometry of script 41's reference.

    A two-column inset legend fits below the lowest curve without hiding the
    channel-mismatch plateaus. No inset zoom is needed for separated curves.
    """
    table = aggregate_curves(neural, receiver=receiver)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        set_ieee_trans_style()
        fig, ax = plt.subplots(figsize=(3.0, 2.7))
        for train, test, label, color_name, marker, filled in CURVES:
            group = table.loc[(table.train_condition == train) & (table.test_condition == test)].sort_values("snr_db")
            color = IEEE_TRANS_PALETTE[color_name]
            ax.plot(group.snr_db, group.accuracy_percent, label=label,
                    color=color, linestyle="-", linewidth=1.45 if color_name == "green" else 1.15,
                    marker=marker, markersize=3.0,
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=0.75)
        snr = np.sort(table.snr_db.unique())
        ax.set_xticks(snr)
        ax.set_xlim(snr[0] - .5, snr[-1] + .5)
        ax.set_ylim(0., 101.5)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("Classification accuracy (%)")
        format_ieee_axis(ax)
        set_panel_aspect_10_9(ax)
        boxed_legend(ax, loc="lower right", ncol=2, fontsize=8.5,
                     borderaxespad=.12, columnspacing=.65,
                     title="Training / Test", title_fontsize=8.5)
        # The supplied reference additionally crops its 3 x 2.7-inch canvas:
        # CropBox [0, 2.18616, 210.088, 186.769] points. Match the visible page
        # dimensions, laying out labels inside the page instead of clipping
        # a renderer-dependent tight bounding box. Font sizes stay in points.
        page_points = (202.448, 177.815) if receiver == "pilot_fir" else (210.088, 184.58284)
        page_width, page_height = (value / 72 for value in page_points)
        fig.set_size_inches(page_width, page_height)
        fig.tight_layout(pad=.35)
        crop = Bbox.from_bounds(0, 0, page_width, page_height)
        fig.savefig(output, dpi=dpi, bbox_inches=crop, pad_inches=0)
        fig.savefig(output.with_suffix(".png"), dpi=dpi, bbox_inches=crop, pad_inches=0)
        plt.close(fig)
    table.to_csv(output.with_suffix(".csv"), index=False)
    metadata = {
        "metric": "Neural classification accuracy; arithmetic mean across model seeds",
        "receiver": ("carrier-compensated I/Q + 9-tap pilot FIR + exact-mixture descriptor"
                     if receiver == "pilot_fir" else
                     "carrier-compensated I/Q + exact-mixture descriptor, without channel equalization"),
        "legend_convention": "training channel / test channel",
        "channel_names": {"Flat": "flat", "Static": "reference static multipath",
                          "Long": "unseen long-delay multipath", "Slow": "slow time-varying multipath",
                          "Fast": "fast time-varying multipath"},
        "model_seeds": table.model_seeds.iloc[0],
        "canvas_inches": [page_width, page_height], "axes_width_to_height": "10:9",
        "export_page_points": list(page_points),
        "font": "Times New Roman", "axis_label_pt": 10.,
        "x_tick_pt": 8.1, "y_tick_pt": 9., "legend_pt": 8.5,
        "style_reference": "paper_baseline_protocol_a_accuracy_vs_snr.pdf",
        "display": "Seven representative curves; seed standard deviations retained in CSV, not drawn as bands",
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output


def plot_multipath_comparison(results: Path, output: Path, snr_db) -> None:
    """Compare IQCDNet with and without FIR using the same frames and seeds."""
    snr = np.asarray(snr_db, dtype=float)
    curves = []
    for split, label, color, marker in (
        ("static", "Static", "red", "^"),
        ("long", "Long", "blue", "v"),
    ):
        summary = pd.read_csv(results / split / "snr_summary.csv")
        for group, equalized in (("B", False), ("D", True)):
            rows = summary.loc[
                (summary["metric"] == group) & (summary["snr"] != "all")
            ].copy()
            rows["snr"] = pd.to_numeric(rows["snr"], errors="raise")
            rows = rows.sort_values("snr")
            if (not np.array_equal(rows["snr"], snr) or
                    not rows["mean"].between(0, 100).all()):
                raise ValueError(f"Invalid SNR or accuracy values for {split}, group {group}")
            curves.append((label, color, marker, equalized, rows["mean"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    # Visible CropBox dimensions of the manuscript's Fig. 10.
    width, height = 202.448 / 72, 177.815 / 72
    with plt.rc_context():
        set_ieee_trans_style()
        fig, ax = plt.subplots(figsize=(width, height))
        for label, color_key, marker, equalized, accuracy in curves:
            color = IEEE_TRANS_PALETTE[color_key]
            ax.plot(
                snr, accuracy, label=f"{label}, FIR" if equalized else f"{label}, no FIR",
                color=color, linestyle="-" if equalized else "--", linewidth=1.15,
                marker=marker, markersize=3, markeredgewidth=.75,
                markerfacecolor=color if equalized else "white",
            )
        ax.set(
            xticks=snr, xlim=(snr[0] - .5, snr[-1] + .5),
            ylim=(0, 101.5), yticks=np.arange(0, 101, 20),
            xlabel="SNR (dB)", ylabel="Classification accuracy (%)",
        )
        format_ieee_axis(ax)
        set_panel_aspect_10_9(ax)
        boxed_legend(
            ax, loc="lower right", ncol=2, fontsize=8.5, borderaxespad=.12,
            columnspacing=.65, title="Test channel / Equalization", title_fontsize=8.5,
        )
        fig.tight_layout(pad=.35)
        crop = Bbox.from_bounds(0, 0, width, height)
        for extension in (".pdf", ".png"):
            fig.savefig(output.with_suffix(extension), dpi=600, bbox_inches=crop, pad_inches=0)
        plt.close(fig)
