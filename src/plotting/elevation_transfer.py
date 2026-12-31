"""Single-panel elevation-transfer plot using manuscript Fig. 8 styling."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from src.plotting.channel_boundary import CURVES
from src.plotting.common import (PAPER_FONT, IEEE_TRANS_PALETTE, boxed_legend, format_ieee_axis,
                                 set_ieee_trans_style, set_panel_aspect_10_9)

SNR = tuple(range(-10, 21, 3))
ANGLES = (20, 30, 45, 60, 75, 90)


def aggregate_transfer(runs, seeds):
    required = {"held_angle", "seed", "snr_db", "samples", "accuracy_percent"}
    if not required.issubset(runs.columns):
        raise ValueError(f"Missing columns {required.difference(runs.columns)}")
    if runs.duplicated(["held_angle", "seed", "snr_db"]).any():
        raise ValueError("Duplicated angle/seed/SNR cells")
    if not np.isfinite(runs[list(required)].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite results")
    if not runs.accuracy_percent.between(0, 100).all() or not runs.samples.gt(0).all():
        raise ValueError("Invalid accuracies or frame counts")
    if set(runs.held_angle) != set(ANGLES):
        raise ValueError("All six held-out elevations are required")
    for angle in ANGLES:
        a = runs[runs.held_angle == angle]
        if set(a.snr_db) != set(SNR):
            raise ValueError("Exact -10:3:20 dB test grid required, no interpolation or binning")
        for _, g in a.groupby("snr_db"):
            if set(g.seed) != set(seeds) or g.samples.nunique() != 1:
                raise ValueError("Incomplete seeds or inconsistent test samples")
    if runs.samples.nunique() != 1:
        raise ValueError("Unbalanced angle/SNR test support")
    return runs.groupby(["held_angle", "snr_db"]).agg(
        mean_percent=("accuracy_percent", "mean"), sample_sd_percent=("accuracy_percent", "std"),
        seed_count=("seed", "nunique"), samples_per_seed=("samples", "first")).reset_index()


def plot_transfer(runs, output, *, seeds, ymin=0, smoke=False):
    table = aggregate_transfer(runs, seeds)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = 210.088 / 72, 184.58284 / 72
    styles = []
    with plt.rc_context():
        set_ieee_trans_style()
        fig, ax = plt.subplots(figsize=(page_width, page_height))
        inset = ax.inset_axes([.50, .48, .47, .36])
        for angle, reference in zip(ANGLES, CURVES[:6]):
            _, _, _, color_name, marker, filled = reference
            color = IEEE_TRANS_PALETTE[color_name]
            group = table[table.held_angle == angle].sort_values("snr_db")
            label = fr"Rest / ${angle}^\circ$"
            ax.plot(group.snr_db, group.mean_percent, label=label, color=color,
                    linestyle="-", linewidth=1.15, marker=marker, markersize=3,
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=.75)
            inset.plot(group.snr_db, group.mean_percent, color=color, linestyle="-",
                       linewidth=.9, marker=marker, markersize=2,
                       markerfacecolor=color if filled else "white",
                       markeredgecolor=color, markeredgewidth=.55)
            styles.append(dict(held_angle=angle, label=label, color=color, marker=marker, filled=filled))
        ax.set(xlim=(-10.5, 20.5), xticks=SNR, ylim=(ymin, 101.5),
               yticks=np.arange(ymin, 101, 10 if ymin == 50 else 20),
               xlabel="SNR (dB)", ylabel="Classification accuracy (%)")
        format_ieee_axis(ax)
        set_panel_aspect_10_9(ax)
        inset.set(xlim=(-4.3, 2.3), ylim=(82, 100.5), xticks=[-4,-1,2], yticks=[85,90,95,100])
        inset.tick_params(direction="out", labelsize=6.5, length=2, width=.5, pad=1)
        inset.grid(True, color="0.8", linestyle=":", linewidth=.35)
        for spine in inset.spines.values():
            spine.set_linewidth(.6)
        ax.indicate_inset_zoom(inset, edgecolor="0.4", alpha=.65, linewidth=.6)
        boxed_legend(ax, loc="lower right", ncol=2, fontsize=8.5,
                     borderaxespad=.12, columnspacing=.65,
                     title="Training / Test" if not smoke else "Smoke test only", title_fontsize=8.5)
        fig.tight_layout(pad=.35)
        crop = Bbox.from_bounds(0, 0, page_width, page_height)
        for ext in ("pdf", "png"):
            fig.savefig(output.with_suffix("."+ext), dpi=600, bbox_inches=crop, pad_inches=0)
        plt.close(fig)
    table.to_csv(output.with_suffix(".csv"), index=False)
    metadata = dict(style_reference="src/plotting/channel_boundary.py (manuscript Fig. 8)",
        canvas_inches=[page_width, page_height], export_page_points=[210.088,184.58284],
        axes_width_to_height="10:9", font=PAPER_FONT, axis_label_pt=10,
        x_tick_pt=8.1, y_tick_pt=9, legend_pt=8.5, dpi=600, y_limits=[ymin,101.5],
        inset_xlim=[-4.3,2.3], inset_ylim=[82,100.5], inset_tick_pt=6.5,
        exact_snr_db=list(SNR), styles=styles, smoke=smoke,
        points_below_display_range=int((table.mean_percent < ymin).sum()),
        legend_definition="Rest denotes the other five maximum elevations used by that fold. The target angle is absent from training, validation and calibration.",
        caption="Leave-one-elevation-out transfer on an independent fixed-SNR test set. Rest denotes the other five maximum elevations. Curves show mean accuracy across five frozen training seeds. Each model retains its original training normalization and validation-selected checkpoint.")
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {output}. Points below displayed y range: {metadata['points_below_display_range']}")
    return output
