#!/usr/bin/env python
"""Render existing channel-boundary results without regenerating data or training."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.plotting.channel_boundary import plot_channel_boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results")
    parser.add_argument("--output")
    parser.add_argument("--receiver", choices=("unequalized", "pilot_fir"), default="unequalized")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    if args.receiver == "pilot_fir":
        results = "outputs/results/channel_boundary_pilot_fir/neural_accuracy.csv"
        name = "channel_boundary_pilot_fir_accuracy_vs_snr"
    else:
        results = "outputs/channel_boundary_full/neural_accuracy.csv"
        name = "channel_boundary_representative_accuracy_vs_snr"
    output = plot_channel_boundary(
        pd.read_csv(args.results or results), args.output or f"outputs/figures/paper/{name}.pdf",
        dpi=args.dpi, receiver=args.receiver,
    )
    print(f"Saved figure and curve data: {output}")


if __name__ == "__main__":
    main()
