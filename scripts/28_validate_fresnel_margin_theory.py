#!/usr/bin/env python
"""Validate the Fresnel attenuation formula and its finite-sample bound.

This script is a deterministic theory check; it does not use train, validation,
calibration, or test frames.  It compares the closed-form continuous response
with the exact finite-N sum used by the manuscript and records the induced
constant-energy I/Q perturbation radius. Optional waveform validation uses fresh
noise-free frames from the project generator, including fixed pilots, RRC
shaping, and untrimmed frame edges. It is not a classifier error certificate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.physics.gamma_metric import (
    attenuation_near_zero_lower_bound,
    constant_energy_iq_perturbation,
    finite_sample_attenuation_error_bound,
    fresnel_attenuation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=8192)
    parser.add_argument("--gamma-max", type=float, default=8.0)
    parser.add_argument("--gamma-step", type=float, default=0.01)
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument(
        "--output-dir",
        default="outputs/results/theory/fresnel_margin",
    )
    parser.add_argument("--waveform-validation", action="store_true")
    parser.add_argument("--waveform-frames", type=int, default=512)
    parser.add_argument("--waveform-gamma-max", type=float, default=2.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--figure", default="outputs/figures/paper/fresnel_waveform_validation.pdf",
                        help="Output stem; exports separate _a through _d PDF/PNG panels, not a combined figure.")
    parser.add_argument("--panels", nargs="+", choices=list("abcd"), default=list("abcd"),
                        help="Waveform panels to export; defaults to all four.")
    return parser.parse_args()


def waveform_moments(waveforms, gamma, order, rate_sign=1):
    """Raw M_{p,0} per frame, before taking magnitudes or averaging frames.

    No sample centering, pilot removal, edge trimming or matched filtering is
    performed here. Multiplying the empirical position moments by the phase
    factors is exactly equivalent to rotating each waveform before its moment.
    """
    waveforms = np.asarray(waveforms, dtype=np.complex128)
    n = waveforms.shape[1]
    u = np.arange(n, dtype=float) / n
    phase = np.exp(1j * rate_sign * order * np.asarray(gamma)[:, None] * u**2)
    return (waveforms**order) @ phase.T / n


def waveform_iq_radius(waveforms, gamma):
    """Exact energy-weighted perturbation norm, per frame; rate-sign invariant."""
    energy = np.abs(waveforms)**2
    n = energy.shape[1]
    phase = np.asarray(gamma)[:, None] * (np.arange(n, dtype=float) / n)**2
    squared_rotation = 4 * np.sin(phase / 2)**2
    return np.sqrt(np.maximum(0, energy @ squared_rotation.T / energy.sum(axis=1)[:, None]))


def paired_moment_bootstrap(moments, weights):
    """Ratio of ensemble raw moments, NOT a mean of per-frame magnitudes.

    Gamma zero must be column zero. The same resampled frames supply the
    numerator and clean denominator. Bands are pointwise Monte Carlo CIs.
    """
    clean = moments[:, 0]
    denominator = clean.mean()
    if abs(denominator) < 1e-8 * np.mean(np.abs(clean)):
        raise ValueError("Clean ensemble moment is too close to zero to normalize")
    bootstrap_denominator = weights @ clean
    if np.min(np.abs(bootstrap_denominator)) < 1e-8 * abs(denominator):
        raise ValueError("Unstable bootstrap normalization")
    point = moments.mean(axis=0) / denominator
    draws = np.abs((weights @ moments) / bootstrap_denominator[:, None])
    return point, *np.quantile(draws, [0.025, 0.975], axis=0)


def validate_waveforms(args, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    from src.signal.signal_generator import LEOSignalGenerator, SignalSpec
    from src.plotting.common import set_ieee_trans_style, format_ieee_axis

    if args.num_samples % 8 or args.num_samples < 128:
        raise ValueError("Waveform validation requires N >= 128 and divisible by 8")
    if args.waveform_frames < 32 or args.bootstrap_replicates < 100:
        raise ValueError("Use at least 32 frames and 100 bootstrap replicates")
    if args.waveform_gamma_max <= 0:
        raise ValueError("--waveform-gamma-max must be positive")
    n = args.num_samples
    gamma = np.linspace(0, args.waveform_gamma_max, 101)
    u = np.arange(n, dtype=float) / n
    cases = [("BPSK", 2), ("QPSK", 4), ("16QAM", 4)]
    rng = np.random.default_rng(args.seed + 1)
    weights = rng.multinomial(args.waveform_frames,
        np.full(args.waveform_frames, 1 / args.waveform_frames),
        size=args.bootstrap_replicates) / args.waveform_frames
    rows, iq_rows, metrics, configs = [], [], [], []
    set_ieee_trans_style()
    # Four identical square canvases fit side by side at 0.24 textwidth.
    # Fixed page boxes preserve identical scaling when included in LaTeX.
    panel_size = (2.65, 2.65)
    figures, axes = [], []
    for _ in range(4):
        panel, axis = plt.subplots(figsize=panel_size)
        panel.subplots_adjust(left=0.22, right=0.98, bottom=0.21, top=0.96)
        figures.append(panel)
        axes.append(axis)

    with threadpool_limits(limits=1):
        for case_index, (modulation, order) in enumerate(cases):
            spec = SignalSpec(modulation=modulation, num_symbols=n // 8,
                samples_per_symbol=8, sample_rate_hz=200000,
                rrc_beta=0.35, rrc_span=8, target_num_samples=n,
                pilot_enabled=True, pilot_pattern="comb", pilot_interval_symbols=16,
                pilot_guard_symbols=0, pilot_modulation="QPSK",
                pilot_symbol_mode="pn", pilot_seed=2026)
            configs.append(spec.to_dict())
            gen = LEOSignalGenerator(modulations=[modulation],
                rng=np.random.default_rng(args.seed + 100 + case_index))
            waveforms = np.stack([gen.generate_clean_baseband(spec)[0]
                                  for _ in range(args.waveform_frames)])
            continuous = np.asarray(fresnel_attenuation(gamma, k=order))
            finite = np.exp(1j * order * gamma[:, None] * u**2).mean(axis=1)
            ax = axes[case_index]
            ax.plot(gamma, np.abs(continuous), color="black", label="Fresnel", lw=1.15)
            ax.plot(gamma, np.abs(finite), linestyle="none", marker="o", markevery=10,
                color="0.45", markerfacecolor="white", label="Finite sum", markersize=3.2)
            # Same inset and difference scale in all three moment panels.
            # BPSK's inset sits above its lower-left legend, below the response.
            inset_position = [0.16, 0.39, 0.35, 0.20] if case_index == 0 else [0.46, 0.73, 0.35, 0.20]
            difference_ax = ax.inset_axes(inset_position)
            difference_ax.axhline(0, color="0.4", lw=0.6)
            difference_ax.plot(gamma, np.abs(finite)-np.abs(continuous), color="0.4", lw=0.7)
            difference_ax.set_title("Magnitude minus Fresnel", fontsize=8.4, pad=2)
            difference_ax.set(xlim=(0, gamma[-1]), ylim=(-0.012, 0.012),
                xticks=[0, gamma[-1]], yticks=[-0.01, 0.01])
            difference_ax.tick_params(labelsize=8.2, length=2, pad=1)
            # Right-side inset ticks avoid the BPSK response below its left edge.
            difference_ax.yaxis.tick_right()
            for spine in difference_ax.spines.values():
                spine.set_linewidth(0.5)
            for sign, color, style in [(1, "#D55E00", "-"), (-1, "#1677C8", "--")]:
                moments = waveform_moments(waveforms, gamma, order, sign)
                response, low, high = paired_moment_bootstrap(moments, weights)
                ax.fill_between(gamma, low, high, color=color, alpha=0.13, linewidth=0)
                sign_label = ('+' if sign == 1 else '-') + ('rate' if case_index == 0 else '')
                ax.plot(gamma, np.abs(response), color=color, linestyle=style,
                    label=f"Waveform ({sign_label})", lw=1.0)
                if difference_ax is not None:
                    difference_ax.plot(gamma, np.abs(response)-np.abs(continuous),
                        color=color, linestyle=style, lw=0.85)
                    difference_ax.fill_between(gamma, low-np.abs(continuous),
                        high-np.abs(continuous), color=color, alpha=0.13, linewidth=0)
                reference = continuous if sign == 1 else continuous.conj()
                finite_signed = finite if sign == 1 else finite.conj()
                for j, g in enumerate(gamma):
                    rows.append(dict(modulation=modulation, moment_order=order, rate_sign=sign,
                        gamma=g, finite_real=finite_signed[j].real, finite_imag=finite_signed[j].imag,
                        fresnel_real=reference[j].real, fresnel_imag=reference[j].imag,
                        waveform_real=response[j].real, waveform_imag=response[j].imag,
                        waveform_magnitude=abs(response[j]), ci95_low=low[j], ci95_high=high[j]))
                metrics.append(dict(modulation=modulation, order=order, rate_sign=sign,
                    clean_moment_real=float(moments[:, 0].mean().real),
                    clean_moment_imag=float(moments[:, 0].mean().imag),
                    max_finite_fresnel_complex_error=float(np.max(abs(finite - continuous))),
                    max_waveform_fresnel_complex_error=float(np.max(abs(response - reference))),
                    max_waveform_fresnel_magnitude_error=float(np.max(abs(abs(response)-abs(reference)))),
                    max_ci95_width=float(np.max(high - low))))
            ax.set_ylabel("Normalized moment magnitude", fontsize=10.5)
            ax.set_ylim(0, 1.05)
            ax.set_yticks(np.arange(0, 1.01, 0.2))

            if modulation == "16QAM":
                radius = waveform_iq_radius(waveforms, gamma)
                mean_radius = radius.mean(axis=0)
                low, high = np.quantile(weights @ radius, [0.025, 0.975], axis=0)
                continuous_radius = constant_energy_iq_perturbation(gamma)
                finite_radius = np.sqrt(np.mean(4*np.sin(gamma[:, None]*u**2/2)**2, axis=1))
                ax_iq = axes[3]
                ax_iq.plot(gamma, continuous_radius, color="black", lw=1.15, label="Fresnel")
                ax_iq.plot(gamma, finite_radius, linestyle="none", marker="o", markevery=10,
                    color="0.45", markerfacecolor="white", markersize=3.2, label="Finite sum")
                ax_iq.fill_between(gamma, low, high, color="#D55E00", alpha=0.13, linewidth=0)
                ax_iq.plot(gamma, mean_radius, color="#D55E00", lw=1.0, label="Waveform")
                ax_iq.set_ylabel(r"Normalized radius $r_{\rm IQ}$", fontsize=10.5)
                iq_ymax = max(0.9, np.ceil(float(np.max(high))*1.05*10)/10)
                ax_iq.set_ylim(0, iq_ymax)
                ax_iq.set_yticks(np.linspace(0, iq_ymax, 4))
                for j, g in enumerate(gamma):
                    iq_rows.append(dict(gamma=g, fresnel_radius=continuous_radius[j],
                        finite_constant_energy_radius=finite_radius[j],
                        waveform_mean_radius=mean_radius[j], ci95_low=low[j], ci95_high=high[j]))
                # Independent direct computation checks the energy identity on actual samples.
                direct = np.linalg.norm(waveforms[:8]*(np.exp(1j*gamma[-1]*u**2)-1),axis=1) / np.linalg.norm(waveforms[:8],axis=1)
                np.testing.assert_allclose(radius[:8,-1],direct,rtol=1e-12,atol=1e-12)
            print(f"Waveform validation: {modulation}, {args.waveform_frames} frames", flush=True)

    for ax in axes:
        ax.set_xlabel(r"Residual severity $\gamma$", fontsize=10.5, labelpad=3)
        ax.set_xlim(0, gamma[-1])
        ax.set_xticks([0, gamma[-1]/2, gamma[-1]])
        format_ieee_axis(ax)
        ax.tick_params(labelsize=9.2, length=2.5, pad=2)
        legend_location = "lower right" if ax is axes[3] else "lower left"
        ax.legend(loc=legend_location,
            fontsize=8.6, frameon=True, framealpha=1, edgecolor="0.75",
            borderpad=0.25, labelspacing=0.14, handlelength=1.3,
            handletextpad=0.4, borderaxespad=0.25)
    figure = ROOT / args.figure
    figure.parent.mkdir(parents=True, exist_ok=True)
    from matplotlib.transforms import Bbox
    panel_paths = []
    for suffix, panel in zip("abcd", figures):
        if suffix not in args.panels:
            plt.close(panel)
            continue
        path = figure.with_name(f"{figure.stem}_{suffix}.pdf")
        for extension in (".pdf", ".png"):
            panel.savefig(path.with_suffix(extension), dpi=600,
                bbox_inches=Bbox.from_bounds(0, 0, *panel_size), pad_inches=0)
        panel_paths.append(path)
        plt.close(panel)
    pd.DataFrame(rows).to_csv(output_dir / "waveform_moment_validation.csv", index=False)
    pd.DataFrame(iq_rows).to_csv(output_dir / "waveform_iq_validation.csv", index=False)
    summary = dict(seed=args.seed, frames_per_modulation=args.waveform_frames,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap="Paired frame resampling; pointwise 95% Monte Carlo confidence intervals, not frame prediction bands",
        gamma_range=[0, args.waveform_gamma_max], gamma_points=len(gamma),
        moment_definition="abs(mean over frames and sample positions of x**p / mean over frames and positions of s**p)",
        iq_definition="Mean of per-frame exact normalized perturbation norms; invariant to rate sign",
        simulation="Fresh noise-free transmit waveforms, fixed PN pilots, RRC shaping, all edge samples retained; CFO zero",
        scope="No fading, AWGN, timing error, or phase noise; does not validate 48-D descriptors, cumulant estimator expectations, or classifier bounds",
        generator="src.signal.signal_generator.LEOSignalGenerator.generate_clean_baseband",
        configs=configs, metrics=metrics,
        figures=[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in panel_paths],
        figure_layout=dict(panel_inches=list(panel_size), png_dpi=600,
            manuscript_layout="1 x 4, each panel at 0.24 textwidth",
            titles=False, legends="a/b/c lower left; d lower right; all inside axes",
            moment_ylim=[0, 1.05], iq_ylim=[0, float(iq_ymax)],
            difference_insets="a above lower-left legend; b/c upper right; identical [-0.012, 0.012] limits; none for d",
            inset_size_axes_fraction=[0.35, 0.20], inset_title_font_pt=8.4, inset_tick_font_pt=8.2))
    (output_dir / "waveform_validation_summary.json").write_text(json.dumps(summary, indent=2)+"\n",encoding="utf-8")
    for path in panel_paths:
        print(f"Saved: {path}", flush=True)


def main() -> None:
    args = parse_args()
    if args.num_samples < 2:
        raise ValueError("--num-samples must be at least 2.")
    if args.gamma_max <= 0.0 or args.gamma_step <= 0.0:
        raise ValueError("The gamma range must be positive.")

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    gamma = np.arange(0.0, args.gamma_max + 0.5 * args.gamma_step, args.gamma_step)
    u = np.arange(args.num_samples, dtype=np.float64) / float(args.num_samples)
    rows: list[dict[str, float | int]] = []
    maximum_ratio = 0.0

    for k in args.orders:
        continuous = np.asarray(fresnel_attenuation(gamma, k=k))
        finite = np.asarray(
            [np.mean(np.exp(1j * float(k) * value * u**2)) for value in gamma]
        )
        error = np.abs(finite - continuous)
        bound = np.asarray(
            finite_sample_attenuation_error_bound(
                gamma,
                k=k,
                num_samples=args.num_samples,
            )
        )
        positive = bound > 0.0
        if np.any(positive):
            maximum_ratio = max(maximum_ratio, float(np.max(error[positive] / bound[positive])))
        lower = np.asarray(attenuation_near_zero_lower_bound(gamma, k=k))
        for index, value in enumerate(gamma):
            rows.append(
                {
                    "gamma": float(value),
                    "k": int(k),
                    "fresnel_real": float(np.real(continuous[index])),
                    "fresnel_imag": float(np.imag(continuous[index])),
                    "fresnel_magnitude": float(np.abs(continuous[index])),
                    "finite_real": float(np.real(finite[index])),
                    "finite_imag": float(np.imag(finite[index])),
                    "finite_error": float(error[index]),
                    "finite_error_bound": float(bound[index]),
                    "near_zero_lower_bound": float(lower[index]),
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "fresnel_finite_n_validation.csv", index=False)
    iq_table = pd.DataFrame(
        {
            "gamma": gamma,
            "constant_energy_iq_perturbation": constant_energy_iq_perturbation(gamma),
        }
    )
    iq_table.to_csv(output_dir / "iq_perturbation_radius.csv", index=False)

    summary = {
        "num_samples": int(args.num_samples),
        "orders": [int(value) for value in args.orders],
        "gamma_min": 0.0,
        "gamma_max": float(args.gamma_max),
        "gamma_step": float(args.gamma_step),
        "maximum_finite_error": float(table["finite_error"].max()),
        "maximum_error_to_bound_ratio": float(maximum_ratio),
        "all_finite_errors_within_bound": bool(
            np.all(table["finite_error"] <= table["finite_error_bound"] + 1e-12)
        ),
        "outputs": {
            "attenuation": str((output_dir / "fresnel_finite_n_validation.csv").relative_to(ROOT)),
            "iq_radius": str((output_dir / "iq_perturbation_radius.csv").relative_to(ROOT)),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.waveform_validation:
        validate_waveforms(args, output_dir)


if __name__ == "__main__":
    main()
