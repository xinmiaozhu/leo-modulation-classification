#!/usr/bin/env python
"""Validate the Fresnel attenuation formula and its finite-sample bound.

Pass --replot-from outputs/fig4_g43/results to draw Fig. 4 from saved data only.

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

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-samples", type=int, default=8192)
    parser.add_argument("--gamma-max", type=float, default=43.0)
    parser.add_argument("--gamma-step", type=float, default=0.01)
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 2, 4, 6])
    parser.add_argument(
        "--output-dir",
        default="outputs/results/theory/fresnel_margin",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--waveform-validation", action="store_true")
    mode.add_argument("--replot-from", type=Path, metavar="RESULTS_DIR",
                      help="Only read saved gamma 0..43 waveform CSVs; no simulation or fitting.")
    parser.add_argument("--waveform-frames", type=int, default=512)
    parser.add_argument("--waveform-gamma-max", type=float, default=43.0)
    parser.add_argument("--waveform-gamma-step", type=float, default=0.02,
                        help="Uniform spacing for Fig. 4, including both endpoints.")
    parser.add_argument("--blas-threads", type=int, default=4)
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
    # Limit peak memory without changing the paired frame ensemble.
    powers = waveforms**order
    out = np.empty((len(waveforms), len(gamma)), dtype=complex)
    for sl in blocks(gamma):
        phase = np.exp(1j * rate_sign * order * np.asarray(gamma)[sl, None] * u**2)
        out[:, sl] = (powers @ phase.T) / n
    return out


def waveform_iq_radius(waveforms, gamma):
    """Exact energy-weighted perturbation norm, per frame; rate-sign invariant."""
    energy = np.abs(waveforms)**2
    n = energy.shape[1]
    u2 = (np.arange(n, dtype=float) / n)**2
    total = energy.sum(axis=1)[:, None]
    out = np.empty((len(waveforms), len(gamma)))
    for sl in blocks(gamma):
        rotations = 4 * np.sin(np.asarray(gamma)[sl, None] * u2 / 2)**2
        out[:, sl] = np.sqrt(np.maximum(0, (energy @ rotations.T) / total))
    return out


def blocks(gamma):
    for start in range(0, len(gamma), 128):
        yield slice(start, min(start + 128, len(gamma)))


def finite_curve(gamma, u, order):
    return np.concatenate([np.exp(1j * order * gamma[sl, None] * u**2).mean(axis=1)
                           for sl in blocks(gamma)])


def plot_from_tables(args, folder):
    """Plot saved fields only. No waveform simulation, new bootstrap or interpolation."""
    import hashlib
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox
    from matplotlib.patches import Rectangle
    from matplotlib import font_manager as fm

    for path in (ROOT / "fonts").glob("*.ttf"):
        fm.fontManager.addfont(str(path))
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False, "axes.linewidth": 0.7, "font.size": 10.,
        "path.simplify": False, "legend.framealpha": 1., "grid.alpha": .65})
    paths = [folder / f"waveform_{kind}_validation.csv" for kind in ("moment", "iq")]
    moments, iq = (pd.read_csv(p, float_precision="round_trip") for p in paths)
    grid = iq.gamma.to_numpy()
    if len(grid) < 2 or grid[0] != 0 or not np.all(np.diff(grid) > 0):
        raise ValueError("Expected a strictly increasing grid starting at zero.")
    xmax = float(grid[-1])
    if args.replot_from and (len(grid) != 2151 or
            not np.allclose(grid, np.linspace(0,43,2151), rtol=0, atol=1e-10)):
        raise ValueError("Use the [0,43] CSVs with step 0.02. The old 101-point run cannot be extended by plotting.")
    cases = [("BPSK", 2), ("QPSK", 4), ("16QAM", 4), ("16QAM", None)]
    if len(moments) != 6 * len(grid):
        raise ValueError("Incomplete or duplicated moment data.")
    out = ROOT / args.figure
    latex = out.parent / "latex"
    latex.mkdir(exist_ok=True, parents=True)
    panel_size = (2.65, 2.65)
    crop = {"a": (10.5062, 13.6956, 189.355, 184.796),
            "b": (10.5062, 13.6956, 189.111, 184.796),
            "c": (10.5, 13.8, 189., 184.8),
            "d": (9.75575, 13.6956, 189.111, 187.798)}
    meta = dict(panel_inches=list(panel_size), png_dpi=600, main_gamma=[0,xmax],
                inset_gamma=[0,xmax], gamma_points=len(grid), latex_crop_boxes_bp=crop,
                legends="a/b/c upper right; d lower right", smoothing=False,
                error="signed difference from Fresnel, same subtraction on both confidence limits",
                source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                panels={})
    output_paths = []
    error_rows = []
    for letter,(mod,order) in zip("abcd", cases):
        if letter not in args.panels:
            continue
        is_iq = order is None
        group = []
        for sign in ([0] if is_iq else [1,-1]):
            if is_iq:
                t = iq
                ref = t.fresnel_radius.to_numpy()
                finite = t.finite_constant_energy_radius.to_numpy()
                y = t.waveform_mean_radius.to_numpy()
            else:
                t = moments[(moments.modulation==mod) & (moments.rate_sign==sign) &
                            (moments.moment_order==order)].sort_values("gamma")
                ref = np.hypot(t.fresnel_real, t.fresnel_imag).to_numpy()
                finite = np.hypot(t.finite_real, t.finite_imag).to_numpy()
                y = t.waveform_magnitude.to_numpy()
                np.testing.assert_allclose(y, np.hypot(t.waveform_real, t.waveform_imag), atol=1e-12, rtol=0)
            np.testing.assert_allclose(grid, t.gamma, atol=1e-12, rtol=0)
            lo,hi = t.ci95_low.to_numpy(), t.ci95_high.to_numpy()
            if not np.isfinite([y,lo,hi,ref,finite]).all() or (hi<lo).any():
                raise ValueError(f"Invalid measurements or confidence interval in panel {letter}")
            if group:
                np.testing.assert_allclose(ref, reference, rtol=0, atol=1e-12)
                np.testing.assert_allclose(finite, discrete, rtol=0, atol=1e-12)
            else:
                reference,discrete = ref,finite
            group.append((sign, y, lo, hi))
            error_rows.append(pd.DataFrame(dict(panel=letter, gamma=grid, rate_sign=sign,
                finite_minus_fresnel=finite-ref, waveform_minus_fresnel=y-ref,
                error_ci95_low=lo-ref, error_ci95_high=hi-ref)))

        fig,ax = plt.subplots(figsize=panel_size)
        fig.subplots_adjust(left=.22, right=.958, bottom=.21, top=.96)
        ax.set_axisbelow(True)
        ax.grid(True, color=".72", linestyle="-.", linewidth=.4)
        ax.tick_params(direction="out", top=False, right=False, width=.7, labelsize=9.2, length=2.5, pad=2)
        ax.set_xlabel(r"Residual severity $\gamma$", fontsize=10.5, labelpad=3)
        ax.set_ylabel(r"Normalized radius $r_{\rm IQ}$" if is_iq else "Normalized moment magnitude", fontsize=10.5)
        ymax = max(.9, np.ceil(group[0][3].max()*1.05*10)/10) if is_iq else 1.05
        ax.set(xlim=(0,xmax), ylim=(0,ymax),
               xticks=[0,10,20,30,43] if xmax==43 else np.linspace(0,xmax,5),
               yticks=np.linspace(0,ymax,4) if is_iq else np.arange(0,1.01,.2))
        ax.plot(grid, reference, color="black", label="Fresnel", lw=1.15)
        ax.plot(grid, discrete, ls="none", marker="o", color=".45", mfc="white",
                markevery=max(1, (len(grid)-1)//9), ms=3.2, label="Finite sum")
        # Isolate tick text and inset caption from the main grid.
        box = [.335,.353,.62,.255] if not is_iq else [.305,.356,.65,.285]
        ax.add_patch(Rectangle((box[0]-.179,box[1]-.074),box[2]+.218,box[3]+.149,
                               transform=ax.transAxes,fc="white",ec="none",zorder=1.7))
        inset = ax.inset_axes(box)
        inset.set_title("Radius minus Fresnel" if is_iq else "Magnitude minus Fresnel",
                        fontsize=8.4, pad=2.5)
        inset.axhline(0, color=".68", lw=.5)
        inset.plot(grid,discrete-reference,color=".4",lw=.60)
        inset.tick_params(labelsize=8.2, length=2, pad=1, width=.55)
        for edge in inset.spines.values():
            edge.set_linewidth(.55)
        limit = .002 if is_iq else .015
        peaks = {}
        for sign,y,low,high in group:
            color,style = ("#1677C8","--") if sign < 0 else ("#D55E00","-")
            label = "Waveform" if is_iq else ("Waveform (+)" if sign>0 else "Waveform (-)")
            for axis,baseline,lw in [(ax,0.,.8),(inset,reference,.68)]:
                axis.fill_between(grid,low-baseline,high-baseline,color=color,alpha=.13,lw=0)
                axis.plot(grid,y-baseline,color=color,ls=style,lw=lw,label=label)
            delta = np.abs(y-reference)
            j = int(delta.argmax())
            peaks[label] = {"max_abs_error":float(delta[j]), "gamma":float(grid[j]),
                            "ci_half_width_at_peak":float((high[j]-low[j])/2)}
            extent = float(np.max(np.abs([low-reference,high-reference,y-reference,discrete-reference])))
            if extent>limit:
                limit = float(np.ceil(1.05*extent*1000)/1000)
        inset.set(xlim=(0,xmax),ylim=(-limit,limit),xticks=[0,20,43] if xmax==43 else [0,xmax/2,xmax],
                  yticks=[-limit,0,limit],yticklabels=[f"-{limit:.3f}","0",f"{limit:.3f}"])
        ax.legend(loc="lower right" if is_iq else "upper right", fontsize=8.6,frameon=True,
                  framealpha=1,edgecolor=".75",borderpad=.25,labelspacing=.14,handlelength=1.3,
                  handletextpad=.4,borderaxespad=.25)
        for axis in (ax,inset):
            assert tuple(axis.get_xlim()) == (0,xmax)
            for line in axis.lines:
                if line.get_label().startswith("Waveform"):
                    np.testing.assert_array_equal(line.get_xdata(),grid)
        meta["panels"][letter] = dict(inset_ylim=[-limit,limit],main_ylim=[0,float(ymax)],peaks=peaks)
        path = out.with_name(f"{out.stem}_{letter}.pdf")
        for ext in (".pdf",".png"):
            fig.savefig(path.with_suffix(ext),dpi=600,bbox_inches=Bbox.from_bounds(0,0,*panel_size),pad_inches=0)
        pdf = latex / f"fig4({letter}).pdf"
        fig.savefig(pdf, dpi=600, bbox_inches=Bbox.from_extents(*(x/72 for x in crop[letter])),pad_inches=0)
        plt.close(fig)
        output_paths.append(path)
        print(f"Saved {pdf.name}: {len(grid)} points, both x axes [0,{xmax:g}]",flush=True)
    pd.concat(error_rows,ignore_index=True).to_csv(out.parent/"fig4_errors.csv",index=False)
    (out.parent/"fig4_plot_summary.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(f"Completed Fig. 4: {latex}", flush=True)
    return output_paths, meta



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
    from src.physics.gamma_metric import constant_energy_iq_perturbation, fresnel_attenuation
    from threadpoolctl import threadpool_limits
    from src.signal.signal_generator import LEOSignalGenerator, SignalSpec

    if args.num_samples % 8 or args.num_samples < 128:
        raise ValueError("Waveform validation requires N >= 128 and divisible by 8")
    if args.waveform_frames < 32 or args.bootstrap_replicates < 100:
        raise ValueError("Use at least 32 frames and 100 bootstrap replicates")
    if not (np.isfinite(args.waveform_gamma_max) and args.waveform_gamma_max > 0
            and np.isfinite(args.waveform_gamma_step) and args.waveform_gamma_step > 0
            and args.blas_threads > 0):
        raise ValueError("Waveform range, step and BLAS thread count must be positive")
    n = args.num_samples
    count = round(args.waveform_gamma_max / args.waveform_gamma_step)
    if count < 1 or not np.isclose(count * args.waveform_gamma_step,
                                   args.waveform_gamma_max, atol=1e-12, rtol=0):
        raise ValueError("The waveform step must divide the range exactly")
    gamma = np.linspace(0, args.waveform_gamma_max, count + 1)
    print(f"Fig. 4: gamma=0..{gamma[-1]:g}, step={args.waveform_gamma_step}, "
          f"{len(gamma)} points, {args.bootstrap_replicates} paired resamples", flush=True)
    u = np.arange(n, dtype=float) / n
    cases = [("BPSK", 2), ("QPSK", 4), ("16QAM", 4)]
    rng = np.random.default_rng(args.seed + 1)
    weights = rng.multinomial(args.waveform_frames,
        np.full(args.waveform_frames, 1 / args.waveform_frames),
        size=args.bootstrap_replicates) / args.waveform_frames
    rows, iq_rows, metrics, configs = [], [], [], []
    with threadpool_limits(limits=args.blas_threads):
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
            finite = finite_curve(gamma, u, order)
            for sign in (1, -1):
                moments = waveform_moments(waveforms, gamma, order, sign)
                response, low, high = paired_moment_bootstrap(moments, weights)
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
            if modulation == "16QAM":
                radius = waveform_iq_radius(waveforms, gamma)
                mean_radius = radius.mean(axis=0)
                low, high = np.quantile(weights @ radius, [0.025, 0.975], axis=0)
                continuous_radius = constant_energy_iq_perturbation(gamma)
                finite_radius = np.concatenate([
                    np.sqrt(np.mean(4*np.sin(gamma[sl, None]*u**2/2)**2, axis=1))
                    for sl in blocks(gamma)])
                for j, g in enumerate(gamma):
                    iq_rows.append(dict(gamma=g, fresnel_radius=continuous_radius[j],
                        finite_constant_energy_radius=finite_radius[j],
                        waveform_mean_radius=mean_radius[j], ci95_low=low[j], ci95_high=high[j]))
                # Independent direct computation checks the energy identity on actual samples.
                direct = np.linalg.norm(waveforms[:8]*(np.exp(1j*gamma[-1]*u**2)-1),axis=1) / np.linalg.norm(waveforms[:8],axis=1)
                np.testing.assert_allclose(radius[:8,-1],direct,rtol=1e-12,atol=1e-12)
            print(f"Waveform validation: {modulation}, {args.waveform_frames} frames", flush=True)

    pd.DataFrame(rows).to_csv(output_dir / "waveform_moment_validation.csv", index=False)
    pd.DataFrame(iq_rows).to_csv(output_dir / "waveform_iq_validation.csv", index=False)
    panel_paths, layout = plot_from_tables(args, output_dir)
    summary = dict(seed=args.seed, frames_per_modulation=args.waveform_frames,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap="Paired frame resampling; pointwise 95% Monte Carlo confidence intervals, not frame prediction bands",
        gamma_range=[0, args.waveform_gamma_max], gamma_points=len(gamma),
        waveform_gamma_step=args.waveform_gamma_step, num_samples=n,
        max_moment_magnitude_error=max(m["max_waveform_fresnel_magnitude_error"] for m in metrics),
        max_finite_moment_complex_error=max(m["max_finite_fresnel_complex_error"] for m in metrics),
        max_iq_radius_error=float(np.max(np.abs(mean_radius - continuous_radius))),
        moment_definition="abs(mean over frames and sample positions of x**p / mean over frames and positions of s**p)",
        iq_definition="Mean of per-frame exact normalized perturbation norms; invariant to rate sign",
        simulation="Fresh noise-free transmit waveforms, fixed PN pilots, RRC shaping, all edge samples retained; CFO zero",
        scope="No fading, AWGN, timing error, or phase noise; does not validate 48-D descriptors, cumulant estimator expectations, or classifier bounds",
        generator="src.signal.signal_generator.LEOSignalGenerator.generate_clean_baseband",
        configs=configs, metrics=metrics,
        figures=[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p) for p in panel_paths],
        figure_layout=layout)
    print("Max errors (finite complex, waveform magnitude, I/Q radius):",
          summary["max_finite_moment_complex_error"], summary["max_moment_magnitude_error"],
          summary["max_iq_radius_error"], flush=True)
    (output_dir / "waveform_validation_summary.json").write_text(json.dumps(summary, indent=2)+"\n",encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.replot_from is not None:
        plot_from_tables(args, ROOT / args.replot_from)
        return
    from src.physics.gamma_metric import (
        attenuation_near_zero_lower_bound, constant_energy_iq_perturbation,
        finite_sample_attenuation_error_bound, fresnel_attenuation)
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
