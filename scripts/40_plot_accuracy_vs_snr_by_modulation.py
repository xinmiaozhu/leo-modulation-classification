#!/usr/bin/env python
"""Protocol-B Fig. 5: enlarged independent test and per-modulation accuracy.

Use --run-test for generation, frozen-checkpoint evaluation, and plotting.
Without --run-test, plot one or more existing matched-frame prediction CSVs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.plotting.common import IEEE_TRANS_PALETTE, boxed_legend, format_ieee_axis, set_panel_aspect_10_9, set_ieee_trans_style
from src.utils.math_utils import to_complex


def _wilson_interval(correct: int, count: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if count <= 0:
        return np.nan, np.nan
    p = float(correct) / float(count)
    z2 = z * z
    denominator = 1.0 + z2 / count
    center = (p + z2 / (2.0 * count)) / denominator
    radius = (
        z
        * np.sqrt(p * (1.0 - p) / count + z2 / (4.0 * count * count))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot classification accuracy versus SNR.")
    p.add_argument("--run-test", action="store_true",
                   help="Select the Protocol-B independent-test workflow. See --run-test --help.")
    p.add_argument("--eval-csv", type=str, nargs="+", required=True,
                   help="One CSV or matched-model CSVs evaluated on the same frames.")
    p.add_argument("--model-seeds", type=int, nargs="+", default=None)
    p.add_argument("--raw-data", type=str, default=None, help="Optional HDF5 used to read label_names.")
    p.add_argument("--output", type=str, required=True, help="Output PDF path. A PNG is also written.")
    p.add_argument("--csv-output", type=str, default=None, help="Optional CSV table for plotted points.")
    p.add_argument("--snr-min", type=float, default=None)
    p.add_argument("--snr-max", type=float, default=None)
    p.add_argument("--bin-width", type=float, default=3.0)
    p.add_argument(
        "--exact-snr",
        action="store_true",
        help="Group by exact SNR values instead of fixed-width bins. Use for SNR-balanced validation sets.",
    )
    p.add_argument("--min-count", type=int, default=3, help="Minimum samples per class/bin to plot a point.")
    p.add_argument("--fig-width", type=float, default=3.0)
    p.add_argument("--fig-height", type=float, default=2.7)
    p.add_argument("--dpi", type=int, default=600)
    p.add_argument("--title", type=str, default=None)
    return p.parse_args()


def _read_label_names(raw_data: str | None, labels: np.ndarray) -> list[str]:
    if raw_data:
        with h5py.File(raw_data, "r") as f:
            if "label_names" in f:
                return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["label_names"][:]]
    max_label = int(np.max(labels)) if labels.size else -1
    return [str(i) for i in range(max_label + 1)]


def _make_edges(snr: np.ndarray, snr_min: float | None, snr_max: float | None, bin_width: float) -> np.ndarray:
    lo = float(np.nanmin(snr)) if snr_min is None else float(snr_min)
    hi = float(np.nanmax(snr)) if snr_max is None else float(snr_max)
    width = float(bin_width)
    if width <= 0:
        raise ValueError("--bin-width must be positive.")
    lo = np.floor(lo / width) * width
    hi = np.ceil(hi / width) * width
    edges = np.arange(lo, hi + 0.5 * width, width, dtype=np.float64)
    if edges.size < 2:
        edges = np.asarray([lo, lo + width], dtype=np.float64)
    return edges


def _build_table(df: pd.DataFrame, label_names: list[str], edges: np.ndarray, min_count: int) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    labels = sorted(int(x) for x in df["label"].dropna().unique())
    for label in labels:
        g_label = df[df["label"].astype(int) == label]
        name = label_names[label] if label < len(label_names) else str(label)
        for left, right in zip(edges[:-1], edges[1:]):
            if right == edges[-1]:
                mask = (g_label["snr_db"] >= left) & (g_label["snr_db"] <= right)
            else:
                mask = (g_label["snr_db"] >= left) & (g_label["snr_db"] < right)
            g = g_label[mask]
            count = int(len(g))
            acc = float(g["correct"].mean()) if count >= int(min_count) else np.nan
            correct = int(np.rint(g["correct"].sum())) if count else 0
            ci_low, ci_high = (
                _wilson_interval(correct, count)
                if count >= int(min_count)
                else (np.nan, np.nan)
            )
            rows.append(
                {
                    "label": int(label),
                    "modulation": name,
                    "snr_left": float(left),
                    "snr_right": float(right),
                    "snr_center": float((left + right) / 2.0),
                    "count": count,
                    "accuracy": acc,
                    "wilson95_low": ci_low,
                    "wilson95_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def _build_exact_snr_table(
    df: pd.DataFrame,
    label_names: list[str],
    snr_min: float | None,
    snr_max: float | None,
    min_count: int,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    work = df.copy()
    if snr_min is not None:
        work = work[work["snr_db"] >= float(snr_min)]
    if snr_max is not None:
        work = work[work["snr_db"] <= float(snr_max)]

    labels = sorted(int(x) for x in work["label"].dropna().unique())
    snr_values = sorted(float(x) for x in work["snr_db"].dropna().unique())
    for label in labels:
        g_label = work[work["label"].astype(int) == label]
        name = label_names[label] if label < len(label_names) else str(label)
        for snr in snr_values:
            g = g_label[np.isclose(g_label["snr_db"].to_numpy(dtype=float), snr, atol=1e-9, rtol=0.0)]
            count = int(len(g))
            acc = float(g["correct"].mean()) if count >= int(min_count) else np.nan
            correct = int(np.rint(g["correct"].sum())) if count else 0
            ci_low, ci_high = (
                _wilson_interval(correct, count)
                if count >= int(min_count)
                else (np.nan, np.nan)
            )
            rows.append(
                {
                    "label": int(label),
                    "modulation": name,
                    "snr_left": snr,
                    "snr_right": snr,
                    "snr_center": snr,
                    "count": count,
                    "accuracy": acc,
                    "wilson95_low": ci_low,
                    "wilson95_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def _set_ieee_style() -> None:
    set_ieee_trans_style()


def _build_matched_seed_table(frames, seeds, label_names, snr_min, snr_max, min_count):
    """Average accuracies, not logits or pooled repeated-frame observations."""
    if len(frames) != len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("One unique model seed is required per prediction file")
    aligned = [frame.sort_values("index").reset_index(drop=True) for frame in frames]
    reference = aligned[0]
    if reference["index"].duplicated().any():
        raise ValueError("Repeated test indices")
    individual = []
    for seed, frame in zip(seeds, aligned):
        for key in ("index", "label", "snr_db"):
            np.testing.assert_array_equal(frame[key], reference[key])
        np.testing.assert_array_equal(frame.correct, (frame.pred == frame.label).astype(int))
        table = _build_exact_snr_table(frame, label_names, snr_min, snr_max, min_count)
        table["model_seed"] = seed
        individual.append(table)
    individual = pd.concat(individual, ignore_index=True)
    grouped = individual.groupby(["label", "modulation", "snr_center"], sort=False)
    if not (grouped["count"].nunique() == 1).all():
        raise ValueError("Different frame counts across model seeds")
    table = grouped.agg(accuracy=("accuracy", "mean"), sample_sd_seed=("accuracy", "std"),
                        seed_count=("model_seed", "nunique"), count=("count", "first")).reset_index()
    table["snr_left"] = table["snr_right"] = table["snr_center"]
    # count is unique test frames per class/SNR, not count multiplied by models.
    # Wilson intervals remain in the per-model table only.
    return table, individual


def _plot(table: pd.DataFrame, output: Path, fig_width: float, fig_height: float, dpi: int, title: str | None) -> None:
    _set_ieee_style()
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # Keep legend samples visually clean.  Mixed dashed/dash-dot patterns with
    # large markers look cluttered in a compact IEEE single-column legend, so
    # use solid lines and let color + marker shape carry the class identity.
    styles = [
        {"color": IEEE_TRANS_PALETTE["black"], "marker": "o", "markerfacecolor": "black"},
        {"color": IEEE_TRANS_PALETTE["gray"], "marker": "s", "markerfacecolor": "white"},
        {"color": IEEE_TRANS_PALETTE["red"], "marker": "^", "markerfacecolor": IEEE_TRANS_PALETTE["red"]},
        {"color": IEEE_TRANS_PALETTE["orange"], "marker": "D", "markerfacecolor": "white"},
        {"color": IEEE_TRANS_PALETTE["blue"], "marker": "v", "markerfacecolor": IEEE_TRANS_PALETTE["blue"]},
        {"color": IEEE_TRANS_PALETTE["purple"], "marker": "P", "markerfacecolor": "white"},
        {"color": IEEE_TRANS_PALETTE["green"], "marker": "X", "markerfacecolor": IEEE_TRANS_PALETTE["green"]},
        {"color": IEEE_TRANS_PALETTE["cyan"], "marker": "h", "markerfacecolor": "white"},
    ]

    for idx, (modulation, g) in enumerate(table.groupby("modulation", sort=False)):
        style = styles[idx % len(styles)]
        g = g.sort_values("snr_center")
        accuracy = g["accuracy"].to_numpy(dtype=float)
        ax.plot(
            g["snr_center"],
            accuracy,
            label=str(modulation),
            color=style["color"],
            linestyle="-",
            linewidth=1.25,
            marker=style["marker"],
            markersize=3.0,
            markerfacecolor=style["markerfacecolor"],
            markeredgewidth=0.8,
            markeredgecolor=style["color"],
        )

    ax.set_xlabel("SNR (dB)", fontsize=10.0)
    ax.set_ylabel("Classification accuracy", fontsize=10.0)
    ax.set_ylim(-0.02, 1.02)
    x_vals = table["snr_center"].to_numpy(dtype=float)
    finite_x = x_vals[np.isfinite(x_vals)]
    if finite_x.size:
        ax.set_xlim(float(np.min(finite_x)) - 0.5, float(np.max(finite_x)) + 0.5)
    format_ieee_axis(ax)
    set_panel_aspect_10_9(ax)
    if title:
        ax.set_title(title, fontsize=8.5, pad=2)
    boxed_legend(
        ax,
        loc="lower right",
        fontsize=8.5,
        handletextpad=0.55,
        numpoints=1,
    )
    fig.tight_layout(pad=0.35)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    if output.suffix.lower() != ".png":
        fig.savefig(output.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {output}")


def main() -> None:
    args = parse_args()
    frames = [pd.read_csv(path) for path in args.eval_csv]
    df = frames[0]
    required = {"label", "correct", "snr_db"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns in {args.eval_csv}: {missing}")

    df = df.copy()
    df["label"] = df["label"].astype(int)
    df["correct"] = df["correct"].astype(float)
    df["snr_db"] = df["snr_db"].astype(float)
    df = df[np.isfinite(df["snr_db"])]
    label_names = _read_label_names(args.raw_data, df["label"].to_numpy())
    individual = None
    if len(frames) > 1:
        if not args.exact_snr or args.model_seeds is None:
            raise SystemExit("Multiple model files require --exact-snr and --model-seeds")
        table, individual = _build_matched_seed_table(frames, args.model_seeds, label_names,
            args.snr_min, args.snr_max, args.min_count)
    elif args.exact_snr:
        table = _build_exact_snr_table(df, label_names, args.snr_min, args.snr_max, args.min_count)
    else:
        edges = _make_edges(df["snr_db"].to_numpy(), args.snr_min, args.snr_max, args.bin_width)
        table = _build_table(df, label_names, edges, args.min_count)

    out = Path(args.output)
    csv_out = Path(args.csv_output) if args.csv_output else out.with_suffix(".csv")
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_out, index=False)
    if individual is not None:
        individual.to_csv(csv_out.with_name(csv_out.stem + "_by_seed.csv"), index=False)
    print(f"Saved table: {csv_out}")
    _plot(table, out, args.fig_width, args.fig_height, args.dpi, args.title)



# Enlarged independent Protocol-B evaluation for manuscript Fig. 5.
def _campaign_descriptor(iq, pilot_indices, pilot_symbols, *, context):
    """Receiver-only construction, including newly computed pilot residuals."""
    h, const = context['helper'], context['constellations']
    matched = np.convolve(to_complex(iq), context['taps'], mode='same')
    gain, pe, _ = h._estimate_gain_and_pilot_evm(matched, pilot_indices, pilot_symbols, 0, 8)
    crossfit, _ = h._estimate_crossfit_pilot_evm(matched, pilot_indices, pilot_symbols, 0, 8)
    pe = crossfit if np.isfinite(crossfit) else pe
    symbols = h._extract_equalized_symbols(matched, gain, 0, 8, pilot_indices, 8, 512)
    symbols = h._prepare_symbols(symbols, True, True)
    evm, phases = h._score_evm_all_candidates(symbols, MODULATIONS, const, np.array([0.]))
    values, names = h._evm_feature_vector(evm, MODULATIONS, pe, symbols, const, phases,
        snr_db=h._pilot_sample_snr_db(pe, samples_per_symbol=8, offset_db=-10*np.log10(8)),
        complexity_penalty_lambda=0., apsk_ring_penalty_lambda=0., candidate_score_mode='exact_mixture')
    if len(values) != 48 or not np.isfinite(values).all():
        raise ValueError('Nonfinite or incorrect descriptor')
    return np.asarray(values, dtype=np.float32), names



import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import pandas as pd

from src.experiments.frame_length import module, run_step, write_json
from src.experiments.carrier_representation import (
    ROOT, RAW, PILOT, MAIN_FEATURE, MODULATIONS, SEEDS, process_waveform,
    original_cell, digest, read_json, validate_checkpoint, paths as factorial_paths,
)
from src.drc_hoc.dcft_estimator import DCFTConfig, DCFTPilotEstimator
from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig
from src.signal.signal_generator import LEOSignalGenerator, SignalSpec

NAME = 'protocol_b_modulation_independent_test'
SNR = tuple(range(-10, 21, 3))
DATA_SEED = 20261104
_context = {}


def paths(smoke=False):
    name = NAME + ('_smoke' if smoke else '')
    data = ROOT / 'data/experiments' / name
    root = ROOT / 'outputs/results' / name
    return dict(data=data, root=root, raw=data/'raw.h5', features=data/'features.h5',
                splits=data/'splits.npz', figure=(root if smoke else ROOT/'outputs/figures/paper')/
                'protocol_b_independent_test_accuracy_by_modulation.pdf')


def initialize(protocol):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    helper = module('09_precompute_symbol_constellation.py')
    _context.update(protocol=protocol, helper=helper, taps=helper.rrc_filter(.35,8,8),
        constellations={m:helper.get_constellation(m).astype(np.complex128) for m in MODULATIONS},
        estimator=DCFTPilotEstimator(PilotMuEstimatorConfig(**protocol['pilot_config']),
                                     DCFTConfig(**protocol['dcft'])))


def frame_spec(modulation, snr, mu, f0, timing):
    return SignalSpec(modulation=modulation, num_symbols=1024, samples_per_symbol=8,
        sample_rate_hz=200000, carrier_frequency_hz=30e9, snr_db=snr,
        fd0_hz=f0, mu_hz_per_s=mu, rrc_beta=.35, rrc_span=8,
        channel_type='rician', rician_k_db=10., phase_noise_std_rad=.0001,
        phase_noise_mode='random_walk', fractional_timing_offset_samples=timing,
        compensate_constant_doppler=False, target_num_samples=8192, pilot_enabled=True,
        pilot_pattern='comb', pilot_interval_symbols=16, pilot_guard_symbols=0,
        pilot_modulation='QPSK', pilot_symbol_mode='pn', pilot_seed=2026)


def generate_batch(indices):
    p = _context['protocol']
    output = []
    for index in indices:
        cell, repeat = divmod(int(index), p['samples_per_mod_snr'])
        label, snr_index = divmod(cell, len(SNR))
        # Match script 03's independent per-frame stream convention.
        key = [p['data_seed'], 3, label, snr_index, repeat]
        streams = np.random.SeedSequence(key).spawn(4)
        rng, symbol_rng, channel_rng, noise_rng = [np.random.default_rng(s) for s in streams]
        mu, f0, timing = rng.uniform(-8160,-180), rng.uniform(-500,500), rng.uniform(-.5,.5)
        generator = LEOSignalGenerator(modulations=list(MODULATIONS), rng=symbol_rng)
        sample = generator.generate(frame_spec(MODULATIONS[label],SNR[snr_index],mu,f0,timing),
                                    channel_rng=channel_rng, noise_rng=noise_rng)
        iq = sample.iq.astype(np.float32)
        pi, ps = sample.pilot_indices.astype(np.int64), sample.pilot_symbols.astype(np.complex64)
        estimate = _context['estimator'].estimate(iq, pi, ps).estimate
        if not estimate.valid:
            raise ValueError(f'Invalid acquisition on frame {index}')
        # The main paper pilot cache stores float32 estimates before compensation.
        fd_hat, mu_hat = float(np.float32(estimate.fd0_hat_hz)), float(np.float32(estimate.mu_hat_hz_per_s))
        comp = process_waveform(iq,200000,fd_hat,mu_hat,'proposed')
        cd, names = _campaign_descriptor(comp,pi,ps,context=_context)
        output.append(dict(iq=iq, iq_comp=comp, evm_features=cd, label=label,
            snr_db=SNR[snr_index], mu=mu, fd0=f0, fractional_timing_offset_samples=timing,
            pilot_indices=pi, pilot_symbols=ps, pilot_fd0_hat=fd_hat, mu_hat=mu_hat,
            gamma=np.pi*abs(mu)*(8192/200000)**2, pair_key=key,
            waveform_sha256=hashlib.sha256(iq.tobytes()).hexdigest().encode()))
    return indices, {key:np.asarray([row[key] for row in output]) for key in output[0]}, names


def setup(p, count, smoke):
    p['data'].mkdir(parents=True,exist_ok=True)
    p['root'].mkdir(parents=True,exist_ok=True)
    with h5py.File(PILOT) as pilot:
        protocol = dict(version=1,smoke=smoke,protocol='B',data_seed=DATA_SEED,
            samples_per_mod_snr=count,total_frames=count*77,N=8192,fs=200000,
            snr_db=list(SNR),modulations=list(MODULATIONS),model_seeds=list(SEEDS),
            dcft=json.loads(pilot.attrs['dcft_config_json']),
            pilot_config=json.loads(pilot.attrs['pilot_mu_config_json']),
            pilot_source=str(PILOT),pilot_sha256=digest(PILOT),source_main_data=str(RAW),
            impairments=dict(cfo_range_hz=[-500,500],rate_range_hz_per_s=[-8160,-180],
                fractional_timing_samples=[-.5,.5],channel='rician',rician_k_db=10,
                phase_noise_increment_std_rad=.0001),
            purpose='Larger independent test only. Frozen main-paper models and training normalization.',
            aggregation='Mean accuracy of five models on identical unique frames, without smoothing or ensembling.',
            checkpoints=[dict(seed=seed,path=str(original_cell('fusion',seed)[0]),
                sha256=digest(original_cell('fusion',seed)[0])) for seed in SEEDS])
    if (p['root']/'protocol.json').exists():
        assert read_json(p['root']/'protocol.json')==protocol,'Existing campaign configuration differs'
    write_json(p['root']/'protocol.json',protocol)
    if not p['splits'].exists():
        np.savez_compressed(p['splits'],train=np.array([],dtype=np.int64),
            val=np.array([],dtype=np.int64),test=np.arange(count*77,dtype=np.int64))
    split = np.load(p['splits'])
    assert len(split['train'])==len(split['val'])==0
    np.testing.assert_array_equal(split['test'],np.arange(count*77))
    initialize(protocol)
    with h5py.File(RAW) as raw, h5py.File(PILOT) as pilot, h5py.File(MAIN_FEATURE) as main:
        for label in range(7):
            for snr in SNR:
                indices=np.flatnonzero((raw['label'][:]==label)&(raw['snr_db'][:]==snr))
                i=int(indices[-1])
                estimate=_context['estimator'].estimate(raw['iq'][i],raw['pilot_indices'][i],raw['pilot_symbols'][i]).estimate
                fd,mu=np.float32(estimate.fd0_hat_hz),np.float32(estimate.mu_hat_hz_per_s)
                np.testing.assert_array_equal([fd,mu],[pilot['pilot_fd0_hat'][i],pilot['pilot_mu_hat'][i]])
                iq=process_waveform(raw['iq'][i],200000,fd,mu,'proposed')
                cd,_=_campaign_descriptor(iq,raw['pilot_indices'][i],raw['pilot_symbols'][i],context=_context)
                np.testing.assert_array_equal(iq,main['iq_comp'][i])
                np.testing.assert_allclose(cd,main['evm_features'][i],rtol=2e-6,atol=2e-5)
    for seed in SEEDS:
        validate_checkpoint(original_cell('fusion',seed)[0],factorial_paths(False),'proposed','fusion',seed,True)
    write_json(p['root']/'source_audit.json',dict(passed=True,main_cache_frames_checked=77,
        estimator_matches_main=True,feature_construction_matches_main=True,frozen_checkpoints_verified=5))
    return protocol


def prepare(p, protocol, workers):
    total=protocol['total_frames']
    identity=digest(p['root']/'protocol.json')
    with h5py.File(p['raw'],'a') as raw,h5py.File(p['features'],'a') as feat:
        if 'done' not in raw:
            raw.create_dataset('iq',(total,2,8192),dtype='f4',chunks=(1,2,8192),compression='lzf')
            for key,dtype,shape in [('label','i8',()),('snr_db','f4',()),('mu','f4',()),('fd0','f4',()),
                ('fractional_timing_offset_samples','f4',()),('gamma','f4',()),('pilot_indices','i8',(64,)),
                ('pilot_symbols','c8',(64,)),('pair_key','i8',(5,)),('waveform_sha256','S64',())]:
                raw.create_dataset(key,(total,*shape),dtype=dtype)
            for key,value,dtype in [('fs',200000,'f4'),('T',8192/200000,'f4'),('fc',30e9,'f4'),
                                   ('domain_id',0,'i8'),('num_pilots',64,'i8')]:
                raw.create_dataset(key,data=np.full(total,value,dtype=dtype))
            raw.create_dataset('dataset_split',data=np.full(total,b'test',dtype='S8'))
            raw.create_dataset('label_names',data=np.asarray(MODULATIONS,dtype='S16'))
            raw.create_dataset('done',(total,),dtype='bool')
            raw.attrs['protocol_sha256']=identity
            raw.attrs['generation_protocol_json']=json.dumps(protocol)
        if 'done' not in feat:
            feat.create_dataset('iq_comp',(total,2,8192),dtype='f4',chunks=(1,2,8192),compression='lzf')
            feat.create_dataset('evm_features',(total,48),dtype='f4')
            feat.create_dataset('h_drc',(total,21),dtype='f4')
            for key in ('mu_hat','pilot_fd0_hat','gamma_hat','S_peak','V_hoc'):
                feat.create_dataset(key,(total,),dtype='f4')
            for key in ('label','snr_db','mu','fd0','fs','T'):
                feat[key]=h5py.ExternalLink(str(p['raw']),key)
            feat.create_dataset('done',(total,),dtype='bool')
            feat.attrs['protocol_sha256']=identity
            feat.attrs['dcft_config_json']=json.dumps(protocol['dcft'])
        assert raw.attrs['protocol_sha256']==feat.attrs['protocol_sha256']==identity
        pending=np.flatnonzero(~raw['done'][:]|~feat['done'][:])
        batches=[pending[i:i+64] for i in range(0,len(pending),64)]
        started=time.time()
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(protocol,)) as pool:
            for start in range(0,len(batches),workers*2):
                futures=[pool.submit(generate_batch,ix) for ix in batches[start:start+workers*2]]
                for future in futures:
                    ix,values,names=future.result()
                    for key,value in values.items():
                        if key in ('iq_comp','evm_features','mu_hat','pilot_fd0_hat'):
                            feat[key][ix]=value
                        else: raw[key][ix]=value
                    if 'evm_feature_names' not in feat:
                        feat.create_dataset('evm_feature_names',data=np.asarray(names,dtype=h5py.string_dtype('utf-8')))
                    raw['done'][ix]=True
                    feat['done'][ix]=True
                    raw.flush()
                    feat.flush()
                done=int(feat['done'][:].sum())
                write_json(p['root']/'status.json',dict(state='running',pid=os.getpid(),stage='generate_and_extract',
                    frames_done=done,frames_total=total,elapsed_s=time.time()-started))
                print(f'Independent Protocol B: {done}/{total}, {time.time()-started:.1f}s',flush=True)
        assert raw['done'][:].all() and feat['done'][:].all()
        assert np.isfinite(feat['evm_features'][:]).all()
        expected=np.repeat(np.arange(7),len(SNR)*protocol['samples_per_mod_snr'])
        np.testing.assert_array_equal(raw['label'][:],expected)
        hashes=set(raw['waveform_sha256'][:])
        assert len(hashes)==total,'Repeated newly generated waveform'
    # Verify no waveform is reused from the main training, validation, or test data.
    with h5py.File(RAW) as original:
        for start in range(0,len(original['iq']),256):
            for iq in original['iq'][start:start+256]:
                assert hashlib.sha256(iq.tobytes()).hexdigest().encode() not in hashes
    write_json(p['root']/'independence_audit.json',dict(passed=True,new_unique_frames=total,
        overlap_with_main_train_val_test=0,train_frames=0,val_frames=0,
        frames_per_modulation_snr=protocol['samples_per_mod_snr']))


def evaluate(p,protocol,device):
    for entry in protocol['checkpoints']:
        seed=entry['seed']
        checkpoint=Path(entry['path'])
        assert digest(checkpoint)==entry['sha256']
        config=read_json(checkpoint.parent/'run_config.json')
        assert config['evm_stats'] is not None and not config['model_config']['use_hoc_stream']
        output=p['root']/f'seed_{seed}_test.csv'
        command=[sys.executable,'scripts/12_evaluate_model.py','--checkpoint',checkpoint,
            '--raw-data',p['raw'],'--feature-data',p['features'],'--symbol-feature-data',p['features'],
            '--splits',p['splits'],'--split','test','--model','drc_dualnet','--output',output,
            '--summary-output',output.with_suffix('.summary.json'),'--batch-size','128',
            '--num-workers','0','--device',device,'--strict','--cache-iq','--no-hoc-standardize']
        run_step(command,output.with_suffix('.runner.log'),output.with_suffix('.done.json'),
            p['root'],stage='evaluate',seed=seed)
        df=pd.read_csv(output).sort_values('index')
        np.testing.assert_array_equal(df['index'],np.arange(protocol['total_frames']))
        with h5py.File(p['raw']) as raw:
            for key in ('label','snr_db'):
                np.testing.assert_array_equal(df[key],raw[key][:])
        np.testing.assert_array_equal(df.correct,(df.pred==df.label).astype(int))
        assert (df.groupby(['label','snr_db']).size()==protocol['samples_per_mod_snr']).all()
        write_json(output.with_suffix('.manifest.json'),dict(seed=seed,checkpoint=str(checkpoint),
            checkpoint_sha256=entry['sha256'],frozen_evm_stats=config['evm_stats'],
            raw_data=str(p['raw']),features=str(p['features']),splits=str(p['splits']),
            prediction_sha256=digest(output),samples=len(df),accuracy=float(df.correct.mean())))


def plot(p,protocol):
    command=[sys.executable,'scripts/40_plot_accuracy_vs_snr_by_modulation.py','--eval-csv',
        *[p['root']/f'seed_{seed}_test.csv' for seed in SEEDS], '--model-seeds',*SEEDS,
        '--raw-data',p['raw'],'--output',p['figure'],'--csv-output',p['root']/'plot_points.csv',
        '--exact-snr','--min-count',protocol['samples_per_mod_snr']]
    run_step(command,p['root']/'plot.log',p['root']/'plot.done.json',p['root'],stage='plot')
    points=pd.read_csv(p['root']/'plot_points.csv')
    assert len(points)==77 and (points['count']==protocol['samples_per_mod_snr']).all()
    assert (points.seed_count==5).all() and points.accuracy.between(0,1).all()
    write_json(p['root']/'final_audit.json',dict(passed=True,protocol='B',unique_test_frames=protocol['total_frames'],
        samples_per_modulation_snr=protocol['samples_per_mod_snr'],model_seeds=list(SEEDS),
        plotted_points=77,independent_source=True,training=False,normalization_refitted=False,
        aggregation='Five-model mean accuracy, not a prediction ensemble',smoothing=False,figure=str(p['figure'])))


def _campaign_main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--samples-per-mod-snr',type=int,default=1000)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--stages',nargs='+',choices=['prepare','evaluate','plot'],default=['prepare','evaluate','plot'])
    args=parser.parse_args(argv)
    count=2 if args.smoke else args.samples_per_mod_snr
    assert count>0
    p=paths(args.smoke)
    p['root'].mkdir(parents=True,exist_ok=True)
    lock=p['root']/'campaign.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode())
    os.close(fd)
    try:
        protocol=setup(p,count,args.smoke)
        if not args.smoke:
            assert read_json(paths(True)['root']/'final_audit.json')['passed'],'Smoke test required'
        for stage in args.stages:
            if stage=='prepare': prepare(p,protocol,args.workers)
            elif stage=='evaluate': evaluate(p,protocol,args.device)
            elif stage=='plot': plot(p,protocol)
        complete=(p['root']/'final_audit.json').exists()
        write_json(p['root']/'status.json',dict(state='complete' if complete else 'stages_complete',pid=os.getpid()))
    except Exception as exc:
        write_json(p['root']/'status.json',dict(state='failed',pid=os.getpid(),error=repr(exc)))
        raise
    finally:
        lock.unlink()



if __name__ == "__main__":
    if "--run-test" in sys.argv:
        arguments = sys.argv[1:]
        arguments.remove("--run-test")
        _campaign_main(arguments)
    else:
        main()
