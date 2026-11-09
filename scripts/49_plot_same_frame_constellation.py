"""Compare four carrier treatments on one frame under the Protocol-B channel.

Select by metadata only, then reproduce the actual receiver symbol processing.
No payload labels, transmitted symbols or additional phase fitting enter processing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments import carrier_representation as campaign
from src.plotting.common import set_ieee_trans_style, format_ieee_axis, IEEE_TRANS_PALETTE
from src.utils.math_utils import to_complex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modulation', choices=campaign.MODULATIONS, default='16QAM')
    parser.add_argument('--snr', type=float, default=20.)
    parser.add_argument('--data-seed', type=int, default=20261106)
    parser.add_argument('--frame-index', type=int, help='Optional explicit raw test index.')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'outputs/figures/preview/same_frame_constellation.pdf')
    args = parser.parse_args()
    paths = campaign.paths()
    protocol = campaign.read_json(paths['root']/'protocol.json')
    cfg = protocol['descriptor_config']
    assert protocol['dcft']['unwrap_centered_cfo'] is False
    assert cfg['timing_phases'] == [0] and cfg['phase_grid_size'] == 1
    assert campaign.digest(campaign.SPLITS) == protocol['source_splits_sha256']
    assert campaign.digest(paths['splits']) == protocol['splits_sha256']
    with np.load(paths['splits']) as f:
        test = np.sort(f['test'])
    campaign.initialize_worker(paths['estimates'])
    raw, estimates = campaign._worker['raw'], campaign._worker['estimates']
    helper = campaign._worker['helper']
    try:
        label = campaign.MODULATIONS.index(args.modulation)
        candidates = test[(raw['label'][:][test] == label)
                          & np.isclose(raw['snr_db'][:][test], args.snr)]
        independent = len(candidates) == 0
        if independent:
            if args.frame_index is not None:
                raise ValueError('No formal test frames exist at the requested SNR.')
            candidates = test[raw['label'][:][test] == label]
        rates = np.abs(raw['mu'][:][candidates])
        median_rate = float(np.median(rates))
        if args.frame_index is None:
            index = int(candidates[np.argmin(np.abs(rates-median_rate))])
        else:
            index = args.frame_index
            if index not in candidates:
                raise ValueError('Explicit frame must match the test split, class and SNR.')
        iq = raw['iq'][index]
        fs = float(raw['fs'][index])
        assert iq.shape == (2, protocol['N']) and fs == protocol['fs_hz']
        f0, mu = (float(estimates[k][index]) for k in ('pilot_fd0_hat', 'pilot_mu_hat'))
        true_f0, true_mu = (float(raw[k][index]) for k in ('fd0', 'mu'))
        assert estimates['pilot_valid'][index]
        assert estimates['label'][index] == raw['label'][index]
        assert estimates['snr_db'][index] == raw['snr_db'][index]
        pi, ps = raw['pilot_indices'][index], raw['pilot_symbols'][index]
        generated_spec = None
        if independent:
            from src.experiments.elevation_joint import signal_spec
            from src.signal.signal_generator import LEOSignalGenerator
            from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig
            from src.drc_hoc.dcft_estimator import DCFTConfig, DCFTPilotEstimator
            impairment = json.loads(raw['meta/summary_json'][()])['impairments']
            spec = signal_spec(args.modulation, args.snr, true_mu, true_f0,
                               float(raw['fractional_timing_offset_samples'][index]),
                               dict(impairments=impairment))
            symbol_rng, channel_rng, noise_rng = [np.random.default_rng(s)
                for s in np.random.SeedSequence(args.data_seed).spawn(3)]
            sample = LEOSignalGenerator(modulations=campaign.MODULATIONS, rng=symbol_rng).generate(
                spec, channel_rng=channel_rng, noise_rng=noise_rng)
            iq, pi, ps = sample.iq.astype(np.float32), sample.pilot_indices, sample.pilot_symbols
            estimator = DCFTPilotEstimator(PilotMuEstimatorConfig(**protocol['pilot_config']),
                                          DCFTConfig(**protocol['dcft']))
            estimate = estimator.estimate(iq, pi, ps).estimate
            assert estimate.valid
            f0, mu = float(np.float32(estimate.fd0_hat_hz)), float(np.float32(estimate.mu_hat_hz_per_s))
            generated_spec = spec.to_dict()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.output.with_name(args.output.stem+'_independent_frame.npz'),
                                iq=iq, pilot_indices=pi, pilot_symbols=ps, snr_db=args.snr,
                                f0_hat=f0, mu_hat=mu, true_f0=true_f0, true_mu=true_mu)
        sps, trim, maximum = cfg['samples_per_symbol'], cfg['symbol_trim'], cfg['max_symbols']
        positions = np.arange(iq.shape[1]//sps)
        positions = positions[(positions >= trim) & (positions < iq.shape[1]//sps-trim)
                              & ~np.isin(positions, pi)]
        if len(positions) > maximum:
            positions = positions[np.linspace(0, len(positions)-1, maximum, dtype=int)]
        symbols, audit, rows = {}, {}, []
        for mode in campaign.MODES:
            processed = campaign.process_waveform(iq, fs, f0, mu, mode, true_f0, true_mu)
            if mode == 'no_comp':
                np.testing.assert_array_equal(processed, iq)
            matched = np.convolve(to_complex(processed), campaign._worker['taps'], mode='same')
            gain, _, _ = helper._estimate_gain_and_pilot_evm(matched, pi, ps, 0, sps)
            z = helper._extract_equalized_symbols(matched, gain, 0, sps, pi, trim, maximum)
            np.testing.assert_array_equal(z, matched[positions*sps]/(gain+1e-12))
            z = helper._prepare_symbols(z, cfg['center'], cfg['power_normalize'])
            assert np.isfinite(z).all() and len(z) == len(positions)
            cd, _ = campaign.descriptor(processed, pi, ps)
            source = campaign.MAIN_FEATURE if mode == 'proposed' else campaign.feature(paths, mode)
            difference = None
            if not independent:
                with h5py.File(source) as cached:
                    assert cached['done'][index]
                    assert cached['label'][index] == label and cached['snr_db'][index] == args.snr
                    np.testing.assert_allclose(processed, cached['iq_comp'][index], rtol=0, atol=1e-6)
                    np.testing.assert_allclose(cd, cached['evm_features'][index], rtol=1e-5, atol=1e-6)
                    difference = float(np.max(abs(cd-cached['evm_features'][index])))
            symbols[mode] = z
            ep, _ = helper._estimate_crossfit_pilot_evm(matched, pi, ps, 0, sps)
            audit[mode] = dict(feature_path=None if independent else str(source), max_descriptor_cache_error=difference,
                               pilot_gain_real=float(gain.real), pilot_gain_imag=float(gain.imag),
                               crossfit_pilot_residual=float(ep),
                               applied_cfo_hz=0. if mode=='no_comp' else true_f0 if mode=='oracle' else f0,
                               applied_rate_hz_per_s=mu if mode=='proposed' else true_mu if mode=='oracle' else 0.)
            rows.extend(dict(mode=mode, raw_frame_index=None if independent else index, symbol_index=int(k),
                             in_phase=float(v.real), quadrature=float(v.imag)) for k,v in zip(positions,z))
        assert audit['cfo_only']['applied_cfo_hz'] == audit['proposed']['applied_cfo_hz']
        limit = float(np.ceil(max(max(abs(z.real).max(), abs(z.imag).max()) for z in symbols.values())*1.06*4)/4)
        set_ieee_trans_style()
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        # Reduce physical width/height by 15%, retaining font sizes in points.
        # Preserve physical margins so unchanged labels are not clipped.
        panel_scale = .85
        panel_size = (2.65 * panel_scale, 2.65 * panel_scale)
        panel_paths = []
        for mode in campaign.MODES:
            fig, ax = plt.subplots(figsize=panel_size)
            fig.subplots_adjust(left=.22/panel_scale, right=1-.02/panel_scale,
                                bottom=.21/panel_scale, top=1-.03/panel_scale)
            z = symbols[mode]
            ax.scatter(z.real, z.imag, s=3.2, c=IEEE_TRANS_PALETTE['blue'], alpha=.62,
                       edgecolors='none', rasterized=False, zorder=3)
            ax.set(xlim=(-limit,limit), ylim=(-limit,limit), aspect='equal', xlabel='In-phase')
            ax.set_xticks([-1,0,1]); ax.set_yticks([-1,0,1])
            ax.set_ylabel('Quadrature')
            format_ieee_axis(ax)
            ax.tick_params(labelsize=8.5, length=2.5, pad=2)
            panel_path = output.with_name(f'{output.stem}_{mode}.pdf')
            for suffix in ('.pdf', '.png'):
                fig.savefig(panel_path.with_suffix(suffix), dpi=600,
                            bbox_inches=Bbox.from_bounds(0, 0, *panel_size), pad_inches=0)
            panel_paths.append(str(panel_path))
            plt.close(fig)
        pd.DataFrame(rows).to_csv(output.with_suffix('.csv'), index=False)
        metadata = dict(raw_data=str(campaign.RAW), splits=str(paths['splits']),
            joint_estimates=str(paths['estimates']), protocol=str(paths['root']/'protocol.json'),
            selection='Independent waveform at requested SNR with nuisance parameters of the median-absolute-rate class test frame'
                      if independent else 'Nearest to median absolute true rate among matching formal test frames, ties by smallest raw index'
                      if args.frame_index is None else 'User-specified formal test frame',
            candidate_count=len(candidates), candidate_median_abs_rate=median_rate,
            raw_frame_index=None if independent else index, modulation=args.modulation, snr_db=args.snr,
            independent_example=independent, nuisance_template_index=index if independent else None,
            generation_spec=generated_spec, generation_seed=args.data_seed if independent else None,
            N=iq.shape[1], fs_hz=fs, true_cfo_hz=true_f0, true_rate_hz_per_s=true_mu,
            estimated_cfo_hz=f0, estimated_rate_hz_per_s=mu,
            symbol_count=len(positions), common_axis_limit=limit, modes=audit,
            figures=panel_paths, panel_inches=panel_size, panel_titles=False,
            panel_scale=panel_scale, axis_label_pt=10., tick_label_pt=8.5,
            processing='Existing RRC matched filter, nominal symbol timing, per-treatment known-pilot scalar gain, '
                       'pilot exclusion, 8-symbol edge trim, identical 512 temporal positions, centering and unit-power normalization',
            scope='One descriptive frame, not evidence of population accuracy. No class-informed phase fitting or payload-symbol reference. '
                  'No compensation means no extra carrier rotation before the common receiver processing. '
                  'Oracle removes only the recorded residual carrier phase and retains other impairments.',
            caption=f'Constellations of the same {args.modulation} frame at {args.snr:g} dB under four carrier compensation settings.')
        output.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(json.dumps(dict(outputs=panel_paths, index=index, symbols=len(positions), audit=audit), indent=2))
    finally:
        raw.close(); estimates.close()


if __name__ == '__main__':
    main()
