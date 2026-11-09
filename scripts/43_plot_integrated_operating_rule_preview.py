#!/usr/bin/env python
"""Plot the current DCFT accuracy-loss calibration or standalone joint screening."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from src.plotting.common import format_ieee_axis, set_ieee_trans_style, set_panel_aspect_10_9

CALIBRATION = ROOT / 'outputs/results/dcft_acquisition/calibration'
DELTA = 0.02


def path(value):
    result = Path(str(value).replace('\\', '/'))
    return (result if result.is_absolute() else ROOT / result).resolve()


def read_json(value):
    return json.loads(path(value).read_text(encoding='utf-8-sig'))


def close(actual, expected, message):
    # Stored frame durations are float32. Configuration durations are exact decimals.
    if not np.allclose(actual, expected, rtol=2e-6, atol=1e-9):
        raise ValueError(message)


def delta_rows(frame):
    selected = frame[np.isclose(frame.delta, DELTA)].sort_values('snr_db').reset_index(drop=True)
    if selected.empty or selected.snr_db.duplicated().any():
        raise ValueError('Expected exactly one delta=0.02 row per calibration SNR.')
    return selected


def worst_sign(frame):
    frame = frame.copy()
    if 'model' in frame:
        frame = frame[frame.model == 'iq_evm'].copy()
    frame['gamma_res'] = frame.gamma_res.abs()
    return frame.groupby(['snr_db', 'gamma_res'], as_index=False).agg(accuracy=('accuracy', 'min'))


def check_flag(frame, column, expected):
    if column not in frame:
        return False
    values = frame[column].astype(str).str.lower()
    if not values.isin(['true', 'false']).all():
        raise ValueError(f'Invalid Boolean values in {column}')
    if not np.array_equal(values.eq('true').to_numpy(), expected):
        raise ValueError(f'Stored screening flag disagrees with plotted values: {column}')
    return True


def prepare_screening(scan, rate, joint, duration):
    """Convert only dimensional rate errors, retain zero envelopes, and audit flags."""
    scan = worst_sign(scan)
    rate, joint = delta_rows(rate), delta_rows(joint)
    snrs = np.sort(scan.snr_db.unique())
    if not np.array_equal(snrs, rate.snr_db) or not np.array_equal(snrs, joint.snr_db):
        raise ValueError('Calibration SNR strata differ across the three inputs.')
    factor = np.pi * duration**2
    close(rate.e_mu_max_hz_per_s * factor, rate.gamma_amc_star, 'Rate point threshold unit mismatch')
    lcb = rate.e_mu_lcb95_bonferroni_monotone_hz_per_s.to_numpy() * factor
    if 'gamma_lcb95_bonferroni_monotone' in rate:
        close(lcb, rate.gamma_lcb95_bonferroni_monotone, 'Rate lower-envelope unit mismatch')
        # Use its original dimensionless representation without a second conversion.
        lcb = rate.gamma_lcb95_bonferroni_monotone.to_numpy()
    output = pd.DataFrame(dict(
        snr_db=snrs, rate_point=rate.gamma_amc_star, rate_simultaneous_lcb95=lcb,
        rate_p90=rate.test_mu_abs_error_p90 * factor, rate_p95=rate.test_mu_abs_error_p95 * factor,
        joint_point=joint.eta_amc_star, joint_simultaneous_lcb95=joint.eta_lcb95_bonferroni_monotone,
        joint_p90=joint.test_joint_phase_bound_p90, joint_p95=joint.test_joint_phase_bound_p95,
    ))
    if not np.isfinite(output.to_numpy()).all():
        raise ValueError('Non-finite screening inputs')
    checked = []
    for kind, frame in [('rate', rate), ('joint', joint)]:
        point = output[f'{kind}_point'].to_numpy()
        envelope = output[f'{kind}_simultaneous_lcb95'].to_numpy()
        if np.any(envelope < 0) or np.any(envelope > point + 1e-9) or np.any(np.diff(envelope) < -1e-9):
            raise ValueError(f'Invalid nonnegative monotone lower envelope: {kind}')
        if np.any(output[f'{kind}_p90'] > output[f'{kind}_p95']):
            raise ValueError('P90 exceeds P95')
        for percentile in ('p90', 'p95'):
            tail = output[f'{kind}_{percentile}'].to_numpy()
            satisfied = tail <= envelope
            output[f'{kind}_{percentile}_satisfied'] = satisfied
            column = (f'{percentile}_satisfied_simultaneous_lcb95' if kind == 'rate'
                      else f'hybrid_{percentile}_satisfied_eta_simultaneous_lcb95')
            if check_flag(frame, column, satisfied):
                checked.append(column)
            point_column = (f'{percentile}_satisfied' if kind == 'rate'
                            else f'hybrid_{percentile}_satisfied_eta')
            if check_flag(frame, point_column, tail <= point):
                checked.append(point_column)
    spec = importlib.util.spec_from_file_location('rate_rule', ROOT / 'scripts/32_analyze_gamma_amc_operating_rule.py')
    rule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rule)
    for snr, group in scan.groupby('snr_db'):
        threshold, _ = rule.contiguous_tolerance(group, DELTA)
        close(threshold, rate.loc[rate.snr_db == snr, 'gamma_amc_star'], 'Star differs from contiguous worst-sign threshold')
        if not np.isclose(group.gamma_res, threshold).any():
            raise ValueError('Point threshold missing from calibration grid')
    return scan, output, checked


def verify_bootstrap(csv_path, expected, prefix, snrs):
    meta = read_json(csv_path.with_suffix('.json'))
    close(meta['delta'], DELTA, 'Wrong bootstrap loss budget')
    if meta['simultaneous_family_size'] != len(snrs) or meta['bootstrap_replicates'] != 20000:
        raise ValueError('Unexpected bootstrap family size or replicate count')
    close(meta['marginal_lower_tail_probability'], .05 / len(snrs), 'Wrong Bonferroni adjustment')
    bounds = []
    for snr in snrs:
        hist = meta['bootstrap_histograms'][f'{snr:g}']
        draws = np.repeat([x[prefix] for x in hist], [x['count'] for x in hist])
        if len(draws) != meta['bootstrap_replicates']:
            raise ValueError('Incomplete bootstrap histogram')
        bounds.append(np.quantile(draws, .05 / len(snrs)))
    envelope = np.minimum.accumulate(np.asarray(bounds)[::-1])[::-1]
    close(envelope, expected, f'{prefix} envelope disagrees with Bonferroni suffix-minimum')
    return meta


def audit_sources(args, raw_scan, rate, joint):
    """Verify checkpoint/feature lineage and compare saved errors to measured test errors."""
    metadata = read_json(args.joint_metadata)
    checkpoint = path(metadata['checkpoint'])
    config_path = checkpoint.parent / 'run_config.json'
    config = read_json(config_path)
    import torch
    checkpoint_config = torch.load(checkpoint, map_location='cpu', weights_only=False)['config']
    for key in ('raw_data', 'feature_data', 'symbol_feature_data', 'splits'):
        if path(config[key]) != path(checkpoint_config[key]):
            raise ValueError('Checkpoint configuration differs from run_config.json')
    if config['seed'] != 41 or config['evm_dim'] != 48:
        raise ValueError('Expected the frozen seed-41 I/Q-constellation checkpoint')
    with h5py.File(path(config['feature_data'])) as features:
        if features.attrs.get('method') != 'dcft_acquisition':
            raise ValueError('Classifier was not trained on DCFT acquisition features')
        pilot_path = path(features.attrs['mu_feature_data'])
    with h5py.File(pilot_path) as pilot:
        if pilot.attrs['pilot_estimator_type'] != 'dcft_acquisition':
            raise ValueError('Pilot metadata does not establish DCFT acquisition')
        pilot_cfg = json.loads(pilot.attrs['pilot_mu_config_json'])
        dcft_cfg = json.loads(pilot.attrs['dcft_config_json'])
        if path(pilot.attrs['raw_data']) != path(config['raw_data']):
            raise ValueError('Pilot and classifier raw inputs differ')
        indices = np.sort(np.load(path(config['splits']))['test'])
        mu_hat, fd_hat = pilot['pilot_mu_hat'][indices], pilot['pilot_fd0_hat'][indices]
    with h5py.File(path(config['raw_data'])) as raw:
        n = raw['iq'].shape[-1]
        snr, duration = raw['snr_db'][indices], raw['T'][indices].astype(float)
        mu_error = np.abs(raw['mu'][indices].astype(float) - mu_hat)
        fd_error = np.abs(raw['fd0'][indices].astype(float) - fd_hat)
    tf = n / pilot_cfg['sample_rate_hz']
    close(duration, tf, 'Frame duration disagrees with sample count and configured sampling rate')
    close(metadata['frame_duration_s'], tf, 'Joint calibration has a different duration')
    close(metadata['sample_rate_hz'], pilot_cfg['sample_rate_hz'], 'Sampling rates differ')
    with h5py.File(path(metadata['raw_data'])) as raw:
        if raw['iq'].shape[-1] != n:
            raise ValueError('Calibration and test frame lengths differ')
    rate_selected, joint_selected = delta_rows(rate), delta_rows(joint)
    if path(metadata['raw_data']) == path(config['raw_data']):
        raise ValueError('Expected independent calibration and final-test sources')
    for row in rate_selected.itertuples():
        mask = np.isclose(snr, row.snr_db)
        if np.count_nonzero(mask) != row.test_count:
            raise ValueError('Test frame count mismatch')
        phase = 2*np.pi*fd_error[mask]*duration[mask] + np.pi*mu_error[mask]*duration[mask]**2
        for q in (90, 95):
            close(np.quantile(mu_error[mask], q/100), getattr(row, f'test_mu_abs_error_p{q}'), 'Rate quantile provenance mismatch')
            close(np.quantile(phase, q/100), getattr(row, f'test_joint_phase_bound_p{q}'), 'Joint quantile provenance mismatch')
    for col in ('test_joint_phase_bound_p90', 'test_joint_phase_bound_p95'):
        close(rate_selected[col], joint_selected[col], 'Joint and rate test errors differ')
    joint_rule_meta = read_json(args.joint_operating_rule.with_suffix('.json'))
    if path(joint_rule_meta['rate_operating_rule_source']) != args.operating_rule:
        raise ValueError('Joint operating-rule source differs from selected rate CSV')
    rate_rule_meta = read_json(args.operating_rule.with_suffix('.json'))
    rate_bootstrap_path = path(rate_rule_meta['calibration_ci'])
    joint_bootstrap_path = path(joint_rule_meta['eta_calibration_source'])
    for csv_path, prefix, selected in [(rate_bootstrap_path, 'gamma', rate_selected), (joint_bootstrap_path, 'eta', joint_selected)]:
        source = delta_rows(pd.read_csv(csv_path))
        close(source.snr_db, selected.snr_db, 'Bootstrap SNR mismatch')
        close(source[f'{prefix}_amc_star'], selected[f'{prefix}_amc_star'], 'Bootstrap point threshold mismatch')
        close(source[f'{prefix}_lcb95_bonferroni_monotone'], selected[f'{prefix}_lcb95_bonferroni_monotone'], 'Bootstrap envelope mismatch')
        verify_bootstrap(csv_path, selected[f'{prefix}_lcb95_bonferroni_monotone'], prefix, selected.snr_db)
    if joint_selected.point_threshold_right_censored.astype(str).str.lower().ne('false').any():
        raise ValueError('Joint point threshold is right-censored')
    # The legacy rate scanner did not persist its checkpoint path. Independently
    # bind its outcomes to the documented joint run using identical pure-rate injections.
    rate_meta = read_json(rate_bootstrap_path.with_suffix('.json'))
    joint_meta = read_json(joint_bootstrap_path.with_suffix('.json'))
    rate_detail_path, joint_detail_path = path(rate_meta['calibration_source']), path(joint_meta['calibration_source'])
    rd, jd = pd.read_csv(rate_detail_path), pd.read_csv(joint_detail_path)
    for frame in (rd, jd):
        if not np.array_equal(frame.correct, (frame.predicted == frame.label).astype(int)):
            raise ValueError('Per-frame correctness mismatch')
    joint_response = jd.groupby(['snr_db', 'eta_res', 'direction_id']).correct.mean().reset_index()
    joint_response = joint_response.groupby(['snr_db', 'eta_res']).correct.min().reset_index()
    for snr_value, group in joint_response.groupby('snr_db'):
        group = group.sort_values('eta_res')
        baseline = group.loc[np.isclose(group.eta_res, 0), 'correct'].item()
        accepted = 0.
        for row in group.itertuples():
            if row.correct + 1e-12 < baseline - DELTA:
                break
            accepted = row.eta_res
        close(accepted, joint_selected.loc[joint_selected.snr_db == snr_value, 'eta_amc_star'],
              'Joint threshold differs from independent worst-direction outcomes')
    rd['severity'] = rd.gamma_res.round(8)
    rd['sign'] = np.where(rd.gamma_res == 0, 0, rd.injection_sign)
    jd = jd[np.isclose(jd.residual_cfo_hz, 0)].copy()
    jd['severity'] = jd.eta_res.round(8)
    jd['sign'] = np.where(jd.eta_res == 0, 0, jd.rate_sign)
    keys = ['frame_index', 'snr_db', 'severity', 'sign']
    matched = rd.merge(jd[keys+['predicted','label']], on=keys, suffixes=('_rate','_joint'), validate='one_to_one')
    if matched.empty or set(matched.snr_db) != set(rate_selected.snr_db):
        raise ValueError('Cannot bind rate-only scan to documented joint calibration')
    if not np.array_equal(matched.predicted_rate, matched.predicted_joint) or not np.array_equal(matched.label_rate, matched.label_joint):
        raise ValueError('Rate and joint calibration checkpoint outcomes disagree')
    scan = raw_scan.copy()
    # Accept pooled scans, signed scans, or an already reduced worst-sign envelope.
    # Never label a pooled-sign average as a worst-sign curve.
    by_sign = rd.groupby(['snr_db', 'gamma_res', 'sign']).correct.agg(['mean','size']).reset_index()
    merge_keys = ['snr_db', 'gamma_res']
    if {'accuracy_minus', 'accuracy_plus'}.issubset(scan.columns):
        aggregation = 'Already reduced worst-sign envelope'
        observed = by_sign.groupby(merge_keys, as_index=False).agg(mean=('mean','min'), size=('size','max'))
    elif scan.duplicated(merge_keys).any():
        aggregation = 'Signed injection scan'
        scan['sign'] = np.sign(scan.mu_res_hz_per_s)
        merge_keys += ['sign']
        observed = by_sign
    else:
        aggregation = 'Mean across signed injections'
        observed = rd.groupby(merge_keys).correct.agg(['mean','size']).reset_index()
    compared = scan.merge(observed, on=merge_keys, validate='one_to_one')
    if len(compared) != len(scan) or len(compared) != len(observed):
        raise ValueError('Rate aggregate and detail grids differ')
    close(compared.accuracy, compared['mean'], 'Rate scan differs from per-frame outcomes')
    close(compared['count'], compared['size'], 'Rate count differs from per-frame outcomes')
    envelope_path = path(rate_rule_meta['response_scan'])
    verified_scan = pd.read_csv(envelope_path)
    worst = by_sign.groupby(['snr_db', 'gamma_res'])['mean'].min().reset_index(name='correct')
    checked_envelope = verified_scan.merge(worst, on=['snr_db','gamma_res'], validate='one_to_one')
    if len(checked_envelope) != len(worst) or len(checked_envelope) != len(verified_scan):
        raise ValueError('Worst-sign envelope grid differs from per-frame scan')
    close(checked_envelope.accuracy, checked_envelope.correct, 'Worst-sign envelope differs from signed outcomes')
    evidence = [args.classification, args.operating_rule, args.joint_operating_rule, args.joint_metadata,
                checkpoint, config_path, pilot_path, rate_bootstrap_path, joint_bootstrap_path,
                rate_bootstrap_path.with_suffix('.json'), joint_bootstrap_path.with_suffix('.json'),
                rate_detail_path, joint_detail_path, envelope_path]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}
    return tf, dict(front_end='dcft_acquisition', checkpoint=str(checkpoint.relative_to(ROOT)),
        n=n, sample_rate_hz=pilot_cfg['sample_rate_hz'], frame_duration_s=tf, dcft_config=dcft_cfg,
        rate_scan_lineage='No native checkpoint metadata was saved by the rate scanner. Aggregate/detail consistency and pure-rate per-frame equality with the documented joint run were verified.',
        matched_rate_joint_outcomes=len(matched), matched_prediction_disagreements=0,
        calibration_curve_source=str(envelope_path.relative_to(ROOT)),
        raw_scan_aggregation=aggregation+'. Panel (a) uses the verified worst-sign envelope.',
        test_quantiles_recomputed_from=str(pilot_path.relative_to(ROOT)), sha256=hashes), verified_scan


def render_joint_screening(values, output):
    """One standalone joint-error panel to pair with an existing calibration plot."""
    set_ieee_trans_style()
    size = (2.65, 2.65)
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=.22, right=.98, bottom=.21, top=.96)
    styles = [('_point', '#222222', '-', '*', 'Point threshold'),
              ('_simultaneous_lcb95', '#1677C8', '--', 'o', 'Simultaneous 95% LCB'),
              ('_p90', '#D55E00', '-.', 's', 'Measured P90'),
              ('_p95', '#009E73', ':', '^', 'Measured P95')]
    for suffix, color, linestyle, marker, label in styles:
        ax.plot(values.snr_db, values['joint'+suffix], color=color, linestyle=linestyle,
                marker=marker, markerfacecolor='white', markeredgewidth=.75,
                markersize=3 if marker != '*' else 5, linewidth=1.1, label=label)
    ax.set(xlim=(values.snr_db.min()-.7, values.snr_db.max()+.7),
           ylim=(0, 4), yticks=np.arange(0, 4.1, 1), xticks=values.snr_db,
           xlabel='Calibration SNR (dB)', ylabel='Joint residual phase bound (rad)')
    format_ieee_axis(ax)
    ax.tick_params(labelsize=9.2, length=2.5, pad=2)
    ax.legend(loc='upper right', fontsize=8.1, frameon=True, framealpha=1,
              fancybox=False, edgecolor='0.6', borderpad=.25, labelspacing=.18,
              handlelength=1.3, handletextpad=.4, borderaxespad=.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.pdf', '.png'):
        fig.savefig(output.with_suffix(suffix), dpi=600,
                    bbox_inches=Bbox.from_bounds(0, 0, *size), pad_inches=0)
    plt.close(fig)


def render_calibration_panel(scan, values, output):
    """Match the standalone Fresnel panels without changing the plotted metrics."""
    set_ieee_trans_style()
    panel_size = (2.65, 2.65)
    figures, axes = [], []
    for _ in range(1):
        fig, ax = plt.subplots(figsize=panel_size)
        # Leave enough room for the rightmost 1.2 tick label on panel (a).
        fig.subplots_adjust(left=0.22, right=0.94, bottom=0.21, top=0.96)
        figures.append(fig)
        axes.append(ax)

    colors = ['#222222', '#D62728', '#1677C8', '#2E8B57', '#9467BD']
    markers = ['o', 's', '^', 'D', 'v']
    response = axes[0]
    for i, (snr, group) in enumerate(scan.groupby('snr_db', sort=True)):
        group = group.sort_values('gamma_res')
        baseline = group.loc[np.isclose(group.gamma_res, 0), 'accuracy'].item()
        loss = 100 * (baseline - group.accuracy.to_numpy())
        every = [j for j, x in enumerate(group.gamma_res)
                 if np.isclose(x, np.arange(0, 1.21, .2)).any()]
        response.plot(group.gamma_res, loss, color=colors[i], marker=markers[i],
                      markevery=every, markersize=2.2, markerfacecolor='white',
                      markeredgewidth=.65, linewidth=1.0, label=f'{snr:g} dB')
        point = values.loc[values.snr_db == snr, 'rate_point'].item()
        star_loss = 100 * (baseline - group.loc[np.isclose(group.gamma_res, point), 'accuracy'].item())
        response.scatter(point, star_loss, marker='*', s=31, color=colors[i],
                         edgecolor='white', linewidth=.45, zorder=6)
    response.axhline(2, color='0.4', linestyle='--', linewidth=1.0, label='2-pp budget')
    response.scatter([], [], marker='*', s=31, color='0.4', label=r'$\gamma^{\star}_{\rm AMC}$')
    response.set(xlim=(0, 1.2), ylim=(-1, 25), xticks=np.arange(0, 1.21, .2))
    response.set_xlabel(r'Residual severity $\gamma_{\rm res}$', fontsize=10.5, labelpad=3)
    response.set_ylabel('Worst-sign accuracy loss (pp)', fontsize=10.5)

    legend_style = dict(fontsize=8.6, frameon=True, framealpha=1, edgecolor='0.75',
                        borderpad=.25, labelspacing=.14, handlelength=1.3,
                        handletextpad=.4, borderaxespad=.25)
    for ax in axes:
        format_ieee_axis(ax)
        ax.tick_params(labelsize=9.2, length=2.5, pad=2)
    response.legend(title='Calibration SNR', title_fontsize=8.6, loc='upper left',
                    ncol=2, columnspacing=.45, **legend_style)

    output.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for fig in figures:
        panel = output
        for extension in ('.pdf', '.png'):
            destination = panel.with_suffix(extension)
            fig.savefig(destination, dpi=600,
                        bbox_inches=Bbox.from_bounds(0, 0, *panel_size), pad_inches=0)
            saved.append(destination)
        plt.close(fig)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', choices=('calibration', 'joint-screening'), default='joint-screening',
                        help='Current standalone joint screening (default) or accuracy-loss calibration.')
    parser.add_argument('--classification', type=path, default=None)
    parser.add_argument('--operating-rule', type=path, default=CALIBRATION/'rate_operating.csv')
    parser.add_argument('--joint-operating-rule', type=path, default=CALIBRATION/'joint_operating.csv')
    parser.add_argument('--joint-metadata', type=path, default=CALIBRATION/'joint_metadata.json')
    parser.add_argument('--output', type=path, default=None)
    parser.add_argument('--audit-dir', type=path, default=None)
    args = parser.parse_args()
    if args.classification is None:
        args.classification = CALIBRATION / ('rate_envelope.csv' if args.layout == 'calibration' else 'rate_scan.csv')
    if args.output is None:
        filename = {'calibration':'gamma_operating_rule_integrated_ieee_a.pdf',
                    'joint-screening':'carrier_error_screening_joint.pdf'}[args.layout]
        args.output = ROOT / 'outputs/figures/paper' / filename
    if args.audit_dir is None:
        args.audit_dir = ROOT/'outputs/review'/args.output.stem
    scan, rate, joint = (pd.read_csv(p) for p in (args.classification,args.operating_rule,args.joint_operating_rule))
    if args.layout == 'calibration':
        tf = read_json(args.joint_metadata)['frame_duration_s']
        scan, values, _ = prepare_screening(scan, rate, joint, tf)
        for saved in render_calibration_panel(scan, values, args.output):
            print(f'Figure: {saved}')
        return
    tf, provenance, scan = audit_sources(args, scan, rate, joint)
    scan, values, checked = prepare_screening(scan, rate, joint, tf)
    render_joint_screening(values, args.output)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    values.to_csv(args.audit_dir/'screening_values.csv', index=False)
    report = dict(delta=DELTA, provenance=provenance, verified_flags=checked,
                  inputs={key:str(getattr(args,key).relative_to(ROOT)) for key in ('classification','operating_rule','joint_operating_rule')},
                  satisfied_snrs={k:values.loc[values[k], 'snr_db'].tolist() for k in values if k.endswith('_satisfied')},
                  five_db=values.loc[np.isclose(values.snr_db,5)].to_dict(orient='records'),
                  figure=dict(path=str(args.output.relative_to(ROOT)), layout=args.layout,
                              width_inches=2.65,
                              height_inches=2.65,
                              font='Times New Roman',axis_label_pt=10,
                              legend_pt=8.1,scale='linear'))
    (args.audit_dir/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    row=values.loc[np.isclose(values.snr_db,5)].iloc[0]
    def screening_sentence(kind, label, percentile):
        accepted = report['satisfied_snrs'][f'{kind}_{percentile}_satisfied']
        location = ('at none of the evaluated calibration SNRs' if not accepted else
                    'only at '+', '.join(f'{x:g}' for x in accepted)+' dB')
        return f'The {label} {percentile.upper()} satisfies the simultaneous-envelope screening criterion {location}. '
    text = ('Caption: Joint carrier-error thresholds and measured error quantiles.\n\n'
                'LCB denotes the Bonferroni-adjusted simultaneous 95% monotone lower confidence envelope.\n\n'
                + ''.join(screening_sentence('joint','joint-error',q) for q in ('p90','p95'))
                + f'At 5 dB, the point threshold and lower envelope both equal {row.joint_point:.3f} rad, '
                + f'while measured P90 and P95 are {row.joint_p90:.3f} and {row.joint_p95:.3f} rad. '
                + 'Failure of this empirical screening criterion does not establish that the actual accuracy loss exceeds the budget.\n')
    (args.audit_dir/'caption_and_findings.md').write_text(text,encoding='utf-8')
    print(values.to_string(index=False))
    print(f'Figure: {args.output}\nAudit: {args.audit_dir}')


if __name__ == '__main__':
    main()
