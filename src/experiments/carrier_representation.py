"""Matched Protocol-B carrier x representation experiment on the paper's main data.

Only orchestration helpers are imported from frame_length. No campaign data,
estimator settings, or independently generated frames are used.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import pandas as pd
import yaml

from src.experiments.frame_length import module, run_step, write_json
from src.drc_hoc.compensation import compensate_full_doppler
from src.utils.math_utils import complex_to_iq, to_complex

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/processed/leo_7mods_joint_practical.h5'
SPLITS = ROOT / 'data/splits/leo_7mods_joint_practical_splits.npz'
PILOT = ROOT / 'data/features/dcft_acquisition/protocol_b_pilot.h5'
MAIN_FEATURE = ROOT / 'data/features/dcft_acquisition/protocol_b_iqcomp.h5'
MAIN_SYMBOL = ROOT / 'data/features/dcft_acquisition/protocol_b_symbol_exact.h5'
NAME = 'carrier_representation_protocol_b'
SEEDS = (41, 73, 107, 149, 211)
MODES = ('no_comp', 'cfo_only', 'proposed', 'oracle')
REPS = dict(iq_only='configs/model/dualnet_iq_only.yaml',
            cd_only='configs/model/dualnet_evm_only.yaml',
            fusion='configs/model/dualnet_iq_evm.yaml')
MODULATIONS = ('BPSK', 'QPSK', '8PSK', '16QAM', '64QAM', '16APSK', '32APSK')
COUNTERFACTUALS = tuple(m for m in MODES if m != 'proposed')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def paths(smoke=False):
    name = NAME + ('_smoke' if smoke else '')
    return dict(root=ROOT / 'outputs/results' / name,
                features=ROOT / 'data/features' / name,
                checkpoints=ROOT / 'outputs/checkpoints' / name,
                splits=ROOT / 'outputs/results' / name / 'splits.npz',
                estimates=ROOT / 'data/features' / name / 'joint_estimates.h5')


def feature(p, mode):
    return p['features'] / (mode + '.h5')


def process_waveform(iq, fs, f0, mu, mode, true_f0=0., true_mu=0.):
    if mode == 'no_comp':
        return iq.copy()
    if mode not in MODES:
        raise ValueError(mode)
    fd, rate = (true_f0, true_mu) if mode == 'oracle' else (f0, mu if mode == 'proposed' else 0.)
    result = compensate_full_doppler(to_complex(iq), sample_rate_hz=fs,
        fd0_hat_hz=float(fd), mu_hat_hz_per_s=float(rate), centered=False)
    return complex_to_iq(result, layout='channel_first').astype(np.float32)


_worker = {}


def initialize_worker(estimates):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    helper = module('09_precompute_symbol_constellation.py')
    _worker.update(raw=h5py.File(RAW, 'r'), estimates=h5py.File(estimates, 'r'), helper=helper,
        taps=helper.rrc_filter(.35, 8, 8),
        constellations={m: helper.get_constellation(m).astype(np.complex128) for m in MODULATIONS})


def descriptor(iq, pilot_indices, pilot_symbols):
    """Receiver-only construction, including newly computed pilot residuals."""
    h, const = _worker['helper'], _worker['constellations']
    matched = np.convolve(to_complex(iq), _worker['taps'], mode='same')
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


def feature_batch(indices):
    raw, estimates = _worker['raw'], _worker['estimates']
    values = {m: ([], []) for m in COUNTERFACTUALS}
    for i in indices:
        iq = raw['iq'][i]
        for mode in COUNTERFACTUALS:
            transformed = process_waveform(iq, float(raw['fs'][i]),
                estimates['pilot_fd0_hat'][i], estimates['pilot_mu_hat'][i], mode,
                raw['fd0'][i], raw['mu'][i])
            cd, names = descriptor(transformed, raw['pilot_indices'][i], raw['pilot_symbols'][i])
            values[mode][0].append(transformed)
            values[mode][1].append(cd)
    return indices, {m: (np.asarray(v[0]), np.asarray(v[1])) for m, v in values.items()}, names


def audit(p, smoke):
    for key in ('root', 'features', 'checkpoints'):
        p[key].mkdir(parents=True, exist_ok=True)
    original = dict(np.load(SPLITS))
    with h5py.File(RAW) as raw, h5py.File(PILOT) as pilot, h5py.File(MAIN_FEATURE) as main, h5py.File(MAIN_SYMBOL) as symbol:
        assert raw['iq'].shape == (30800, 2, 8192)
        source_metadata = json.loads(raw['meta/summary_json'][()])
        assert source_metadata['dataset_type'] == 'snr_balanced_split'
        assert source_metadata['impairments'] == dict(fd0_range_hz=[-500., 500.],
            fractional_timing_range_samples=[-.5, .5], channel_type='rician',
            rician_k_db=10., phase_noise_std_rad=.0001, phase_noise_mode='random_walk')
        write_json(p['root'] / 'data_lineage.json', dict(raw_metadata=source_metadata,
            raw_sha256=digest(RAW), generator='scripts/03_generate_snr_balanced_eval_dataset.py',
            generator_sha256=digest(ROOT / 'scripts/03_generate_snr_balanced_eval_dataset.py'),
            receiver_input='Residual fd0 recorded in the simulator, without additional coarse correction.',
            oracle_reference='Recorded simulator fd0 and mu. Fractional timing remains unchanged.'))
        np.testing.assert_array_equal(np.sort(np.concatenate(list(original.values()))), np.arange(30800))
        assert {k: len(v) for k, v in original.items()} == dict(train=15400, val=7700, test=7700)
        assert np.all(raw['fs'][:] == 200000)
        assert pilot.attrs['pilot_estimator_type'] == 'dcft_acquisition'
        dcft = json.loads(pilot.attrs['dcft_config_json'])
        assert dcft == dict(coarse_mu_step_hz_per_s=320., fft_size=1024, peak_exclude_bins=2, unwrap_centered_cfo=False)
        assert pilot['pilot_valid'][:].all() and main['done'][:].all()
        assert main.attrs['method'] == 'dcft_acquisition'
        assert (ROOT / main.attrs['mu_feature_data']).resolve() == PILOT
        assert (ROOT / main.attrs['raw_data']).resolve() == RAW
        for key in ('label', 'snr_db'):
            np.testing.assert_array_equal(main[key][:], raw[key][:])
            np.testing.assert_array_equal(symbol[key][:], raw[key][:])
            np.testing.assert_array_equal(pilot[key][:], raw[key][:])
        np.testing.assert_array_equal(main['pilot_fd0_hat'][:], pilot['pilot_fd0_hat'][:])
        np.testing.assert_array_equal(main['mu_hat'][:], pilot['pilot_mu_hat'][:])
        np.testing.assert_array_equal(main['evm_features'][:], symbol['evm_features'][:])
        cd_config = json.loads(symbol.attrs['config_json'])
        assert cd_config['candidate_score_mode'] == 'exact_mixture' and cd_config['snr_source'] == 'pilot_evm'
        assert cd_config['max_symbols'] == 512 and cd_config['samples_per_symbol'] == 8
        labels, snr = raw['label'][:], raw['snr_db'][:]
        chosen = original
        if smoke:
            chosen = {k: np.sort(np.concatenate([v[(labels[v] == label) & (snr[v] == level)][:2 if k == 'train' else 1]
                for label in range(7) for level in (-7, 2, 20)])) for k, v in original.items()}
        if p['splits'].exists():
            for k, ix in chosen.items():
                np.testing.assert_array_equal(np.load(p['splits'])[k], ix)
        elif smoke:
            np.savez_compressed(p['splits'], **chosen)
        else:
            shutil.copyfile(SPLITS, p['splits'])
        protocol = dict(version=1, smoke=smoke, raw_data=str(RAW), source_splits=str(SPLITS),
            source_splits_sha256=digest(SPLITS), splits_sha256=digest(p['splits']),
            pilot_source=str(PILOT), pilot_sha256=digest(PILOT),
            proposed_feature=str(MAIN_FEATURE), proposed_symbol=str(MAIN_SYMBOL),
            dcft=dcft, pilot_config=json.loads(pilot.attrs['pilot_mu_config_json']),
            descriptor_config=cd_config, seeds=[41] if smoke else list(SEEDS), modes=list(MODES),
            representations=list(REPS), N=8192, fs_hz=200000, T_f_s=8192/200000,
            split_counts={k: len(v) for k, v in chosen.items()},
            model_configs={k: yaml.safe_load((ROOT / v).read_text())['model'] for k, v in REPS.items()},
            train_config=yaml.safe_load((ROOT / 'configs/train/train_long.yaml').read_text())['train'],
            normalization='Per-frame I/Q zscore. CD mean/std fitted only to each cell training split. Frozen at evaluation.',
            joint_estimates='One cached joint acquisition per source frame, snapshotted once and shared by all cells.',
            oracle='Only true residual CFO/rate phase compensation. Descriptor consumes processed waveform and known pilots only.')
        if (p['root'] / 'protocol.json').exists():
            assert read_json(p['root'] / 'protocol.json') == protocol, 'Immutable protocol changed'
        write_json(p['root'] / 'protocol.json', protocol)
        if not p['estimates'].exists():
            with h5py.File(p['estimates'], 'w') as out:
                for key in ('pilot_fd0_hat', 'pilot_mu_hat', 'pilot_valid', 'label', 'snr_db'):
                    out.create_dataset(key, data=pilot[key][:])
                out.attrs['source_sha256'] = protocol['pilot_sha256']
                out.attrs['dcft_config_json'] = json.dumps(dcft)
        with h5py.File(p['estimates']) as out:
            assert out.attrs['source_sha256'] == protocol['pilot_sha256']
            for key in ('pilot_fd0_hat', 'pilot_mu_hat', 'pilot_valid'):
                np.testing.assert_array_equal(out[key][:], pilot[key][:])
        if not feature(p, 'proposed').exists():
            with h5py.File(feature(p, 'proposed'), 'w') as out:
                for key in main:
                    out[key] = h5py.ExternalLink(str(MAIN_FEATURE), key)
                for key, value in main.attrs.items():
                    out.attrs[key] = value
    initialize_worker(p['estimates'])
    checked = []
    try:
        with h5py.File(MAIN_FEATURE) as main:
            raw, estimates = _worker['raw'], _worker['estimates']
            for label in range(7):
                for level in np.unique(snr):
                    i = int(original['test'][(labels[original['test']] == label) & (snr[original['test']] == level)][0])
                    iq = process_waveform(raw['iq'][i], 200000, estimates['pilot_fd0_hat'][i], estimates['pilot_mu_hat'][i], 'proposed')
                    cd, _ = descriptor(iq, raw['pilot_indices'][i], raw['pilot_symbols'][i])
                    np.testing.assert_allclose(iq, main['iq_comp'][i], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(cd, main['evm_features'][i], atol=2e-5, rtol=2e-6)
                    checked.append(i)
    finally:
        _worker['raw'].close()
        _worker['estimates'].close()
    import torch
    from src.models.drc_dualnet import build_drc_dualnet
    torch.set_num_threads(1)
    model = build_drc_dualnet(dict(protocol['model_configs']['cd_only'], num_classes=7, hoc_dim=21, evm_dim=48)).eval()
    assert model.raw_stream is None
    with torch.no_grad():
        cd = torch.randn(2, 48)
        torch.testing.assert_close(model(None, None, evm_features=cd),
            model(torch.randn(2, 2, 8192), None, evm_features=cd), rtol=0, atol=0)
    write_json(p['root'] / 'input_audit.json', dict(passed=True, matched_proposed_frames=checked,
        cd_only_iq_invariance=True, main_split_counts={k: len(v) for k, v in original.items()},
        tested_split_counts={k: len(v) for k, v in chosen.items()}, dcft=dcft))
    print('Input lineage, 77 stratified Proposed features, and CD-only independence verified.', flush=True)


def build_features(p, workers=4):
    indices = np.sort(np.concatenate(list(dict(np.load(p['splits'])).values())))
    protocol = read_json(p['root'] / 'protocol.json')
    with ExitStack() as stack:
        raw = stack.enter_context(h5py.File(RAW))
        est = stack.enter_context(h5py.File(p['estimates']))
        files = {m: stack.enter_context(h5py.File(feature(p, m), 'a')) for m in COUNTERFACTUALS}
        for mode, out in files.items():
            if 'done' not in out:
                out.create_dataset('iq_comp', shape=(30800, 2, 8192), dtype='f4', chunks=(1, 2, 8192), compression='lzf')
                out.create_dataset('evm_features', shape=(30800, 48), dtype='f4')
                out.create_dataset('h_drc', shape=(30800, 21), dtype='f4')
                for key in ('gamma_hat', 'S_peak', 'V_hoc'):
                    out.create_dataset(key, shape=(30800,), dtype='f4')
                for key in ('label', 'snr_db', 'mu', 'fd0', 'fs', 'T'):
                    out.create_dataset(key, data=raw[key][:])
                for key in ('pilot_fd0_hat', 'pilot_mu_hat'):
                    out.create_dataset(key, data=est[key][:])
                out.create_dataset('mu_hat', data=est['pilot_mu_hat'][:])
                out.create_dataset('applied_fd0', data=raw['fd0'][:] if mode == 'oracle' else est['pilot_fd0_hat'][:] if mode == 'cfo_only' else np.zeros(30800))
                out.create_dataset('applied_mu', data=raw['mu'][:] if mode == 'oracle' else np.zeros(30800))
                out.create_dataset('done', shape=(30800,), dtype='bool')
                out.attrs['mode'] = mode
                out.attrs['config_json'] = json.dumps(protocol['descriptor_config'])
                out.attrs['protocol_sha256'] = digest(p['root'] / 'protocol.json')
            assert out.attrs['mode'] == mode
            assert out.attrs['protocol_sha256'] == digest(p['root'] / 'protocol.json')
        pending = indices[np.any([~out['done'][indices] for out in files.values()], axis=0)]
        batches = [pending[k:k+32] for k in range(0, len(pending), 32)]
        start = time.time()
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=(p['estimates'],)) as pool:
            for window in range(0, len(batches), workers * 2):
                futures = [pool.submit(feature_batch, ix) for ix in batches[window:window+workers*2]]
                for future in futures:
                    ix, values, names = future.result()
                    for mode, out in files.items():
                        out['iq_comp'][ix], out['evm_features'][ix] = values[mode]
                        if 'evm_feature_names' not in out:
                            out.create_dataset('evm_feature_names', data=np.asarray(names, dtype=h5py.string_dtype('utf-8')))
                        out['done'][ix] = True
                        out.flush()
                done = int(files['no_comp']['done'][indices].sum())
                write_json(p['root'] / 'status.json', dict(state='running', pid=os.getpid(), stage='features', frames_done=done, frames_total=len(indices), elapsed_s=time.time()-start))
                print(f'Counterfactual features: {done}/{len(indices)} frames, {time.time()-start:.1f}s', flush=True)
        for mode, out in files.items():
            assert out['done'][indices].all()
            assert np.isfinite(out['evm_features'][indices]).all()
            for key in ('label', 'snr_db'):
                np.testing.assert_array_equal(out[key][indices], raw[key][indices])
        for k in range(0, len(indices), 128):
            ix = indices[k:k+128]
            np.testing.assert_array_equal(files['no_comp']['iq_comp'][ix], raw['iq'][ix])
        np.testing.assert_array_equal(files['cfo_only']['applied_fd0'][:], est['pilot_fd0_hat'][:])
        assert np.all(files['cfo_only']['applied_mu'][:] == 0)
        np.testing.assert_array_equal(files['oracle']['applied_fd0'][:], raw['fd0'][:])
        np.testing.assert_array_equal(files['oracle']['applied_mu'][:], raw['mu'][:])
    write_json(p['root'] / 'feature_audit.json', dict(passed=True, frames=len(indices),
        no_comp_bit_identical=True, shared_cfo_verified=True, oracle_truth_only_used_for_phase=True))


def original_cell(rep, seed):
    branch = Path('protocol_b/proposed') if rep == 'fusion' else Path('representation_ablation/protocol_b') / ('constellation_only' if rep == 'cd_only' else rep)
    return (ROOT / 'outputs/checkpoints/dcft_acquisition' / branch / f'seed_{seed}/best.pt',
            ROOT / 'outputs/results/dcft_acquisition' / branch / f'seed_{seed}_test.csv')


def cell_directory(p, mode, rep, seed):
    return p['root'] / mode / rep / f'seed_{seed}'


def validate_predictions(output, p):
    frame = pd.read_csv(output).sort_values('index').reset_index(drop=True)
    indices = np.sort(np.load(p['splits'])['test'])
    np.testing.assert_array_equal(frame['index'], indices)
    with h5py.File(RAW) as raw:
        np.testing.assert_array_equal(frame.label, raw['label'][indices])
        np.testing.assert_allclose(frame.snr_db, raw['snr_db'][indices], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(frame.correct, (frame.label == frame.pred).astype(int))
    summary = read_json(output.with_suffix('.summary.json'))
    assert summary['split'] == 'test' and np.isclose(summary['accuracy'], frame.correct.mean())
    return frame


def validate_checkpoint(checkpoint, p, mode, rep, seed, reused=False):
    import torch
    from src.datasets.feature_dataset import compute_evm_stats
    obj = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = read_json(checkpoint.parent / 'run_config.json')
    assert obj['config'] == config, 'Checkpoint/run-config mismatch'
    protocol = read_json(p['root'] / 'protocol.json')
    assert config['seed'] == seed and config['model_name'] == 'drc_dualnet'
    assert config['model_config'] == protocol['model_configs'][rep]
    assert (ROOT / config['raw_data']).resolve() == RAW
    expected_feature = MAIN_FEATURE if reused else feature(p, mode)
    expected_symbol = MAIN_SYMBOL if reused else feature(p, mode)
    assert (ROOT / config['feature_data']).resolve() == expected_feature
    assert (ROOT / config['symbol_feature_data']).resolve() == expected_symbol
    assert digest(ROOT / config['splits']) == digest(SPLITS if reused else p['splits'])
    assert config['iq_source'] == 'comp' and config['iq_representation'] == 'iq' and config['iq_normalize'] == 'zscore'
    assert config['evm_feature_indices'] == list(range(48))
    for key, expected in protocol['train_config'].items():
        if key == 'num_workers':
            expected = 0
        if protocol['smoke'] and key in ('epochs', 'batch_size'):
            expected = 1 if key == 'epochs' else 8
        assert config['train_config'][key] == expected, (key, config['train_config'][key], expected)
    if rep != 'iq_only':
        assert config['standardize_evm'] and config['evm_stats'] is not None
        stats = compute_evm_stats(expected_symbol, np.load(p['splits'])['train'], feature_indices=list(range(48)))
        for key in ('mean', 'std'):
            np.testing.assert_array_equal(config['evm_stats'][key], stats[key])
    history = pd.read_csv(checkpoint.parent / 'history.csv')
    train_result = read_json(checkpoint.parent / 'train_result.json')
    assert np.isclose(history.val_acc.max(), train_result['best_acc'])
    assert np.isclose(obj['metrics']['val_acc'], history.val_acc.max())
    selected = history[history.epoch == obj['epoch']]
    assert len(selected) == 1 and np.isclose(selected.iloc[0].val_acc, obj['metrics']['val_acc'])
    return config


def evaluate(checkpoint, p, mode, output, device, **status):
    indices = np.sort(np.load(p['splits'])['test'])
    with h5py.File(feature(p, mode)) as features, h5py.File(RAW) as raw:
        assert features['done'][indices].all(), 'Incomplete test features'
        for key in ('label', 'snr_db'):
            np.testing.assert_array_equal(features[key][indices], raw[key][indices])
    command = [sys.executable, 'scripts/12_evaluate_model.py', '--checkpoint', checkpoint,
        '--raw-data', RAW, '--feature-data', feature(p, mode), '--symbol-feature-data', feature(p, mode),
        '--splits', p['splits'], '--split', 'test', '--model', 'drc_dualnet', '--output', output,
        '--summary-output', output.with_suffix('.summary.json'), '--batch-size', '128',
        '--num-workers', '0', '--device', device, '--strict', '--load-into-memory']
    run_step(command, output.with_suffix('.log'), output.with_suffix('.done.json'), p['root'], mode=mode, **status)
    return validate_predictions(output, p)


def record_cell(p, mode, rep, seed, checkpoint, reused=False, old_prediction=None):
    directory = cell_directory(p, mode, rep, seed)
    output = directory / 'test.csv'
    frame = validate_predictions(output, p)
    config = validate_checkpoint(checkpoint, p, mode, rep, seed, reused)
    protocol = read_json(p['root'] / 'protocol.json')
    write_json(directory / 'cell.json', dict(mode=mode, representation=rep, seed=seed,
        raw_data=str(RAW), splits=str(p['splits']), splits_sha256=digest(p['splits']),
        frontend=dict(dcft=protocol['dcft'], pilot=protocol['pilot_config']),
        protocol=str(p['root'] / 'protocol.json'), joint_estimates=str(p['estimates']),
        training_feature_data=config['feature_data'], training_symbol_feature_data=config['symbol_feature_data'],
        training_splits=config['splits'],
        feature_data=str(feature(p, mode)), checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
        run_config=str(checkpoint.parent / 'run_config.json'), prediction=str(output), prediction_sha256=digest(output),
        source_prediction=str(old_prediction) if old_prediction else None,
        reused=reused, samples=len(frame), accuracy=float(frame.correct.mean()),
        evm_stats=config['evm_stats'], iq_normalization=config['iq_normalize'],
        verified_test_indices_labels_snr=True, verified_train_statistics=True, verified_validation_best=True))


def reuse_proposed(p, device, representations=REPS):
    for seed in SEEDS:
        for rep in representations:
            checkpoint, old = original_cell(rep, seed)
            validate_checkpoint(checkpoint, p, 'proposed', rep, seed, reused=True)
            out = cell_directory(p, 'proposed', rep, seed) / 'test.csv'
            frame = evaluate(checkpoint, p, 'proposed', out, device, stage='verify_reuse', representation=rep, seed=seed)
            prior = pd.read_csv(old).sort_values('index').reset_index(drop=True)
            for key in ('index', 'label', 'snr_db', 'pred', 'correct'):
                np.testing.assert_array_equal(frame[key], prior[key])
            record_cell(p, 'proposed', rep, seed, checkpoint, reused=True, old_prediction=old)
            print(f'Reused and re-evaluated Proposed/{rep}/seed_{seed}', flush=True)
            report(p)


def train_cells(p, device, smoke):
    for seed in ((41,) if smoke else SEEDS):
        for mode in MODES:
            for rep, model_config in REPS.items():
                directory = cell_directory(p, mode, rep, seed)
                if (directory / 'cell.json').exists():
                    validate_predictions(directory / 'test.csv', p)
                    continue
                checkpoint_dir = p['checkpoints'] / mode / rep / f'seed_{seed}'
                command = [sys.executable, 'scripts/11_train_model.py', '--raw-data', RAW,
                    '--feature-data', feature(p, mode), '--symbol-feature-data', feature(p, mode),
                    '--splits', p['splits'], '--model', 'drc_dualnet', '--model-config', model_config,
                    '--train-config', 'configs/train/train_long.yaml', '--output-dir', checkpoint_dir,
                    '--seed', seed, '--device', device, '--num-workers', '0', '--iq-source', 'comp',
                    '--iq-representation', 'iq', '--iq-normalize', 'zscore', '--cache-iq']
                if smoke:
                    command += ['--epochs', '1', '--batch-size', '8']
                marker = checkpoint_dir / 'train.done.json'
                if (checkpoint_dir / 'last.pt').exists() and not marker.exists():
                    resumed = command + ['--resume', checkpoint_dir / 'last.pt']
                    run_step(resumed, checkpoint_dir / 'runner.log', checkpoint_dir / 'resume.done.json',
                        p['root'], stage='train', mode=mode, representation=rep, seed=seed)
                    identity = hashlib.sha256(json.dumps([str(x) for x in command]).encode()).hexdigest()
                    write_json(marker, dict(command_hash=identity, resumed=True))
                else:
                    run_step(command, checkpoint_dir / 'runner.log', marker, p['root'],
                        stage='train', mode=mode, representation=rep, seed=seed)
                checkpoint = checkpoint_dir / 'best.pt'
                validate_checkpoint(checkpoint, p, mode, rep, seed)
                evaluate(checkpoint, p, mode, directory / 'test.csv', device,
                    stage='evaluate', representation=rep, seed=seed)
                record_cell(p, mode, rep, seed, checkpoint)
                print(f'Completed {mode}/{rep}/seed_{seed}', flush=True)
                report(p)


def frozen_diagnostic(p, device, smoke):
    for seed in ((41,) if smoke else SEEDS):
        source = read_json(cell_directory(p, 'proposed', 'fusion', seed) / 'cell.json')
        checkpoint = Path(source['checkpoint'])
        config = validate_checkpoint(checkpoint, p, 'proposed', 'fusion', seed, source['reused'])
        assert config['evm_stats'] is not None
        for mode in MODES:
            output = p['root'] / 'frozen_diagnostic' / mode / f'seed_{seed}.csv'
            frame = evaluate(checkpoint, p, mode, output, device, stage='frozen_diagnostic', seed=seed)
            if mode == 'proposed':
                original = validate_predictions(Path(source['prediction']), p)
                np.testing.assert_array_equal(frame.pred, original.pred)
            write_json(output.with_suffix('.manifest.json'), dict(mode=mode, seed=seed,
                checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                feature_data=str(feature(p, mode)), raw_data=str(RAW), splits=str(p['splits']),
                prediction=str(output), prediction_sha256=digest(output), frozen_evm_stats=config['evm_stats'],
                frozen_iq_normalization=config['iq_normalize'], training=False, statistics_refitted=False))
            report(p)


def accuracy_rows(frame, **tags):
    rows = [dict(**tags, scope='overall', snr_db='all', samples=len(frame), accuracy_percent=100*frame.correct.mean())]
    rows += [dict(**tags, scope='snr', snr_db=float(snr), samples=len(g), accuracy_percent=100*g.correct.mean())
             for snr, g in frame.groupby('snr_db')]
    return rows


def aggregate(frame, groups, value='accuracy_percent'):
    return frame.groupby(groups, dropna=False, sort=False)[value].agg(
        n='count', mean='mean', sample_sd='std').reset_index()


def paired_rows(frame):
    """First subtract within matched seed, then aggregate signed differences."""
    result = []
    carrier_pairs = (('cfo_only', 'no_comp'), ('proposed', 'cfo_only'), ('proposed', 'no_comp'), ('oracle', 'proposed'))
    for (scope, snr, seed), group in frame.groupby(['scope', 'snr_db', 'seed'], sort=False):
        lookup = {(r.mode, r.representation): r.accuracy_percent for r in group.itertuples()}
        def add(kind, name, terms):
            if all(key in lookup for sign, key in terms):
                result.append(dict(kind=kind, contrast=name, scope=scope, snr_db=snr, seed=seed,
                    difference_pp=sum(sign*lookup[key] for sign, key in terms)))
        for first, second in carrier_pairs:
            for rep in REPS:
                add('carrier', f'{first} - {second} | {rep}', [(1, (first, rep)), (-1, (second, rep))])
            for other in ('iq_only', 'cd_only'):
                add('difference_in_differences', f'({first} - {second}) | fusion - {other}',
                    [(1, (first, 'fusion')), (-1, (second, 'fusion')), (-1, (first, other)), (1, (second, other))])
        for mode in MODES:
            for other in ('iq_only', 'cd_only'):
                add('representation', f'fusion - {other} | {mode}', [(1, (mode, 'fusion')), (-1, (mode, other))])
    return pd.DataFrame(result)


def report(p):
    protocol = read_json(p['root'] / 'protocol.json')
    seeds = protocol['seeds']
    rows, missing = [], []
    for mode in MODES:
        for rep in REPS:
            for seed in seeds:
                directory = cell_directory(p, mode, rep, seed)
                if not (directory / 'cell.json').exists():
                    missing.append(dict(mode=mode, representation=rep, seed=seed))
                    continue
                manifest = read_json(directory / 'cell.json')
                assert manifest['prediction_sha256'] == digest(directory / 'test.csv')
                assert manifest['checkpoint_sha256'] == digest(manifest['checkpoint'])
                assert manifest['splits_sha256'] == digest(p['splits'])
                frame = validate_predictions(directory / 'test.csv', p)
                rows.extend(accuracy_rows(frame, mode=mode, representation=rep, seed=seed))
    summary = None
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(p['root'] / 'seed_accuracy.csv', index=False)
        summary = aggregate(frame, ['mode', 'representation', 'scope', 'snr_db'])
        summary.to_csv(p['root'] / 'accuracy_summary.csv', index=False)
        pairs = paired_rows(frame)
        if len(pairs):
            pairs.to_csv(p['root'] / 'paired_seed_differences.csv', index=False)
            aggregate(pairs, ['kind', 'contrast', 'scope', 'snr_db'], 'difference_pp').to_csv(
                p['root'] / 'paired_difference_summary.csv', index=False)
    table = []
    for mode in MODES:
        row = dict(carrier=mode)
        for rep in REPS:
            found = None if summary is None else summary[(summary['mode'] == mode) & (summary.representation == rep) & (summary.scope == 'overall')]
            if found is None or found.empty:
                row[rep] = 'Pending (0/' + str(len(seeds)) + ')'
            else:
                entry = found.iloc[0]
                sd = f'{entry.sample_sd:.2f}' if entry.n > 1 else 'NA'
                row[rep] = f'{entry["mean"]:.2f} +/- {sd} ({int(entry.n)}/{len(seeds)})'
        table.append(row)
    pd.DataFrame(table).to_csv(p['root'] / 'main_table.csv', index=False)
    frozen_rows, frozen_missing = [], []
    for mode in MODES:
        for seed in seeds:
            output = p['root'] / 'frozen_diagnostic' / mode / f'seed_{seed}.csv'
            if not output.with_suffix('.manifest.json').exists():
                frozen_missing.append(dict(mode=mode, seed=seed))
                continue
            manifest = read_json(output.with_suffix('.manifest.json'))
            assert manifest['prediction_sha256'] == digest(output)
            frozen_rows.extend(accuracy_rows(validate_predictions(output, p), mode=mode, seed=seed))
    if frozen_rows:
        frozen = pd.DataFrame(frozen_rows)
        frozen.to_csv(p['root'] / 'frozen_seed_accuracy.csv', index=False)
        aggregate(frozen, ['mode', 'scope', 'snr_db']).to_csv(p['root'] / 'frozen_accuracy_summary.csv', index=False)
        contrasts = []
        for (scope, snr, seed), group in frozen.groupby(['scope', 'snr_db', 'seed'], sort=False):
            values = dict(zip(group['mode'], group.accuracy_percent))
            if 'proposed' in values:
                contrasts += [dict(mode=m, scope=scope, snr_db=snr, seed=seed, difference_pp=v-values['proposed']) for m, v in values.items()]
        if contrasts:
            contrasts = pd.DataFrame(contrasts)
            contrasts.to_csv(p['root'] / 'frozen_paired_seed_differences.csv', index=False)
            aggregate(contrasts, ['mode', 'scope', 'snr_db'], 'difference_pp').to_csv(p['root'] / 'frozen_paired_difference_summary.csv', index=False)
    completion = dict(expected_cells=12*len(seeds), completed_cells=12*len(seeds)-len(missing),
        missing_cells=missing, expected_frozen_evaluations=4*len(seeds),
        completed_frozen_evaluations=4*len(seeds)-len(frozen_missing), missing_frozen_evaluations=frozen_missing,
        smoke=protocol['smoke'])
    write_json(p['root'] / 'completeness.json', completion)
    if not missing and not frozen_missing and not protocol['smoke'] and not os.environ.get('LEO_TABLES_ONLY'):
        write_manuscript(p, summary)
    return completion


def write_manuscript(p, summary):
    def main(mode, rep):
        r = summary[(summary['mode'] == mode) & (summary.representation == rep) & (summary.scope == 'overall')].iloc[0]
        return f'{r["mean"]:.2f} +/- {r.sample_sd:.2f}%'
    differences = pd.read_csv(p['root'] / 'paired_difference_summary.csv')
    def delta(contrast):
        r = differences[(differences.contrast == contrast) & (differences.scope == 'overall')].iloc[0]
        return f'{r["mean"]:+.2f} +/- {r.sample_sd:.2f}'
    text = 'Protocol B was evaluated on the same 7,700 test frames at N = 8,192 with five matched training seeds. '
    text += 'All reported spreads are sample standard deviations across seeds. '
    text += 'Each carrier and representation combination was trained separately using its own training descriptor statistics and validation-selected checkpoint. '
    text += 'The no-compensation, CFO-only, proposed, and oracle settings achieved fusion accuracies of '
    text += ', '.join(main(mode, 'fusion') for mode in MODES) + ', respectively. '
    text += 'Relative to CFO-only compensation, the proposed joint correction changed accuracy by '
    text += ', '.join(delta(f'proposed - cfo_only | {rep}') for rep in REPS) + ' percentage points for I/Q-only, CD-only, and I/Q + CD, respectively. '
    text += 'The corresponding differences in compensation gain between fusion and I/Q-only and between fusion and CD-only were '
    text += delta('(proposed - cfo_only) | fusion - iq_only') + ' and ' + delta('(proposed - cfo_only) | fusion - cd_only') + ' percentage points. '
    text += 'These signed contrasts quantify the dependence of compensation benefit on the input representation.\n\n'
    frozen = pd.read_csv(p['root'] / 'frozen_accuracy_summary.csv')
    contrasts = pd.read_csv(p['root'] / 'frozen_paired_difference_summary.csv')
    text += 'In a separate diagnostic, the five proposed fusion models and their training normalization statistics were frozen. '
    for mode in MODES:
        r = frozen[(frozen['mode'] == mode) & (frozen.scope == 'overall')].iloc[0]
        d = contrasts[(contrasts['mode'] == mode) & (contrasts.scope == 'overall')].iloc[0]
        text += f'Switching to {mode.replace("_", " ")} yielded {r["mean"]:.2f} +/- {r.sample_sd:.2f}% accuracy, with a paired change of {d["mean"]:+.2f} +/- {d.sample_sd:.2f} percentage points relative to the proposed front end. '
    text += 'This diagnostic measures sensitivity to front-end switching and may include an input distribution shift. It is distinct from the separately trained factorial comparison.\n'
    (p['root'] / 'manuscript_results.md').write_text(text, encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--stages', nargs='+', choices=['audit', 'features', 'reuse', 'reuse_fusion', 'train', 'diagnostic', 'report'])
    args = parser.parse_args(argv)
    p = paths(args.smoke)
    p['root'].mkdir(parents=True, exist_ok=True)
    stages = args.stages or (['audit', 'features', 'train', 'diagnostic', 'report'] if args.smoke else ['audit', 'features', 'reuse', 'diagnostic', 'train', 'report'])
    if not args.smoke and any(s in stages for s in ('features', 'train', 'diagnostic')):
        smoke_report = read_json(paths(True)['root'] / 'completeness.json')
        assert smoke_report['completed_cells'] == 12 and smoke_report['completed_frozen_evaluations'] == 4, 'Complete the smoke run first'
    lock = p['root'] / 'campaign.lock'
    descriptor_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor_fd, str(os.getpid()).encode())
    os.close(descriptor_fd)
    try:
        for stage in stages:
            print(f'=== {stage} ===', flush=True)
            write_json(p['root'] / 'status.json', dict(state='running', pid=os.getpid(), stage=stage))
            if stage == 'audit': audit(p, args.smoke)
            elif stage == 'features': build_features(p, args.workers)
            elif stage == 'reuse':
                assert not args.smoke
                reuse_proposed(p, args.device)
            elif stage == 'reuse_fusion':
                assert not args.smoke
                reuse_proposed(p, args.device, ('fusion',))
            elif stage == 'train': train_cells(p, args.device, args.smoke)
            elif stage == 'diagnostic': frozen_diagnostic(p, args.device, args.smoke)
            elif stage == 'report': report(p)
        completion = report(p)
        complete = not completion['missing_cells'] and not completion['missing_frozen_evaluations']
        write_json(p['root'] / 'status.json', dict(state='complete' if complete else 'stages_complete', pid=os.getpid(), **completion))
    except Exception as exc:
        write_json(p['root'] / 'status.json', dict(state='failed', pid=os.getpid(), error=repr(exc)))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
