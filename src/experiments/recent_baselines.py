"""Validate and publish the expanded default-channel comparison, without TeX."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/results/baseline_comparison'


def runner():
    spec = importlib.util.spec_from_file_location('recent_baseline_runner', ROOT/'scripts/15_run_dcft_seeds.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit(require_complete=True):
    run = runner()
    cfg = run.protocol_inputs('B')
    with np.load(ROOT/cfg['eval_splits']) as splits:
        groups = {key: np.sort(splits[key]) for key in ('train', 'val', 'test')}
    assert [len(groups[k]) for k in ('train', 'val', 'test')] == [15400, 7700, 7700]
    for a, b in (('train','val'), ('train','test'), ('val','test')):
        assert not np.intersect1d(groups[a], groups[b]).size
    with h5py.File(ROOT/cfg['train_feature']) as feature:
        assert feature['iq_comp'].shape == (30800, 2, 8192)
        assert feature.attrs['method'] == 'dcft_acquisition'
    pilot_path = ROOT/'data/features/dcft_acquisition/protocol_b_pilot.summary.json'
    pilot = json.loads(pilot_path.read_text())
    assert pilot['estimator_type'] == 'dcft_acquisition'
    manifest = []
    missing = []
    for method, (model, _, _) in run.METHODS.items():
        for seed in run.SEEDS:
            prediction = run.prediction_path('B', method, seed)
            checkpoint = ROOT/f'outputs/checkpoints/dcft_acquisition/protocol_b/{method}/seed_{seed}/best.pt'
            if not prediction.exists() or not prediction.with_suffix('.summary.json').exists() or not (checkpoint.parent/'train_result.json').exists():
                missing.append(dict(method=method, seed=seed))
                continue
            run.validate_test_predictions(prediction, cfg)
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            config = saved['config']
            assert config['seed'] == seed and config['model_name'] == model
            for key, source in (('raw_data', 'train_raw'), ('feature_data', 'train_feature'), ('splits', 'train_splits')):
                assert (ROOT/config[key]).resolve() == (ROOT/cfg[source]).resolve(), (method, seed, key)
            assert config['iq_source'] == 'comp' and config['iq_representation'] == 'iq'
            if method in ('stfgcn', 'tldnn'):
                assert config['symbol_feature_data'] is None
                assert config['iq_normalize'] == ('none' if method == 'tldnn' else 'zscore')
                assert config['train_config']['epochs'] == 100
            history = pd.read_csv(checkpoint.parent/'history.csv')
            training = json.loads((checkpoint.parent/'train_result.json').read_text())
            assert np.isclose(training['best_acc'], history.val_acc.max())
            assert np.isclose(saved['metrics']['val_acc'], history.val_acc.max())
            meta = json.loads(prediction.with_suffix('.summary.json').read_text())
            assert (ROOT/meta['checkpoint']).resolve() == checkpoint.resolve()
            manifest.append(dict(method=method, seed=seed, data=cfg['train_raw'],
                splits=cfg['train_splits'], features=cfg['train_feature'],
                normalization=config['iq_normalize'], model_config=config['model_config'],
                train_config=config['train_config'], epochs=len(history),
                checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint),
                predictions=str(prediction.relative_to(ROOT)), predictions_sha256=sha(prediction)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'recent_baselines_manifest.json').write_text(json.dumps(dict(
        complete=not missing, expected_cells=45, completed_cells=len(manifest), missing=missing,
        test_frames=7700, frame_length=8192,
        frontend=pilot, split_sha256=sha(ROOT/cfg['train_splits']), runs=manifest,
        stfgcn_source='b77515c6346da33c07af881503a723692cf51775',
        tldnn_source='817707304de560d091ebde0bb2b6575939af45af',
        adaptation_notes='docs/recent_baselines.md'), indent=2)+'\n', encoding='utf-8')
    if missing and require_complete:
        raise ValueError(f"Default-channel comparison incomplete: {len(manifest)}/45 cells")
    return manifest


def publish():
    audit()
    run = runner()
    backup = ROOT/'outputs/backups'/('before_nine_model_publication_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    backup.mkdir(parents=True, exist_ok=True)
    for path in list(OUT.glob('*.csv')) + list(OUT.glob('*.json')) + list((ROOT/'outputs/figures/paper').glob('paper_baseline_protocol_b_accuracy_vs_snr.*')):
        shutil.copy2(path, backup/path.name)
    run.five_seed_report(require_complete=True, publish_costs=False)
    command = [sys.executable, 'scripts/37_benchmark_paper_models.py', '--protocol-b',
        '--raw-data', run.DATA['raw'], '--feature-data', run.DATA['feature'],
        '--symbol-feature-data', run.DATA['symbol'],
        '--summary', 'outputs/results/baseline_comparison/seed_summary.csv',
        '--output', 'outputs/results/baseline_comparison/protocol_b_accuracy_complexity.csv',
        '--device', 'cpu', '--overwrite']
    subprocess.run(command, cwd=ROOT, check=True)
    run.five_seed_report(require_complete=True)
    subprocess.run([sys.executable, 'scripts/42_plot_protocol_b_accuracy_vs_snr.py', '--protocol', 'B'], cwd=ROOT, check=True)
    figure = ROOT/'outputs/figures/paper/paper_baseline_protocol_b_accuracy_vs_snr.pdf'
    review = ROOT/'outputs/review/recent_baselines'
    review.mkdir(parents=True, exist_ok=True)
    subprocess.run(['pdftoppm', '-singlefile', '-scale-to', '1500', '-png', str(figure), str(review/'comparison')], check=True)
    (OUT/'publication_status.json').write_text(json.dumps(dict(
        status='published', cells=len(run.PUBLICATION_METHODS)*len(run.SEEDS),
        publication_methods=list(run.PUBLICATION_METHODS), archived_methods=['cnn2', 'cnn_lstm_dual'], figure=str(figure),
        table=str(OUT/'table_iv.csv'), review_image=str(review/'comparison.png'),
        manuscript_modified=False, backup=str(backup)), indent=2)+'\n')


if __name__ == '__main__':
    publish()
