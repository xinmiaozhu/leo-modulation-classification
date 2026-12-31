"""Leave-one-elevation-out training and independent testing in the default channel.

Reuse trajectory geometry and complete-pass roles, not ideal-channel waveforms or
weights. Receiver and impairment settings are read from the main paper artifacts.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd

from src.experiments import elevation_fixed_snr as shared
from src.experiments.elevation_holdout import ROOT, ANGLES, SEEDS, sha, dump, make_fold
from src.experiments.frame_length import module
from src.datasets.build_track_dataset import TrackDatasetBuildConfig, _track_snr_profile, make_orbital_mu_profile
from src.plotting.elevation_transfer import SNR, aggregate_transfer, plot_transfer

MAIN_RAW=ROOT/'data/processed/leo_7mods_joint_practical.h5'
MAIN_PILOT=ROOT/'data/features/dcft_acquisition/protocol_b_pilot.h5'
MAIN_IQ=ROOT/'data/features/dcft_acquisition/protocol_b_iqcomp.h5'
MODEL=ROOT/'configs/model/dualnet_iq_evm.yaml'
TRAIN=ROOT/'configs/train/train_long.yaml'
DATA_SEED=202611053
_WORK={}


def paths(smoke=False):
    name='leave_one_elevation_out_joint'+('_smoke' if smoke else '')
    return dict(data=ROOT/'data/experiments'/name, result=ROOT/'outputs/results'/name,
                checkpoints=ROOT/'outputs/checkpoints'/name)


def trajectory_metadata(geometry):
    """Generate complete pass metadata from the orbital and balanced-SNR settings."""
    cfg = TrackDatasetBuildConfig(**geometry)
    angles = cfg.maximum_elevations_deg
    tracks = cfg.tracks_per_modulation * len(cfg.modulations)
    sizes = cfg.frames_per_track
    ids = np.repeat(np.arange(tracks), sizes)
    elevations = np.asarray(angles, dtype=np.float32)[ids % len(angles)]
    profiles = [make_orbital_mu_profile(cfg, cfg.orbit_altitudes_km[0], a)[:2]
                for a in angles]
    pattern = np.arange(tracks) % len(angles)
    rng = np.random.default_rng(cfg.seed)
    return dict(
        track_id=ids, frame_id=np.tile(np.arange(sizes), tracks),
        label=ids // cfg.tracks_per_modulation, maximum_elevation_deg=elevations,
        snr_db=np.concatenate([_track_snr_profile(rng, cfg, i) for i in range(tracks)]).astype("f"),
        mu=np.stack([u for u, _ in profiles])[pattern].ravel().astype("f"),
        frame_time_s=np.stack([t for _, t in profiles])[pattern].ravel().astype("f"),
    )


def pass_splits(meta, seed):
    """Allocate five training passes and one pass per remaining role in each stratum."""
    split = module("02_generate_track_dataset.py").track_stratified_four_way_frame_splits
    return split(meta["label"], meta["track_id"], meta["maximum_elevation_deg"],
                 meta["snr_db"], 5, 1, 1, 1, seed)


def initialize(p):
    from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig
    from src.drc_hoc.dcft_estimator import DCFTConfig, DCFTPilotEstimator
    shared.initialize(dict(dataset_config=p['geometry_config'],coherent_frontend=p['pilot_config']))
    _WORK.update(protocol=p,estimator=DCFTPilotEstimator(PilotMuEstimatorConfig(**p['pilot_config']),DCFTConfig(**p['dcft'])))
    _WORK["meta"] = trajectory_metadata(p["geometry_config"])


def signal_spec(modulation,snr,mu,fd0,timing,p):
    from src.signal.signal_generator import SignalSpec
    impairment=p['impairments']
    return SignalSpec(modulation=modulation,num_symbols=1024,samples_per_symbol=8,
        sample_rate_hz=200000.,carrier_frequency_hz=30e9,snr_db=float(snr),
        fd0_hz=float(fd0),mu_hz_per_s=float(mu),rrc_beta=.35,rrc_span=8,
        channel_type=impairment['channel_type'],rician_k_db=impairment['rician_k_db'],
        phase_noise_std_rad=impairment['phase_noise_std_rad'],phase_noise_mode=impairment['phase_noise_mode'],
        fractional_timing_offset_samples=float(timing),compensate_constant_doppler=False,
        target_num_samples=8192,pilot_enabled=True,pilot_pattern='comb',pilot_interval_symbols=16,
        pilot_guard_symbols=0,pilot_modulation='QPSK',pilot_symbol_mode='pn',pilot_seed=2026)


def generate_block(task):
    from src.signal.signal_generator import LEOSignalGenerator
    from src.drc_hoc.compensation import compensate_full_doppler
    family,angle,block=task
    p=_WORK['protocol']; meta=_WORK['meta']; count=len(p['test_frame_positions'])
    mods=p['geometry_config']['modulations']
    if family=='training':
        ids=np.flatnonzero(meta['track_id']==block)
        specs=[(int(i),int(meta['label'][i]),float(meta['snr_db'][i]),float(meta['mu'][i]),
                int(meta['frame_id'][i]),float(meta['frame_time_s'][i]),int(meta['maximum_elevation_deg'][i]),int(block)) for i in ids]
    else:
        label,snr_index,repeat=shared.decode_pass(block,p['test_passes_per_class_snr'])
        mu,times=shared._CTX['profiles'][angle]
        specs=[(block*count+j,label,SNR[snr_index],float(mu[k]),k,float(times[k]),angle,
                20_000_000+ANGLES.index(angle)*1_000_000+block) for j,k in enumerate(p['test_frame_positions'])]
    rows=[]
    for idx,label,snr,mu,frame_id,frame_time,maximum,track in specs:
        key=[p['data_seed'],0 if family=='training' else 1,maximum,track,frame_id]
        rng,symbol_rng,channel_rng,noise_rng=[np.random.default_rng(s) for s in np.random.SeedSequence(key).spawn(4)]
        fd0=rng.uniform(*p['impairments']['fd0_range_hz'])
        timing=rng.uniform(*p['impairments']['fractional_timing_range_samples'])
        sample=LEOSignalGenerator(modulations=mods,rng=symbol_rng).generate(
            signal_spec(mods[label],snr,mu,fd0,timing,p),channel_rng=channel_rng,noise_rng=noise_rng)
        iq=sample.iq.astype(np.float32); pi=sample.pilot_indices; ps=sample.pilot_symbols
        estimate=_WORK['estimator'].estimate(iq,pi,ps).estimate
        if not estimate.valid: raise ValueError(f'Invalid acquisition {key}')
        fhat,mhat=float(np.float32(estimate.fd0_hat_hz)),float(np.float32(estimate.mu_hat_hz_per_s))
        z=compensate_full_doppler(shared._CTX['helper'].to_complex(iq),200000.,fhat,mhat)
        comp=np.asarray([z.real,z.imag],dtype=np.float32)
        cd,names=shared.descriptor(comp,pi,ps)
        rows.append(dict(index=np.int64(idx),iq=iq,iq_comp=comp,evm_features=cd,label=np.int64(label),
            snr_db=np.float32(snr),mu=np.float32(mu),fd0=np.float32(fd0),fractional_timing_offset_samples=np.float32(timing),
            pilot_fd0_hat=np.float32(fhat),mu_hat=np.float32(mhat),pilot_indices=pi,pilot_symbols=ps,
            gamma=np.float32(np.pi*abs(mu)*(8192/200000)**2),frame_id=np.int64(frame_id),
            frame_time_s=np.float32(frame_time),maximum_elevation_deg=np.float32(maximum),track_id=np.int64(track),
            h_drc=np.zeros(21,dtype=np.float32),waveform_sha256=hashlib.sha256(iq.tobytes()).hexdigest().encode()))
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]},names


def build_protocol(args):
    dest=paths(args.smoke)
    for folder in dest.values(): folder.mkdir(parents=True,exist_ok=True)
    geometry=json.loads((ROOT/'paper/elevation/geometry.json').read_text())
    with h5py.File(MAIN_RAW) as raw,h5py.File(MAIN_PILOT) as pilot:
        metadata=json.loads(raw['meta/summary_json'][()])
        if pilot.attrs['pilot_estimator_type']!='dcft_acquisition': raise ValueError('Wrong paper frontend')
        dcft=json.loads(pilot.attrs['dcft_config_json'])
        pcfg=json.loads(pilot.attrs['pilot_mu_config_json'])
        assert dcft==dict(coarse_mu_step_hz_per_s=320.,fft_size=1024,peak_exclude_bins=2,unwrap_centered_cfo=False)
        assert metadata['impairments']==dict(fd0_range_hz=[-500.,500.],fractional_timing_range_samples=[-.5,.5],
            channel_type='rician',rician_k_db=10.,phase_noise_std_rad=.0001,phase_noise_mode='random_walk')
        assert raw['iq'].shape[1:]==(2,8192) and np.all(raw['fs'][:]==200000)
    p=dict(version=1,smoke=args.smoke,data_seed=DATA_SEED,angles=[90] if args.smoke else list(ANGLES),
        seeds=[41] if args.smoke else list(SEEDS),snr_db=list(SNR),impairments=metadata['impairments'],
        dcft=dcft,pilot_config=pcfg,geometry_config=geometry,
        test_passes_per_class_snr=1 if args.smoke else 4,test_frame_positions=[0,12,23] if args.smoke else list(range(24)),
        main_raw=str(MAIN_RAW),main_pilot=str(MAIN_PILOT),main_pilot_sha256=sha(MAIN_PILOT),
        model_config_sha256=sha(MODEL),train_config_sha256=sha(TRAIN),
        source_sha256={str(f):sha(f) for f in [Path(__file__),Path(shared.__file__),ROOT/'scripts/09_precompute_symbol_constellation.py',
            ROOT/'src/drc_hoc/dcft_estimator.py',ROOT/'src/signal/signal_generator.py']},
        folds={},training_waveforms='Independent regenerated joint-impairment signals, original complete-pass roles only',
        carrier_note='Residual CFO and fractional timing sampled per frame as in the main experiment. Orbital mu follows each pass.',
        no_ideal_weights=True,calibration='Non-target passes reserved and unused for classification accuracy')
    meta = trajectory_metadata(geometry)
    base = pass_splits(meta, geometry['seed'])
    track = meta['track_id']
    elevations = meta['maximum_elevation_deg']
    needed=[]
    for angle in p['angles']:
        fold = make_fold(base, meta, angle, smoke=args.smoke)
        groups = {key: fold[key] for key in ('train', 'val', 'calibration')}
        for role,ids in groups.items():
            assert not np.any(elevations[ids]==angle)
        for a,b in itertools.combinations(groups,2): assert not np.intersect1d(track[groups[a]],track[groups[b]]).size
        split=dest['result']/'splits'/f'holdout_{angle}.npz'; split.parent.mkdir(parents=True,exist_ok=True)
        if split.exists():
            with np.load(split) as f:
                for role,ids in groups.items(): np.testing.assert_array_equal(f[role],ids)
        else: np.savez_compressed(split,**groups)
        needed.extend(np.unique(track[np.r_[groups['train'],groups['val']]]).tolist())
        p['folds'][str(angle)]=dict(splits=str(split),splits_sha256=sha(split),
            training_frames=len(groups['train']),validation_frames=len(groups['val']),
            calibration_frames=len(groups['calibration']),target_elevation_excluded=True)
    p['training_tracks']=sorted(set(needed)) if args.smoke else np.unique(track).tolist()
    path=dest['result']/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=p: raise ValueError('Campaign configuration changed')
    if not path.exists(): dump(path,p)
    initialize(p)
    # Check the current receiver directly against the default-channel paper cache.
    errors=[]
    with h5py.File(MAIN_RAW) as raw,h5py.File(MAIN_PILOT) as pilot,h5py.File(MAIN_IQ) as cached:
        for i in np.linspace(0,len(raw['label'])-1,7,dtype=int):
            e=_WORK['estimator'].estimate(raw['iq'][i],raw['pilot_indices'][i],raw['pilot_symbols'][i]).estimate
            np.testing.assert_allclose([e.fd0_hat_hz,e.mu_hat_hz_per_s],
                [pilot['pilot_fd0_hat'][i],pilot['pilot_mu_hat'][i]],atol=.002,rtol=0)
            cd,_=shared.descriptor(cached['iq_comp'][i],raw['pilot_indices'][i],raw['pilot_symbols'][i])
            np.testing.assert_allclose(cd,cached['evm_features'][i],atol=2e-5,rtol=1e-5)
            errors.append(float(np.max(np.abs(cd-cached['evm_features'][i]))))
    dump(dest['result']/'paper_receiver_audit.json',dict(main_cache_frames=7,descriptor_max_abs_error=max(errors),
         dcft_matches_main=True,unwrap_centered_cfo=dcft['unwrap_centered_cfo']))
    return p


def prepare(p,workers):
    dest=paths(p['smoke']); identity=sha(dest['result']/'protocol.json')
    frames=len(p['test_frame_positions']); passes=7*len(SNR)*p['test_passes_per_class_snr']
    jobs=[('training',0,dest['data']/'training.h5',8064,[('training',0,t) for t in p['training_tracks']])]
    jobs += [('test',a,dest['data']/f'test_{a}.h5',passes*frames,[('test',a,t) for t in range(passes)]) for a in p['angles']]
    all_hashes=set()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(p,)) as pool:
        for family,angle,file,n,tasks in jobs:
            with h5py.File(file,'a') as f:
                if 'done' not in f:
                    f.create_dataset('done',data=np.zeros(n,dtype=bool))
                    f.create_dataset('label_names',data=np.asarray(p['geometry_config']['modulations'],dtype='S16'))
                    f.attrs['protocol_sha256']=identity
                if f.attrs['protocol_sha256']!=identity: raise ValueError('Dataset protocol mismatch')
                todo=[]
                for task in tasks:
                    start=task[2]*24 if family=='training' else task[2]*frames
                    size=24 if family=='training' else frames
                    if not f['done'][start:start+size].all(): todo.append(task)
                for k,(arrays,names) in enumerate(pool.map(generate_block,todo)):
                    ids=arrays.pop('index')
                    for name,value in arrays.items():
                        if name not in f: f.create_dataset(name,shape=(n,*value.shape[1:]),dtype=value.dtype,compression='gzip',compression_opts=1)
                        f[name][ids]=value
                    if 'evm_feature_names' not in f: f.create_dataset('evm_feature_names',data=np.asarray(names,dtype='S80'))
                    f.flush(); f['done'][ids]=True; f.flush()
                    if k%10==0:
                        progress=dict(state='running',stage='prepare',family=family,angle=angle,frames_done=int(f['done'][:].sum()),frames_total=n,updated_unix=time.time())
                        dump(dest['result']/'status.json',progress); print(progress,flush=True)
                ids=np.flatnonzero(f['done'][:]); hashes=f['waveform_sha256'][ids]
                if len(set(hashes))!=len(hashes) or all_hashes.intersection(hashes): raise ValueError('Waveform overlap')
                all_hashes.update(hashes)
                if not p['smoke'] and len(ids)!=n: raise ValueError('Incomplete data')
                if not np.isfinite(f['evm_features'][ids]).all(): raise ValueError('Nonfinite features')
                assert np.all(np.abs(f['fd0'][ids])<=500) and np.all(np.abs(f['fractional_timing_offset_samples'][ids])<=.5)
            dump(dest['result']/(file.stem+'_data.json'),dict(path=str(file),sha256=sha(file),valid_frames=len(ids),
                exact_duplicates_across_training_and_tests=0))


def verify_checkpoint(path,p,angle,seed):
    import torch
    from src.datasets.feature_dataset import compute_evm_stats
    dest=paths(p['smoke']); training=dest['data']/'training.h5'; split=p['folds'][str(angle)]['splits']
    state=torch.load(path,map_location='cpu',weights_only=False); cfg=state['config']
    assert cfg['seed']==seed and Path(cfg['splits']).resolve()==Path(split).resolve()
    assert Path(cfg['raw_data']).resolve()==training.resolve() and cfg['init_checkpoint'] is None
    assert cfg['standardize_evm'] and cfg['iq_source']=='comp'
    with np.load(split) as f: expected=compute_evm_stats(training,f['train'])
    for key in ('mean','std'): np.testing.assert_array_equal(cfg['evm_stats'][key],expected[key])
    return dict(path=str(path),sha256=sha(path),train_only_stats_verified=True,held_angle=angle,seed=seed)


def run_models(p,args):
    dest=paths(p['smoke']); training=dest['data']/'training.h5'
    for angle,seed in itertools.product(p['angles'],p['seeds']):
        job=dest['result']/f'holdout_{angle}'/f'seed_{seed}'; job.mkdir(parents=True,exist_ok=True)
        ckdir=dest['checkpoints']/f'holdout_{angle}'/f'seed_{seed}'
        if (job/'verified.json').exists(): continue
        if (dest['result']/'STOP_AFTER_RUN').exists(): return False
        split=p['folds'][str(angle)]['splits']
        with np.load(split) as f,h5py.File(training) as h:
            for role in ('train','val'):
                assert h['done'][f[role]].all() and not np.any(h['maximum_elevation_deg'][f[role]]==angle)
        def execute(stage,cmd):
            dump(dest['result']/'status.json',dict(state='running',stage=stage,angle=angle,seed=seed,pid=os.getpid(),updated_unix=time.time()))
            dump(job/(stage+'_command.json'),cmd)
            print(f'{stage}: angle={angle}, seed={seed}',flush=True)
            with (job/(stage+'_process.log')).open('a',encoding='utf-8') as log:
                subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT,check=True)
        if 'train' in args.stages and not (ckdir/'train_result.json').exists():
            cmd=[sys.executable,'scripts/11_train_model.py','--raw-data',str(training),'--feature-data',str(training),
                '--symbol-feature-data',str(training),'--splits',split,'--model','drc_dualnet','--model-config',str(MODEL),
                '--train-config',str(TRAIN),'--output-dir',str(ckdir),'--seed',str(seed),'--device',args.device,
                '--num-workers','0','--iq-source','comp','--iq-normalize','zscore','--cache-iq']
            if p['smoke']: cmd+=['--epochs','2','--batch-size','32']
            if (ckdir/'last.pt').exists(): cmd+=['--resume',str(ckdir/'last.pt')]
            execute('train',cmd)
        if 'evaluate' not in args.stages: continue
        audit=verify_checkpoint(ckdir/'best.pt',p,angle,seed)
        test=dest['data']/f'test_{angle}.h5'; testsplit=dest['data']/f'test_{angle}_splits.npz'
        with h5py.File(test) as h:
            assert h['done'][:].all() and np.all(h['maximum_elevation_deg'][:]==angle)
            np.savez_compressed(testsplit,train=np.array([],dtype=np.int64),test=np.arange(len(h['label'])))
        output=job/'predictions.csv'
        cmd=[sys.executable,'scripts/12_evaluate_model.py','--checkpoint',str(ckdir/'best.pt'),
             '--raw-data',str(test),'--feature-data',str(test),'--symbol-feature-data',str(test),'--splits',str(testsplit),
             '--split','test','--model','drc_dualnet','--output',str(output),'--device',args.device,
             '--num-workers','0','--batch-size','128','--strict','--cache-iq']
        execute('evaluate',cmd)
        df=shared.validate_prediction(output,test); df.to_csv(output,index=False)
        assert sha(ckdir/'best.pt')==audit['sha256']
        dump(job/'verified.json',dict(checkpoint=audit,predictions_sha256=sha(output),
             test_data_sha256=sha(test),training_data_sha256=sha(training)))
        summarize(p,require_complete=False)
    return True


def summarize(p,require_complete=True):
    dest=paths(p['smoke']); rows=[]; totals=[]; missing=[]
    for angle,seed in itertools.product(p['angles'],p['seeds']):
        job=dest['result']/f'holdout_{angle}'/f'seed_{seed}'; output=job/'predictions.csv'
        if not (job/'verified.json').exists(): missing.append([angle,seed]); continue
        verified=json.loads((job/'verified.json').read_text()); assert sha(output)==verified['predictions_sha256']
        df=shared.validate_prediction(output,dest['data']/f'test_{angle}.h5')
        totals.append(dict(held_angle=angle,seed=seed,accuracy_percent=100*df.correct.mean()))
        for snr,g in df.groupby('snr_db'):
            rows.append(dict(held_angle=angle,seed=seed,snr_db=snr,samples=len(g),accuracy_percent=100*g.correct.mean()))
    expected=len(p['angles'])*len(p['seeds'])
    dump(dest['result']/'completeness.json',dict(complete=not missing,smoke=p['smoke'],expected_models=expected,completed_models=len(totals),missing=missing))
    if require_complete and missing: raise ValueError(f'Incomplete joint-channel campaign {len(totals)}/{expected}')
    if not rows: return None
    runs=pd.DataFrame(rows); overall=pd.DataFrame(totals)
    runs.to_csv(dest['result']/'snr_seed_runs.csv',index=False); overall.to_csv(dest['result']/'overall_seed_runs.csv',index=False)
    overall.groupby('held_angle').accuracy_percent.agg(['count','mean','std']).to_csv(dest['result']/'accuracy_summary.csv')
    if not missing and not p['smoke']:
        aggregate_transfer(runs,p['seeds']).to_csv(dest['result']/'snr_summary.csv',index=False)
        macros={}
        for name,angles in [('all',ANGLES),('interior',ANGLES[1:-1]),('boundary',(20,90))]:
            a=overall[overall.held_angle.isin(angles)].groupby('seed').accuracy_percent.mean()
            macros[name]=dict(mean_percent=float(a.mean()),sample_sd_percent=float(a.std()))
        dump(dest['result']/'macro_summary.json',macros)
    return runs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixed-snr-test',action='store_true',help='Compatibility flag; fixed SNR is the default.')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--stages',nargs='+',choices=['prepare','train','evaluate','report','plot'],default=['prepare','train','evaluate','report','plot'])
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--ymin',type=int,choices=[0,50],default=0)
    args=parser.parse_args(argv)
    if args.workers<1: parser.error('workers must be positive')
    os.chdir(ROOT); dest=paths(args.smoke); dest['result'].mkdir(parents=True,exist_ok=True)
    lock=dest['result']/'RUNNING.lock'
    with lock.open('x') as f: f.write(str(os.getpid()))
    try:
        p=build_protocol(args) if any(s in args.stages for s in ('prepare','train','evaluate')) else json.loads((dest['result']/'protocol.json').read_text())
        if 'prepare' in args.stages: prepare(p,args.workers)
        if 'train' in args.stages or 'evaluate' in args.stages:
            if not run_models(p,args):
                dump(dest['result']/'status.json',dict(state='stopped_at_run_boundary')); return
        if 'report' in args.stages: summarize(p)
        if 'plot' in args.stages and not args.smoke:
            runs=summarize(p)
            plot_transfer(runs,ROOT/'outputs/figures/paper/leave_one_elevation_out_joint_accuracy.pdf',seeds=p['seeds'],ymin=args.ymin)
        dump(dest['result']/'status.json',dict(state='requested_stages_complete',stages=args.stages,smoke=args.smoke))
    except BaseException as error:
        dump(dest['result']/'status.json',dict(state='failed',error=repr(error))); raise
    finally: lock.unlink(missing_ok=True)
