"""Independent exact-SNR trajectory tests of frozen leave-one-elevation-out models."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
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

from src.experiments.elevation_holdout import (
    ROOT, RAW, IQ, CD, ANGLES, SEEDS, paths as training_paths, sha, dump, checkpoint_audit,
)
from src.plotting.elevation_transfer import SNR, plot_transfer

DATA_SEED = 202611052
_CTX = {}


def paths(smoke=False):
    name = "leave_one_elevation_out_fixed_snr" + ("_smoke" if smoke else "")
    return ROOT / "data/experiments" / name, ROOT / "outputs/results" / name


def initialize(protocol):
    from threadpoolctl import threadpool_limits
    from src.drc_hoc.pilot_estimator import PilotMuEstimator, PilotMuEstimatorConfig
    from src.datasets.build_track_dataset import TrackDatasetBuildConfig, make_orbital_mu_profile
    from src.signal.modulation import get_constellation
    threadpool_limits(1)
    spec = importlib.util.spec_from_file_location("trajectory_descriptor", ROOT / "scripts/09_precompute_symbol_constellation.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    build = TrackDatasetBuildConfig(**protocol["dataset_config"])
    profiles = {a: make_orbital_mu_profile(build, 600., a)[:2] for a in ANGLES}
    _CTX.update(protocol=protocol, helper=helper,
                estimator=PilotMuEstimator(PilotMuEstimatorConfig(**protocol["coherent_frontend"])),
                taps=helper.rrc_filter(.35, 8, 8), profiles=profiles,
                constellations={m:get_constellation(m).astype(np.complex128) for m in build.modulations})


def descriptor(comp, pi, ps):
    h = _CTX["helper"]
    mods = _CTX["protocol"]["dataset_config"]["modulations"]
    matched = np.convolve(h.to_complex(comp), _CTX["taps"], mode="same")
    gain, pe, _ = h._estimate_gain_and_pilot_evm(matched, pi, ps, 0, 8)
    crossfit, _ = h._estimate_crossfit_pilot_evm(matched, pi, ps, 0, 8)
    pe = crossfit if np.isfinite(crossfit) else pe
    symbols = h._extract_equalized_symbols(matched, gain, 0, 8, pi, 8, 512)
    symbols = h._prepare_symbols(symbols, True, True)
    evm, phases = h._score_evm_all_candidates(symbols, mods, _CTX["constellations"], np.array([0.]))
    values, names = h._evm_feature_vector(evm, mods, pe, symbols, _CTX["constellations"], phases,
        snr_db=h._pilot_sample_snr_db(pe, samples_per_symbol=8, offset_db=-10*np.log10(8)),
        complexity_penalty_lambda=0., apsk_ring_penalty_lambda=0., candidate_score_mode="exact_mixture")
    if len(values) != 48 or not np.isfinite(values).all():
        raise ValueError("Invalid descriptor")
    return np.asarray(values, dtype=np.float32), names


def decode_pass(pass_id, repeats):
    label, rest = divmod(pass_id, len(SNR)*repeats)
    snr_index, repetition = divmod(rest, repeats)
    return label, snr_index, repetition


def generate_pass(task):
    import hashlib
    from src.signal.signal_generator import LEOSignalGenerator, SignalSpec
    from src.drc_hoc.compensation import compensate_full_doppler
    angle, pass_id = task
    p = _CTX["protocol"]
    label, snr_index, repetition = decode_pass(pass_id, p["passes_per_class_snr"])
    mu_profile, times = _CTX["profiles"][angle]
    rows = []
    for frame_id in p["frame_positions"]:
        key = [p["data_seed"], angle, label, snr_index, repetition, frame_id]
        streams = np.random.SeedSequence(key).spawn(3)
        symbol_rng, channel_rng, noise_rng = [np.random.default_rng(s) for s in streams]
        mods = p["dataset_config"]["modulations"]
        generator = LEOSignalGenerator(modulations=mods, rng=symbol_rng)
        sample = generator.generate(SignalSpec(
            modulation=mods[label], num_symbols=1024, samples_per_symbol=8,
            sample_rate_hz=200000., carrier_frequency_hz=30e9, snr_db=SNR[snr_index],
            fd0_hz=0., mu_hz_per_s=float(mu_profile[frame_id]), rrc_beta=.35, rrc_span=8,
            channel_type="awgn", compensate_constant_doppler=False, target_num_samples=8192,
            pilot_enabled=True, pilot_pattern="comb", pilot_interval_symbols=16,
            pilot_guard_symbols=0, pilot_modulation="QPSK", pilot_symbol_mode="pn",
            pilot_seed=2026, timing_offset_samples=0), channel_rng=channel_rng, noise_rng=noise_rng)
        iq = sample.iq.astype(np.float32)
        pi, ps = sample.pilot_indices.astype(np.int64), sample.pilot_symbols.astype(np.complex64)
        estimate = _CTX["estimator"].estimate(iq, pi, ps)
        if not estimate.valid:
            raise ValueError(f"Invalid coherent estimate for {key}")
        mu_hat = float(np.float32(estimate.mu_hat_hz_per_s))
        corrected = compensate_full_doppler(_CTX["helper"].to_complex(iq), 200000., 0., mu_hat)
        comp = np.asarray([corrected.real, corrected.imag], dtype=np.float32)
        cd, names = descriptor(comp, pi, ps)
        rows.append(dict(iq=iq, iq_comp=comp, evm_features=cd, label=np.int64(label),
            snr_db=np.float32(SNR[snr_index]), mu=np.float32(mu_profile[frame_id]),
            fd0=np.float32(0), gamma=np.float32(np.pi*abs(mu_profile[frame_id])*(8192/200000)**2),
            mu_hat=np.float32(mu_hat), pilot_indices=pi, pilot_symbols=ps,
            maximum_elevation_deg=np.float32(angle), frame_id=np.int64(frame_id),
            frame_time_s=np.float32(times[frame_id]), repetition=np.int64(repetition),
            track_id=np.int64(10_000_000+ANGLES.index(angle)*1_000_000+pass_id),
            h_drc=np.zeros(21,dtype=np.float32),
            waveform_sha256=hashlib.sha256(iq.tobytes()).hexdigest().encode()))
    return pass_id, {k:np.asarray([r[k] for r in rows]) for k in rows[0]}, names


def protocol(smoke=False, repeats=4):
    data, result = paths(smoke)
    data.mkdir(parents=True, exist_ok=True)
    result.mkdir(parents=True, exist_ok=True)
    training_result, checkpoints = training_paths(False)
    original = json.loads((training_result/"protocol.json").read_text())
    models = {}
    seeds = [41] if smoke else list(SEEDS)
    for angle, seed in itertools.product(ANGLES, seeds):
        job = training_result / f"holdout_{angle}" / f"seed_{seed}"
        verified = json.loads((job/"verified.json").read_text())
        path = checkpoints / f"holdout_{angle}" / f"seed_{seed}" / "best.pt"
        if sha(path) != verified["checkpoint_sha256"]:
            raise ValueError(f"Training checkpoint changed {path}")
        split = original["folds"][str(angle)]["splits"]
        if sha(split) != original["folds"][str(angle)]["splits_sha256"]:
            raise ValueError("Training split changed")
        with np.load(split) as f, h5py.File(RAW) as raw:
            for role in ("train","val","calibration"):
                if np.any(raw["maximum_elevation_deg"][f[role]] == angle):
                    raise ValueError("Target elevation leaked into model development")
        audit = checkpoint_audit(path, split, seed)
        models[f"{angle}/{seed}"] = audit
    p = dict(version=1, smoke=smoke, data_seed=DATA_SEED, snr_db=list(SNR),
        angles=list(ANGLES), model_seeds=seeds, passes_per_class_snr=1 if smoke else repeats,
        frame_positions=[0,12,23] if smoke else list(range(24)), models=models,
        dataset_config=original["input_audit"]["dataset_config"],
        coherent_frontend=original["input_audit"]["coherent_frontend"],
        training_protocol=str(training_result/"protocol.json"), training_protocol_sha256=sha(training_result/"protocol.json"),
        source_sha256={str(f):sha(f) for f in [Path(__file__), ROOT/"scripts/09_precompute_symbol_constellation.py",
            ROOT/"src/drc_hoc/pilot_estimator.py", ROOT/"src/signal/signal_generator.py"]},
        sampling="Independent payload and noise, fixed SNR per pass, same 24 orbital sampling positions as training",
        reuse="Frozen validation-selected models and training-only normalization. No retraining or test-based selection.")
    file = result/"protocol.json"
    if file.exists():
        if json.loads(file.read_text()) != p:
            raise ValueError("Fixed-SNR campaign configuration changed, use a separate output directory")
    else:
        dump(file, p)
    initialize(p)
    # Compare the exact receiver feature construction against the training cache.
    errors = []
    with h5py.File(RAW) as raw, h5py.File(IQ) as iq, h5py.File(CD) as cd:
        for idx in np.linspace(0, len(raw["label"])-1, 12, dtype=int):
            values, names = descriptor(iq["iq_comp"][idx], raw["pilot_indices"][idx], raw["pilot_symbols"][idx])
            np.testing.assert_allclose(values, cd["evm_features"][idx], atol=2e-5, rtol=1e-5)
            errors.append(float(np.max(np.abs(values-cd["evm_features"][idx]))))
    dump(result/"receiver_feature_audit.json", dict(compared_frames=12, max_abs_error=max(errors)))
    return p


def generate(p, workers):
    import hashlib
    data, result = paths(p["smoke"])
    pass_count = 7*len(SNR)*p["passes_per_class_snr"]
    frames_per_pass = len(p["frame_positions"])
    old_hashes = set()
    with h5py.File(RAW) as raw:
        for start in range(0,len(raw["label"]),128):
            old_hashes.update(hashlib.sha256(x.tobytes()).hexdigest().encode() for x in raw["iq"][start:start+128])
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(p,)) as pool:
        for angle in ANGLES:
            output = data/f"elevation_{angle}.h5"
            with h5py.File(output,"a") as f:
                if "pass_complete" not in f:
                    f.create_dataset("pass_complete",data=np.zeros(pass_count,dtype=bool))
                    f.create_dataset("label_names",data=np.asarray(p["dataset_config"]["modulations"],dtype="S16"))
                    f.attrs["protocol_sha256"] = sha(result/"protocol.json")
                if f.attrs["protocol_sha256"] != sha(result/"protocol.json"):
                    raise ValueError("Dataset protocol mismatch")
                todo = np.flatnonzero(~f["pass_complete"][:])
                for pass_id, arrays, names in pool.map(generate_pass, [(angle,int(i)) for i in todo]):
                    ids = slice(pass_id*frames_per_pass,(pass_id+1)*frames_per_pass)
                    for key, value in arrays.items():
                        if key not in f:
                            f.create_dataset(key, shape=(pass_count*frames_per_pass,*value.shape[1:]),
                                             dtype=value.dtype, compression="gzip", compression_opts=1)
                        f[key][ids] = value
                    if "evm_feature_names" not in f:
                        f.create_dataset("evm_feature_names",data=np.asarray(names,dtype="S80"))
                    f.flush()
                    f["pass_complete"][pass_id] = True
                    f.flush()
                    if pass_id % 25 == 0:
                        print(f"angle={angle}, generated passes {int(f['pass_complete'][:].sum())}/{pass_count}",flush=True)
                hashes = f["waveform_sha256"][:]
                if len(set(hashes)) != len(hashes) or old_hashes.intersection(hashes):
                    raise ValueError("Duplicate or old raw frames in independent tests")
                old_hashes.update(hashes)
                for label, snr in itertools.product(range(7), SNR):
                    ids = np.flatnonzero((f["label"][:]==label)&(f["snr_db"][:]==snr))
                    if len(ids) != p["passes_per_class_snr"]*frames_per_pass:
                        raise ValueError("Incomplete class/SNR coverage")
                f.attrs["complete"] = True
            dump(result/f"elevation_{angle}_data.json",dict(path=str(output),sha256=sha(output),
                total_frames=pass_count*frames_per_pass,frames_per_class_snr=p["passes_per_class_snr"]*frames_per_pass,
                no_exact_overlap_with_original_or_other_angle_frames=True))


def validate_prediction(path, datafile):
    frame = pd.read_csv(path).sort_values("index").reset_index(drop=True)
    with h5py.File(datafile) as f:
        np.testing.assert_array_equal(frame["index"], np.arange(len(f["label"])))
        np.testing.assert_array_equal(frame.label,f["label"][:])
        np.testing.assert_array_equal(frame.snr_db,f["snr_db"][:])
        np.testing.assert_array_equal(frame.correct,(frame.label==frame.pred).astype(int))
        for key in ("track_id","frame_id","maximum_elevation_deg"):
            frame[key] = f[key][:]
    return frame


def evaluate(p, device):
    data,result = paths(p["smoke"])
    for angle in ANGLES:
        datafile=data/f"elevation_{angle}.h5"
        audit=json.loads((result/f"elevation_{angle}_data.json").read_text())
        if sha(datafile)!=audit["sha256"]:
            raise ValueError("Independent test data changed")
        split=data/f"elevation_{angle}_test.npz"
        with h5py.File(datafile) as f:
            if not f.attrs.get("complete",False):
                raise ValueError("Test data incomplete")
            # Statistics must be read from the checkpoint, never fitted to this test.
            np.savez_compressed(split,train=np.array([],dtype=np.int64),val=np.array([],dtype=np.int64),
                                test=np.arange(len(f["label"]),dtype=np.int64))
        for seed in p["model_seeds"]:
            model=p["models"][f"{angle}/{seed}"]
            output=result/f"holdout_{angle}"/f"seed_{seed}_predictions.csv"
            verified=output.with_suffix(".verified.json")
            if verified.exists():
                v=json.loads(verified.read_text())
                if sha(output)!=v["predictions_sha256"] or v["checkpoint_sha256"]!=model["checkpoint_sha256"]:
                    raise ValueError("Prediction or checkpoint provenance changed")
                continue
            output.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,"scripts/12_evaluate_model.py","--checkpoint",model["checkpoint"],
                 "--raw-data",str(datafile),"--feature-data",str(datafile),"--symbol-feature-data",str(datafile),
                 "--splits",str(split),"--split","test","--model","drc_dualnet","--output",str(output),
                 "--batch-size","128","--num-workers","0","--device",device,"--strict","--cache-iq"]
            dump(output.with_suffix(".command.json"),cmd)
            print(f"Evaluate held angle {angle}, frozen seed {seed}",flush=True)
            with output.with_suffix(".process.log").open("w",encoding="utf-8") as log:
                subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS="4",MKL_NUM_THREADS="4"),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            frame=validate_prediction(output,datafile)
            frame.to_csv(output,index=False)
            if sha(model["checkpoint"])!=model["checkpoint_sha256"]:
                raise ValueError("Evaluation changed frozen checkpoint")
            dump(verified,dict(checkpoint=model["checkpoint"],checkpoint_sha256=model["checkpoint_sha256"],
                predictions_sha256=sha(output),data_sha256=audit["sha256"],
                normalization="Original fold training-only statistics, no fitting on independent test"))


def summarize(p):
    data,result=paths(p["smoke"])
    rows,overall=[],[]
    for angle,seed in itertools.product(ANGLES,p["model_seeds"]):
        output=result/f"holdout_{angle}"/f"seed_{seed}_predictions.csv"
        verified=json.loads(output.with_suffix(".verified.json").read_text())
        if sha(output)!=verified["predictions_sha256"]:
            raise ValueError("Prediction hash mismatch")
        frame=validate_prediction(output,data/f"elevation_{angle}.h5")
        overall.append(dict(held_angle=angle,seed=seed,accuracy_percent=100*float(frame.correct.mean())))
        for snr,g in frame.groupby("snr_db"):
            rows.append(dict(held_angle=angle,seed=seed,snr_db=snr,samples=len(g),accuracy_percent=100*float(g.correct.mean())))
    runs=pd.DataFrame(rows)
    runs.to_csv(result/"snr_seed_runs.csv",index=False)
    pd.DataFrame(overall).to_csv(result/"overall_seed_runs.csv",index=False)
    pd.DataFrame(overall).groupby("held_angle").accuracy_percent.agg(["count","mean","std"]).to_csv(result/"accuracy_summary.csv")
    dump(result/"completeness.json",dict(complete=True,smoke=p["smoke"],verified_models=len(overall),
        exact_snr_db=list(SNR),frames_per_class_snr=p["passes_per_class_snr"]*len(p["frame_positions"])))
    return runs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-snr-test",action="store_true")
    parser.add_argument("--stages",nargs="+",choices=["prepare","evaluate","report","plot"],default=["prepare","evaluate","report","plot"])
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--passes-per-class-snr",type=int,default=4)
    parser.add_argument("--ymin",type=int,choices=[0,50],default=50)
    args=parser.parse_args(argv)
    if args.workers<1 or args.passes_per_class_snr<1:
        parser.error("Worker and pass counts must be positive")
    os.chdir(ROOT)
    data,result=paths(args.smoke)
    result.mkdir(parents=True,exist_ok=True)
    lock=result/"RUNNING.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        # Plot/report consume the immutable manifest without reloading training data.
        p=protocol(args.smoke,args.passes_per_class_snr) if any(s in args.stages for s in ("prepare","evaluate")) else json.loads((result/"protocol.json").read_text())
        for stage in args.stages:
            dump(result/"status.json",dict(state="running",stage=stage,pid=os.getpid(),updated_unix=time.time()))
            if stage=="prepare": generate(p,args.workers)
            elif stage=="evaluate": evaluate(p,args.device)
            elif stage=="report": summarize(p)
            elif stage=="plot":
                runs=summarize(p)
                output=(result if args.smoke else ROOT/"outputs/figures/paper")/"leave_one_elevation_out_fixed_snr_accuracy.pdf"
                plot_transfer(runs,output,seeds=p["model_seeds"],ymin=args.ymin,smoke=args.smoke)
        dump(result/"status.json",dict(state="requested_stages_complete",stages=args.stages,smoke=args.smoke))
    except BaseException as e:
        dump(result/"status.json",dict(state="failed",error=repr(e)))
        raise
    finally:
        lock.unlink(missing_ok=True)
