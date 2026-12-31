import protocol as p
import sys, subprocess

raw, iq, sym, pilot = map(str, (p.RAW, p.FEAT, p.SYMBOL, p.PILOT))


def main_iq():
    import h5py
    from src.experiments.carrier_representation import process_waveform

    with h5py.File(iq, "r+") as f, h5py.File(raw) as r, h5py.File(pilot) as p:
        fd, mu = p["pilot_fd0_hat"][:], p["pilot_mu_hat"][:]
        import numpy as np

        for start in range(0, len(fd), 128):
            frames = r["iq"][start : start + 128]
            block = np.stack(
                [
                    process_waveform(frame, 200000, fd[i], mu[i], "proposed")
                    for i, frame in enumerate(frames, start)
                ]
            )
            f["iq_comp"][start : start + len(block)] = block
            if start % 4096 == 0:
                print("compensated", start + len(block), flush=True)


def prepare():
    import h5py, numpy as np

    with h5py.File(iq, "r+") as f, h5py.File(sym) as s, h5py.File(pilot) as p:
        done = f["valid_flag"][:] & p["pilot_valid"][:] & s["symbol_valid"][:]
        if not done.all() or not np.isfinite(s["evm_features"][:]).all():
            raise ValueError("Incomplete Protocol B features")
        f.attrs["method"] = p.attrs["pilot_estimator_type"]
        for key, data in [
            ("done", done),
            ("pilot_fd0_hat", p["pilot_fd0_hat"][:]),
            ("evm_features", s["evm_features"][:]),
            ("evm_feature_names", s["evm_feature_names"][:]),
        ]:
            if key in f:
                del f[key]
            f.create_dataset(key, data=data)
    from src.experiments.carrier_representation import audit, paths

    paths()["estimates"].parent.mkdir(parents=True, exist_ok=True)
    audit(paths(), False)


def _run(script, opts):
    subprocess.run(
        [
            sys.executable,
            "scripts/" + script,
            *opts.split(),
            "--no-progress",
            "--overwrite",
        ],
        check=True,
    )


def acquire(device, output, step, fft_size):
    """Use the original batched pilot estimator and its float32 HDF5 output."""
    _run(
        "06_precompute_pilot_mu.py",
        f"--raw-data {raw} --output {output} --estimator-type dcft_acquisition "
        "--pilot-weighting coherent --timing-phases 0 --fd0-min -550 --fd0-max 550 "
        f"--device {device} --batch-size 64 --dfrft-coarse-mu-step {step} "
        f"--dfrft-fft-size {fft_size}",
    )


def features(device):
    p.FEATURES.mkdir(parents=True, exist_ok=True)
    acquire(device, pilot, 320, 1024)
    _run(
        "07_precompute_external_mu_hoc.py",
        f"--raw-data {raw} --mu-feature-data {pilot} --output {iq} --fd0-key pilot_fd0_hat --compensate-fd0 --save-iq-comp --skip-hoc --skip-v-hoc --device {device}",
    )
    main_iq()
    _run(
        "09_precompute_symbol_constellation.py",
        f"--raw-data {raw} --mu-feature-data {pilot} --input-iq-feature-data {iq} --output {sym} --fd0-key pilot_fd0_hat --timing-phases 0 --candidate-score-mode exact_mixture --snr-source pilot_evm --max-symbols 512",
    )
    prepare()
