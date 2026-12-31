import os
from src.experiments import frame_length as fl
from src.signal.signal_generator import LEOSignalGenerator, SignalSpec
import numpy as np, time, multiprocessing as mp, json
from pathlib import Path
from threadpoolctl import threadpool_limits

D = Path("outputs/results/grid4/fine").resolve()
D.mkdir(parents=True, exist_ok=True)
SNR = tuple(range(-4, 6))
MODULATIONS = fl.MODULATIONS
protocol = fl.protocol()
protocol.update(
    data_seed=20261230514,
    snr_db=list(SNR),
    samples_per_class_snr={"test": 1000},
    training="Frozen previously trained length models",
    thresholds=[95, 99],
    definition="First measured SNR reaching each target in five-seed mean accuracy. Check persistence at all higher measured SNRs.",
    pairing="Exact common waveform prefixes within each frame, independent across SNRs.",
)


def gen(mi, si, rep):
    key = [protocol["data_seed"], 3, mi, si, rep]
    streams = np.random.SeedSequence(key).spawn(4)
    rng, symbol_rng, channel_rng, noise_rng = [
        np.random.default_rng(s) for s in streams
    ]
    mu, fd0, timing = (
        rng.uniform(-8160, -180),
        rng.uniform(-500, 500),
        rng.uniform(-0.5, 0.5),
    )
    gen = LEOSignalGenerator(modulations=list(MODULATIONS), rng=symbol_rng)
    spec = SignalSpec(
        modulation=MODULATIONS[mi],
        num_symbols=2048,
        samples_per_symbol=8,
        sample_rate_hz=200000,
        carrier_frequency_hz=30e9,
        snr_db=SNR[si],
        fd0_hz=fd0,
        mu_hz_per_s=mu,
        rrc_beta=0.35,
        rrc_span=8,
        channel_type="rician",
        rician_k_db=10,
        phase_noise_std_rad=0.0001,
        phase_noise_mode="random_walk",
        fractional_timing_offset_samples=timing,
        compensate_constant_doppler=False,
        target_num_samples=16384,
        pilot_enabled=True,
        pilot_pattern="comb",
        pilot_interval_symbols=16,
        pilot_guard_symbols=0,
        pilot_modulation="QPSK",
        pilot_symbol_mode="pn",
        pilot_seed=2026,
    )
    sample = gen.generate(spec, channel_rng=channel_rng, noise_rng=noise_rng)
    return sample


def create(i):
    mi, si = divmod(i // 10, 10)
    dest = D / "raw" / f"{i:03d}.npz"
    if not dest.exists():
        x = [gen(mi, si, rep) for rep in range(i % 10 * 100, (i % 10 + 1) * 100)]
        assert all(v.label == mi for v in x)
        iq = np.stack([v.iq for v in x]).astype("f")
        assert iq.shape == (100, 2, 16384) and np.isfinite(iq).all()
        np.savez(
            dest,
            iq=iq,
            pilot_indices=np.stack([v.pilot_indices for v in x]).astype("i8"),
            pilot_symbols=np.stack([v.pilot_symbols for v in x]).astype("complex64"),
            label=mi,
            snr_db=SNR[si],
        )
    return i


if __name__ == "__main__":
    (D / "protocol.json").write_text(json.dumps(protocol, indent=2))
    (D / "raw").mkdir(exist_ok=True)
    t = time.time()
    threadpool_limits(1)
    with mp.get_context("spawn").Pool(int(os.environ.get("IQCD_WORKERS", 4))) as pool:
        for j, k in enumerate(pool.imap_unordered(create, range(700)), 1):
            if j % 50 == 0 or j == 1:
                print(j, round(time.time() - t, 2))
    (D / "raw.done").touch()
