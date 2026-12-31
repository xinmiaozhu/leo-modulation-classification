from layout import COLS, DIMS, SEEDS, TEST
from core import valid as need, jsonread as read
from training import digest as sha
import json, hashlib


def sig(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def stage(root, msg):
    print(msg, flush=True)


from core import Path, h5py, np, os, pd, phase, torch

"""Direct single-frame timings. No cached front end, feature slice or ensemble."""
import platform
from time import perf_counter_ns as clock
import core as c
from core import tr as base, g as gridtools
from src.signal.pilot_fir import equalize
from descriptors import vector
from src.utils.math_utils import complex_to_iq
from src.drc_hoc.dcft_estimator import DCFTPilotEstimator, DCFTConfig
from src.drc_hoc.pilot_estimator import PilotMuEstimatorConfig
from threadpoolctl import threadpool_limits, threadpool_info


def raw_frames(a):
    frames = []
    for name in TEST:
        path, df = a.inputs["test", name]
        pick = (
            df.groupby(["label", "snr_db"])
            .sample(n=1, random_state=42)
            .sort_values("frame_index")
        )
        if a.smoke:
            pick = pick.head(2)
        with h5py.File(path, "r") as h:
            for row in pick.itertuples():
                j = int(row.frame_index)
                frames.append(
                    (
                        name,
                        j,
                        row.label,
                        row.snr_db,
                        h["iq"][j],
                        h["pilot_indices"][j],
                        h["pilot_symbols"][j],
                    )
                )
    return frames


def front(rx, x, ix, ps):
    iq = complex_to_iq(rx.front(x, ix, ps)).astype("f")
    return equalize(iq, ix, ps)[0].astype("f")


def parity(a, records):
    for start in range(0, len(records), 32):
        group = records[start : start + 32]
        raw = {
            k: np.stack([r[i] for r in group])
            for i, k in enumerate(["iq", "pilot_indices", "pilot_symbols"], 4)
        }
        f, m, _ = gridtools.search(gridtools.bank(raw), 320, 1024, False)
        comp = phase.compensated(dict(raw, fh=f, mh=m), False)
        for v, (_, _, _, _, x, ix, ps) in zip(comp, group):
            iq = front(a.rx, x, ix, ps)
            expected = equalize(np.stack([v.real, v.imag]), ix, ps)[0].astype("f")
            np.testing.assert_array_equal(iq, expected)
            z = iq[0] + 1j * iq[1]
            ref = a.rx.vector(48, z, ix, ps)
            need(np.isfinite(ref).all(), "Invalid reference descriptor")
            for dim in DIMS:
                q = vector(a.rx, dim, z, ix, ps)
                np.testing.assert_array_equal(
                    q, ref[COLS[dim]], err_msg=f"{dim}-D online path"
                )
    print(
        "PASS exact DCFT/FIR and six descriptor paths on",
        len(records),
        "frames",
        flush=True,
    )


def processor():
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


@torch.inference_mode()
def measure(a, models, force):
    stage(
        a.root,
        "Single-thread CPU latency: fresh DCFT, FIR, descriptor, normalization and classification",
    )
    info = dict(
        processor=processor(),
        platform=platform.platform(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        batch=1,
        threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        seeds=SEEDS,
        paired_rotations=6,
        frames_per_channel=2 if a.smoke else 77,
        warmups_per_model=1 if a.smoke else 10,
        cpus=sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else [],
        width_implementation="online subsets, exact_mixture, verified against original 48",
        feature_definition="descriptor_ms = matched filter to raw descriptor. features_ms also includes IQ and descriptor normalization and tensor conversion.",
        total_definition="e2e_direct_ms = raw frame to argmax, including fresh DCFT and pilot FIR, no disk I/O",
    )
    key = sig([a.tag, info, [v[3] for g in models.values() for v in g.values()]])
    done = a.root / "timing_done.json"
    if done.exists() and not force:
        d = read(done)
        need(
            key == d["key"]
            and all(sha(a.root / f) == h for f, h in d["files"].items()),
            "Timing environment or files changed. Use retime for a completed full run.",
        )
        print("Reuse verified CPU measurements")
        return d["rows"]
    need(info["threads"] == info["interop"] == 1, info)
    records = raw_frames(a)
    need(len(records) == 4 * info["frames_per_channel"], len(records))
    with h5py.File(c.p.PILOT) as h:
        import json

        cfg = PilotMuEstimatorConfig(**json.loads(h.attrs["pilot_mu_config_json"]))
    a.rx.dcft = DCFTPilotEstimator(
        cfg,
        DCFTConfig(
            coarse_mu_step_hz_per_s=320, fft_size=1024, unwrap_centered_cfo=False
        ),
    )

    def once(dim, seed, rec):
        _, _, _, _, x, ix, ps = rec
        net, _, st, _ = models[dim][seed]
        t0 = clock()
        iq = front(a.rx, x, ix, ps)
        t1 = clock()
        val = vector(a.rx, dim, iq[0] + 1j * iq[1], ix, ps)
        t2 = clock()
        iq_tensor = torch.from_numpy(c.p._preprocess_iq(iq, "iq", "zscore")[None])
        evm = torch.from_numpy(a.helper._standardize_evm(val, st)[None])
        t3 = clock()
        scores = net(iq_tensor, None, None, evm_features=evm)
        t4 = clock()
        pred = int(scores.argmax(1).item())
        t5 = clock()
        need(bool(torch.isfinite(scores).all()), "Nonfinite CPU logits")
        return dict(
            front_ms=(t1 - t0) / 1e6,
            descriptor_ms=(t2 - t1) / 1e6,
            features_ms=(t3 - t1) / 1e6,
            inference_ms=(t4 - t3) / 1e6,
            e2e_direct_ms=(t5 - t0) / 1e6,
            pred=pred,
        )

    rows = []
    rng = np.random.default_rng(20261226)
    with threadpool_limits(limits=1):
        parity(a, records)
        info["libraries"] = threadpool_info()
        need(
            all(lib["num_threads"] == 1 for lib in info["libraries"]),
            "Check native thread limits",
        )
        for s in SEEDS:
            for d in DIMS:
                for j in range(info["warmups_per_model"]):
                    once(d, s, records[j % len(records)])
        # Each model sees each matched frame once in each position.
        pairs = [(s, j) for s in SEEDS for j in range(len(records))]
        starts = rng.integers(0, 6, size=len(pairs))
        for repeat in range(6):
            for k in rng.permutation(len(pairs)):
                seed, j = pairs[k]
                rec = records[j]
                h = (int(starts[k]) + repeat) % 6
                for pos, dim in enumerate(DIMS[h:] + DIMS[:h]):
                    rows.append(
                        dict(
                            test=rec[0],
                            frame_index=rec[1],
                            label=rec[2],
                            snr_db=rec[3],
                            seed=seed,
                            dim=dim,
                            repeat=repeat,
                            position=pos,
                            **once(dim, seed, rec),
                        )
                    )
            print("CPU rotation", repeat + 1, "/6", flush=True)
    raw = pd.DataFrame(rows)
    group = raw.groupby(["test", "frame_index", "seed", "dim"])
    need(
        group.pred.nunique().eq(1).all() and group.position.nunique().eq(6).all(),
        "CPU replay or rotation",
    )
    cols = [k for k in raw if k.endswith("_ms")]
    need(
        len(raw) == len(records) * 5 * 6 * 6
        and np.isfinite(raw[cols]).all().all()
        and (raw[cols] > 0).all().all(),
        len(raw),
    )
    raw.to_csv(a.root / "latency_raw.csv", index=False)

    def summarize(t):
        row = {"observations": len(t)}
        for k in cols:
            row[k], row["p95_" + k] = t[k].quantile([0.5, 0.95])
        return row

    result = []
    for dim in DIMS:
        t = raw[raw.dim == dim]
        params = sum(w.numel() for w in models[dim][41][0].parameters())
        for name, chunk in [("all", t), *t.groupby("test")]:
            result.append(dict(dim=dim, test=name, params=params, **summarize(chunk)))
    out = pd.DataFrame(result)
    out.to_csv(a.root / "latency.csv", index=False)
    raw.groupby(["dim", "seed"])[cols].median().reset_index().to_csv(
        a.root / "latency_seed.csv", index=False
    )
    print(
        out[out.test == "all"][
            ["dim", "params", "descriptor_ms", "features_ms", "e2e_direct_ms"]
        ].to_string(index=False)
    )
    base.write(a.root / "timing_info.json", info)
    files = ["latency_raw.csv", "latency.csv", "latency_seed.csv", "timing_info.json"]
    base.write(
        done, dict(key=key, files={f: sha(a.root / f) for f in files}, rows=len(raw))
    )
    return len(raw)
