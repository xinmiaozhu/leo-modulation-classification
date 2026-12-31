from core import np, p, pd, torch, tr, valid

"""Batch-one, one CPU thread, no pilot FIR. Never time a projected cache."""
from time import perf_counter_ns as clock
from src.utils.math_utils import complex_to_iq
from threadpoolctl import threadpool_limits, threadpool_info
import platform


@torch.inference_mode()
def measure(a, records):
    from copy import deepcopy

    nets = {s: deepcopy(m).cpu().eval() for s, (m, _, _, _) in a.models.items()}

    def one(rec, s):
        i, x, j, u = rec
        net = nets[s]
        st = a.models[s][2]
        t = clock()
        z = a.rx.front(x, j, u).astype("complex64")
        t1 = clock()
        e = a.rx.vector(28, z, j, u)
        t2 = clock()
        x = torch.from_numpy(
            p._preprocess_iq(complex_to_iq(z).astype("f"), "iq", "zscore")[None]
        )
        ev = torch.from_numpy(a.helper._standardize_evm(e, st)[None])
        t3 = clock()
        out = net(x, None, None, evm_features=ev)
        t4 = clock()
        pred = int(out.argmax(1).item())
        end = clock()
        valid(torch.isfinite(out).all().item(), "CPU logits")
        return dict(
            seed=s,
            frame_index=i,
            pred=pred,
            front_ms=(t1 - t) * 1e-6,
            descriptor_ms=(t2 - t1) * 1e-6,
            features_ms=(t3 - t1) * 1e-6,
            infer_ms=(t4 - t3) * 1e-6,
            e2e_direct_ms=(end - t) * 1e-6,
        )

    rows = []
    with threadpool_limits(limits=1):
        valid(
            torch.get_num_threads() == 1
            and all(z["num_threads"] == 1 for z in threadpool_info()),
            "CPU threads",
        )
        for s in a.seeds:
            for i in range(1 if a.smoke else 10):
                one(records[i % len(records)], s)
        rng = np.random.default_rng(20261227)
        pairs = [(r, s) for r in records for s in a.seeds]
        for k in range(2 if a.smoke else 4):
            for i in rng.permutation(len(pairs)):
                rows.append(dict(repeat=k, **one(*pairs[i])))
    df = pd.DataFrame(rows)
    valid(
        df.groupby(["seed", "frame_index"]).pred.nunique().eq(1).all(),
        "Unstable CPU predictions",
    )
    cols = [q for q in df if q.endswith("_ms")]
    valid(np.isfinite(df[cols]).all().all() and (df[cols] > 0).all().all(), "timing")
    p.save(a, "direct_raw", df)
    result = []
    for name, gp in [("all", df), *df.groupby("seed")]:
        row = dict(dim=28, receiver="no_fir", seed=name, n=len(gp))
        for key in cols:
            row[key], row["p95_" + key] = gp[key].quantile([0.5, 0.95])
        result.append(row)
    p.save(a, "direct", pd.DataFrame(result))
    tr.write(
        a.dest / "cpu.json",
        dict(
            machine=platform.platform(),
            cpu=platform.processor(),
            threads=1,
            batch=1,
            torch=str(torch.__version__),
            frames=len(records),
            numpy=str(np.__version__),
            warmup=1 if a.smoke else 10,
        ),
    )
    print("Direct 28-D no FIR", result[0], flush=True)
