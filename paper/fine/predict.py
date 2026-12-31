from front import D, L, comp, fl, prefix, read, ref
import h5py, json, numpy as np, time, torch
from pipeline import load
from core import infer, normalize
import pandas as pd
from types import SimpleNamespace

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
a = SimpleNamespace(
    root=D.parent,
    seeds=list(fl.SEEDS),
    dev=torch.device("cuda"),
    batch_size=128,
    helper=fl.module("29_validate_feature_degradation.py"),
)
models = {n: load(a, f"length/n{n}") for n in L}
(D / "models.json").write_text(
    json.dumps(
        {n: {s: v[-1] for s, v in bank.items()} for n, bank in models.items()}, indent=2
    )
)


def predict(n, r, z, e):
    x = normalize(comp(r[0], *z.T))
    return np.column_stack(list(infer(a, models[n], x, e).values()))


for n in L:
    r, idx = ref(n)
    q = fl.paths(n)
    with h5py.File(q["pilot"]) as h, h5py.File(q["symbol"]) as g:
        z = np.stack([h["pilot_mu_hat"][idx], h["pilot_fd0_hat"][idx]], 1)
        from receiver import IDX

        e = g["evm_features"][idx][:, IDX]
    base = pd.read_csv(a.root / "length" / f"n{n}_pred.csv").set_index("frame_index")
    np.testing.assert_array_equal(
        predict(n, r, z, e), base.loc[idx, list(map(str, a.seeds))].values
    )
    print("verified original predictions", n, len(idx))
assert (D / "cd.done").exists()
e = np.load(D / "cd.npy")
z = {n: np.load(D / f"pilot{n}.npy") for n in L}
t = time.time()
pred = {n: [] for n in L}
for i in range(0, 700, 5):
    r = [np.concatenate(items) for items in zip(*(read(j) for j in range(i, i + 5)))]
    for k, n in enumerate(L):
        pred[n].append(
            predict(
                n,
                prefix(r, n),
                z[n][i : i + 5].reshape(-1, 2),
                e[i : i + 5, k].reshape(-1, 28),
            )
        )
    if (i + 5) % 50 == 0:
        print("paired predictions", i + 5, round(time.time() - t, 1))
idx = np.arange(70000)
for n in L:
    v = np.concatenate(pred[n])
    assert v.shape == (70000, 5) and np.isin(v, range(7)).all()
    df = pd.DataFrame(
        dict(
            frame_index=idx,
            label=idx // 10000,
            snr_db=(idx // 1000) % 10 - 4,
            rep=idx % 1000,
        )
    )
    df[list(map(str, a.seeds))] = v
    df.to_csv(D / f"n{n}_pred.csv", index=False)
    print(
        n,
        df.assign(acc=(v == df.label.values[:, None]).mean(1) * 100)
        .groupby("snr_db")
        .acc.mean()
        .round(4)
        .tolist(),
    )
(D / "pred.done").touch()
