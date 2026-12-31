from pathlib import Path
import numpy as np, pandas as pd, json

D = Path("outputs/results/grid4/fine").resolve()
D.mkdir(parents=True, exist_ok=True)
assert (D / "pred.done").exists()
config = json.loads((D / "protocol.json").read_text())
rng = np.random.default_rng(20261230)
ns = config["lengths"]
ss = config["snr_db"]
seeds = [str(v) for v in config["seeds"]]
assert len(json.loads((D / "models.json").read_text())) == 4
meta = None
frames = []
rows = []
thresholds = []
for n in ns:
    df = pd.read_csv(D / f"n{n}_pred.csv")
    assert len(df) == 70000 and (df.groupby(["snr_db", "label"]).size() == 1000).all()
    if frames:
        assert df.iloc[:, :4].equals(meta)
    meta = df.iloc[:, :4]
    score = (df[seeds].values == df.label.to_numpy()[:, None]).astype("i2")
    frames.append(score.sum(axis=1))
    acc = []
    for s in ss:
        a = score[df.snr_db == s]
        m = 100 * a.mean()
        acc.append(m)
        per = 100 * a.mean(axis=0)
        rows.append([n, s, len(a), m, per.std(ddof=1), *per])
    for th in config["thresholds"]:
        ix = np.flatnonzero(np.array(acc) >= th)
        ix = [i for i in ix if np.all(np.asarray(acc[i:]) >= th)]
        thresholds.append([n, th, ss[ix[0]] if len(ix) else np.nan])
a = pd.DataFrame(
    rows, columns=["N", "snr_db", "frames", "accuracy_pct", "sd_pp"] + seeds
)
a.to_csv(D / "accuracy.csv", index=False, float_format="%.8f")
print(a.pivot(index="snr_db", columns="N", values="accuracy_pct").round(4))
t = pd.DataFrame(thresholds, columns=["N", "threshold_pct", "first_sustained_snr_db"])
t.to_csv(D / "thresholds.csv", index=False)
print(t)
rows = []
for s in ss:
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        delta = (frames[j] - frames[i])[meta.snr_db.values == s].reshape(7, 1000)
        total = np.zeros(20000)
        for y in delta:
            v, c = np.unique(y, return_counts=True)
            total += rng.multinomial(1000, c / 1000, 20000) @ v
        lo, hi = np.quantile(total * 100 / 35000, [0.025, 0.975])
        rows.append([s, ns[i], ns[j], delta.mean() * 20, lo, hi])
b = pd.DataFrame(
    rows,
    columns=["snr_db", "N1", "N2", "gain_pp", "pointwise_95_low", "pointwise_95_high"],
)
b.to_csv(D / "gains.csv", index=False, float_format="%.8f")
print(b[b.N1 >= 4096].round(4).to_string(index=False))
