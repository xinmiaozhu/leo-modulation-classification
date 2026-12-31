import os
from pathlib import Path
import torch, numpy as np, h5py, json, time
from src.experiments import frame_length as fl

D = Path("outputs/results/grid4/fine").resolve()
D.mkdir(parents=True, exist_ok=True)
L = fl.LENGTHS


def read(i):
    with np.load(D / "raw" / f"{i:03d}.npz") as r:
        assert (int(r["label"]), int(r["snr_db"])) == (i // 100, (i // 10) % 10 - 4)
        return [r[k] for k in ("iq", "pilot_indices", "pilot_symbols")]


def prefix(r, n):
    return [
        np.ascontiguousarray(x[..., : (n if k == 0 else n // 128)])
        for k, x in enumerate(r)
    ]


def comp(iq, m, f):
    t = torch.arange(iq.shape[-1], device="cuda", dtype=torch.float32) / 200000.0
    x = torch.tensor(iq, device="cuda")
    c = torch.complex(x[:, 0], x[:, 1])
    m, f = [torch.tensor(a, device="cuda")[:, None] for a in (m, f)]
    y = c * torch.exp(
        -1j * (2.0 * torch.pi * f * t[None, :] + torch.pi * m * t.square()[None, :])
    )
    return torch.stack((y.real, y.imag), 1).cpu().numpy()


def ref(n):
    q = fl.paths(n)
    ids = np.arange(23100, 30800, 110)
    with h5py.File(q["raw"]) as r:
        return [r[k][ids] for k in ("iq", "pilot_indices", "pilot_symbols")], ids


if __name__ == "__main__":
    mod = fl.module("06_precompute_pilot_mu.py")
    assert (D / "raw.done").exists()
    torch.set_num_threads(1)
    start = time.time()
    for n in L:
        q = fl.paths(n)
        with h5py.File(q["pilot"]) as h:
            p = mod.PilotMuEstimatorConfig(
                **json.loads(h.attrs["pilot_mu_config_json"])
            )
            c = mod.DCFTConfig(**json.loads(h.attrs["dcft_config_json"]))
        assert (
            c.unwrap_centered_cfo
            and c.fft_size == fl.frontend_settings(n)["fft_size"]
            and c.coarse_mu_step_hz_per_s == fl.frontend_settings(n)["coarse_mu_step"]
        )

        def est(r):
            z = [
                mod._estimate_dcft_cuda_batch(
                    *[x[j : j + 64] for x in r],
                    config=p,
                    dcft_config=c,
                    device=torch.device("cuda"),
                    rrc_taps=mod.rrc_filter(beta=0.35, span=8, sps=8),
                )[:2]
                for j in range(0, len(r[0]), 64)
            ]
            return np.concatenate([np.stack(y, 1) for y in z]).astype("f")

        r, ids = ref(n)
        z = est(r)
        with h5py.File(q["pilot"]) as h, h5py.File(q["feature"]) as g:
            np.testing.assert_array_equal(z[:, 0], h["pilot_mu_hat"][ids])
            np.testing.assert_array_equal(z[:, 1], h["pilot_fd0_hat"][ids])
            np.testing.assert_allclose(
                comp(r[0], *z.T), g["iq_comp"][ids], rtol=1.0e-6, atol=1.0e-6
            )
        print("passed reference", n, c)
        zs = []
        for i in range(700):
            zs.append(est(prefix(read(i), n)))
            if i % 200 == 199:
                print(n, i + 1, round(time.time() - start, 1))
        zs = np.stack(zs)
        assert zs.shape == (700, 100, 2) and np.isfinite(zs).all()
        np.save(D / f"pilot{n}.npy", zs)
        print("complete", n, round(time.time() - start, 1))
