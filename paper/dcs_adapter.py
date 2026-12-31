"""Adapter for the separately provided upstream DCS-Net implementation."""

from pathlib import Path
import random, hashlib, json, torch
import pandas as pd
import numpy as np


def get_dcs(a):
    import importlib.util

    text = a.official.read_text(encoding="utf-8").strip().encode()
    if (
        hashlib.sha256(text).hexdigest()
        != "5906cf7acd3c2b0a016975e0f8e8a0dba634b968658c2ef54d4e01be0e8e3036"
    ):
        raise ValueError(
            "The official model.py differs from the reviewed version. See README."
        )
    spec = importlib.util.spec_from_file_location("official_dcs", a.official)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.DCS_Net


def fit(a, ctx, split, key, s, dcs):
    assert dcs and key == "comp"
    torch.manual_seed(s)
    np.random.seed(s)
    random.seed(s)
    rng = torch.Generator().manual_seed(s)
    _, models, helper, device, _ = ctx
    _, mc, st, _ = models[s]
    model = dcs(num_classes=7).to(device)
    data = {}
    for name, (d, x, e) in split.items():
        h = helper._standardize_evm(e, st)

        data[name] = (
            torch.from_numpy(x),
            torch.from_numpy(h),
            torch.as_tensor(d.label.to_numpy(copy=True), dtype=torch.long),
        )

    def predict(name, i):
        x, h, y = data[name]
        xx = x[i].to(device)
        return model(xx), y[i].to(device)

    @torch.no_grad()
    def evaluate(name):
        model.eval()
        return torch.cat(
            [
                predict(name, i)[0].argmax(1).cpu()
                for i in torch.arange(len(data[name][2])).split(batch)
            ]
        )

    batch = 8 if a.smoke else 128
    epochs = 1 if a.smoke else 100
    ck = a.dest / "weights" / key / str(s)
    ck.mkdir(parents=True, exist_ok=True)
    best = ck / "best.pt"
    marker = ck / "finished.json"
    token = hashlib.sha256(
        (
            Path(__file__).read_text() + models[s][3] + key + str(s) + str(a.smoke)
        ).encode()
    ).hexdigest()
    if marker.exists() and json.loads(marker.read_text())["token"] != token:
        raise RuntimeError("Stale weights. Choose a new --out directory.")
    if not marker.exists():
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        top = -1
        log = []
        for epoch in range(epochs):
            model.train()
            for i in torch.randperm(len(data["train"][2]), generator=rng).split(batch):
                opt.zero_grad(set_to_none=True)
                v, y = predict("train", i)
                loss = torch.nn.functional.cross_entropy(v, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(key)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()
            val = float((evaluate("val") == data["val"][2]).float().mean())
            log.append(dict(epoch=epoch + 1, val_acc=val))
            if val > top:
                top = val
                winner = epoch
                torch.save(model.state_dict(), best)
            print(key, s, epoch + 1, round(val, 5), flush=True)
            if epoch - winner >= 25:
                break
        pd.DataFrame(log).to_csv(ck / "val.csv", index=False)
        marker.write_text(
            json.dumps(
                dict(
                    token=token,
                    best_epoch=winner + 1,
                    val_acc=top,
                    n_parameters=sum(v.numel() for v in model.parameters()),
                )
            )
        )
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    return evaluate("test").numpy()
