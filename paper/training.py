"""Shared training recipe and checkpoint state."""

import json, random
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.models.drc_dualnet import DRCDualNet
from layout import COLS, names


def digest(x):
    return sha256(x.read_bytes()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(".new")
    tmp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def save_tensor(path, content):
    tmp = path.with_suffix(".new")
    torch.save(content, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fingerprint(data, cd=False):
    h = sha256()
    for k, (d, x, e) in data.items():
        h.update(k.encode())
        h.update(d.to_numpy(dtype=np.float64).tobytes())
        for v in (e,) if cd else (x, e):
            h.update(memoryview(np.ascontiguousarray(v)).cast("B"))
    return h.hexdigest()


def signatures(a, seed, config, fprint, source):
    batch, epochs = (16, 1) if a.smoke else (128, 100)

    def token(code, fp):
        return sha256(
            json.dumps(
                [
                    source,
                    fp,
                    code,
                    seed,
                    config,
                    COLS[config["evm_dim"]],
                    batch,
                    epochs,
                    digest(Path("src/models/drc_dualnet.py")),
                    digest(Path("src/models/constellation_stream.py")),
                    digest(Path("src/models/raw_stream.py")),
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()

    sigs = [token(digest(Path(__file__)), fprint)]
    return sigs


def completed(a, seed, config, stats, fprint, source):
    ck = a.dest / "weights" / str(seed)
    done = ck / "finished.json"
    if not done.exists():
        return False
    meta = json.loads(done.read_text())
    if (
        meta["token"] not in signatures(a, seed, config, fprint, source)
        or meta["seed"] != seed
        or meta["indices"] != COLS[config["evm_dim"]]
        or meta["features"] != names(config["evm_dim"])
        or json.dumps(meta["model_config"], sort_keys=True)
        != json.dumps(config, sort_keys=True)
        or not all(np.array_equal(meta["evm_stats"][k], v) for k, v in stats.items())
        or meta["sha256"] != digest(ck / "best.pt")
    ):
        raise ValueError(
            f"Incompatible checkpoint at {ck}. Check the dataset and output directory."
        )
    return True


def fit(a, data, helper, original, seed, fprint):
    _, mc, st, source = original
    config = dict(mc)
    dim = config["evm_dim"]
    if dim not in (14, 28, 29, 33, 43, 48):
        raise ValueError(dim)
    stats = st
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = DRCDualNet(**config).to(a.device)
    if model.constellation_stream.net[0].in_features != dim:
        raise ValueError("Unexpected first layer")
    batch, epochs = (16, 1) if a.smoke else (128, 100)
    ck = a.dest / "weights" / str(seed)
    ck.mkdir(parents=True, exist_ok=True)
    last, best, done = [ck / k for k in ("last.pt", "best.pt", "finished.json")]
    sigs = signatures(a, seed, config, fprint, source)
    sig = sigs[0]
    ds = {}
    for k, (d, x, e) in data.items():
        # The parent normalizes once for the entire group of seeds.
        if helper is None:
            u = e
            y = d
        else:
            u = np.ascontiguousarray(helper._standardize_evm(e, stats))
            y = d.label.to_numpy()
        ds[k] = (
            torch.from_numpy(x) if config["use_iq_stream"] else None,
            torch.from_numpy(u),
            torch.tensor(y, dtype=torch.long),
        )

    def forward(k, i):
        x, e, y = ds[k]
        iq = None if x is None else x[i].to(a.device)
        logits = model(iq, None, None, evm_features=e[i].to(a.device))
        return logits, y[i].to(a.device)

    @torch.no_grad()
    def evaluate(k):
        model.eval()
        out = []
        for i in torch.arange(len(ds[k][2])).split(batch):
            v, _ = forward(k, i)
            if not torch.isfinite(v).all():
                raise FloatingPointError(k)
            out.append(v.argmax(1).cpu())
        return torch.cat(out)

    if completed(a, seed, config, stats, fprint, source):
        print(f"Reuse completed D{dim} seed {seed}")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        log = []
        top = -1.0
        winner = 0
        best_state = None
        if last.exists():
            r = load(last)
            if r["token"] not in sigs:
                raise ValueError(
                    "Resume signature changed. Use a clean output directory."
                )
            model.load_state_dict(r["model"])
            opt.load_state_dict(r["opt"])
            sch.load_state_dict(r["sch"])
            gen.set_state(r["gen"])
            torch.set_rng_state(r["cpu"])
            if a.device.startswith("cuda"):
                torch.cuda.set_rng_state(r["cuda"], device=a.device)
            log, top, winner, best_state = r["log"], r["top"], r["winner"], r["best"]
            print("Resume", seed, "after epoch", len(log))
        while len(log) < epochs and len(log) - winner < 25:
            model.train()
            order = torch.randperm(len(ds["train"][2]), generator=gen)
            if len(order) % batch == 1:
                order = order[:-1]
            for i in order.split(batch):
                opt.zero_grad(set_to_none=True)
                v, y = forward("train", i)
                loss = torch.nn.functional.cross_entropy(v, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("train")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sch.step()
            score = float((evaluate("val") == ds["val"][2]).float().mean())
            log.append(dict(epoch=len(log) + 1, val_acc=score))
            if score > top:
                top, winner = score, len(log)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            save_tensor(
                last,
                dict(
                    token=sig,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    gen=gen.get_state(),
                    cpu=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(a.device)
                    if a.device.startswith("cuda")
                    else None,
                    log=log,
                    top=top,
                    winner=winner,
                    best=best_state,
                ),
            )
            print(
                a.dest.name,
                f"D{dim}",
                seed,
                "epoch",
                len(log),
                "val",
                round(score, 6),
                flush=True,
            )
        save_tensor(best, best_state)
        pd.DataFrame(log).to_csv(ck / "val.csv", index=False)
        write(
            done,
            dict(
                token=sig,
                sha256=digest(best),
                seed=seed,
                best_epoch=winner,
                val_acc=top,
                model_config=config,
                indices=COLS[dim],
                features=names(dim),
                evm_stats={k: v.tolist() for k, v in stats.items()},
                params=sum(v.numel() for v in model.parameters()),
            ),
        )
    model.load_state_dict(load(best))
    return model.eval(), config, stats, digest(best)
