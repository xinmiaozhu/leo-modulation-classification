"""Only seed fits run on the GPU workers. Inference and summaries stay in the parent."""

import gc, multiprocessing as mp, os, shutil, tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import training as tr
from src.models.drc_dualnet import DRCDualNet

SOURCE = "protocol-b-28-v1"


def initialize(device):
    torch.set_num_threads(1)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device).index or 0)


def fit_seed(a, seed, mc, stats, fp, blocks):
    # Workers never receive parent models, CUDA tensors, HDF5 handles or process pools.
    data = {
        k: (
            labels,
            None if path is None else np.load(path, mmap_mode="c", allow_pickle=False),
            e,
        )
        for k, (labels, path, e) in blocks.items()
    }
    print(
        "Seed start",
        a.dest,
        seed,
        "pid",
        os.getpid(),
        "IQ",
        mc["use_iq_stream"],
        flush=True,
    )
    try:
        tr.fit(a, data, None, (None, mc, stats, SOURCE), seed, fp)
        return "ok"
    except torch.cuda.OutOfMemoryError:
        print("CUDA OOM", a.dest, seed, flush=True)
        return "oom"
    finally:
        del data
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()


def scratch(a, nbytes):
    # One shared, copy-on-write host mapping per split. No giant IPC messages.
    if os.getenv("IQ28_TMPDIR"):
        path = Path(os.environ["IQ28_TMPDIR"])
    else:
        ram = Path("/dev/shm")
        path = (
            ram
            if (
                ram.is_dir()
                and os.access(ram, os.W_OK)
                and shutil.disk_usage(ram).free > nbytes * 1.25 + 512 * 1024**2
            )
            else a.root
        )
    path.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path).free < nbytes + 64 * 1024**2:
        raise OSError("Insufficient scratch space. Set IQ28_TMPDIR to a local disk.")
    return path


class Scheduler:
    def __init__(self, jobs, device):
        self.jobs = jobs
        self.device = device
        self.pool = None

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def execute(self, opt, missing, mc, stats, fp, blocks):
        if not missing:
            return
        if self.pool is None:
            self.pool = ProcessPoolExecutor(
                max_workers=self.jobs,
                mp_context=mp.get_context("spawn"),
                initializer=initialize,
                initargs=(self.device,),
            )

        def submit(seed):
            return self.pool.submit(fit_seed, opt, seed, mc, stats, fp, blocks)

        tasks = {submit(s): s for s in missing[: self.jobs]}
        todo = iter(missing[self.jobs :])
        oom = False
        try:
            while tasks:
                fut = next(as_completed(tasks))
                s = tasks.pop(fut)
                if fut.result() == "oom":
                    oom = True
                else:
                    print("Seed completed", opt.dest, s, flush=True)
                if not oom:
                    nxt = next(todo, None)
                    if nxt is not None:
                        tasks[submit(nxt)] = nxt
        except BaseException:
            self.close()
            raise
        if oom:
            self.close()
            if self.jobs == 1:
                raise RuntimeError(
                    "Single-worker CUDA memory exhausted. Free GPU memory, then resume."
                )
            self.jobs = 1
            resume = [
                s for s in missing if not tr.completed(opt, s, mc, stats, fp, SOURCE)
            ]
            print(
                "Switching to one trainer. Resume unfinished seeds", resume, flush=True
            )
            self.execute(opt, resume, mc, stats, fp, blocks)

    def fit(self, a, data, config, stats):
        cd = not config["use_iq_stream"]
        fp = tr.fingerprint(data, cd=cd)
        opt = SimpleNamespace(dest=a.dest, device=a.device, smoke=a.smoke)
        missing = [
            s for s in a.seeds if not tr.completed(opt, s, config, stats, fp, SOURCE)
        ]
        print(
            "Seed queue",
            a.dest,
            "pending",
            missing,
            "reused",
            len(a.seeds) - len(missing),
            "trainers",
            self.jobs,
            flush=True,
        )
        if missing:
            size = 0 if cd else sum(x.nbytes for _, x, _ in data.values())
            with tempfile.TemporaryDirectory(
                prefix="iq28_", dir=scratch(a, size)
            ) as dr:
                blocks = {}
                for k, (d, x, e) in data.items():
                    path = None
                    if not cd:
                        path = Path(dr) / (k + ".npy")
                        np.save(path, x, allow_pickle=False)
                    e = np.ascontiguousarray(a.helper._standardize_evm(e, stats))
                    blocks[k] = (d.label.to_numpy(copy=True), path, e)
                self.execute(opt, missing, config, stats, fp, blocks)
        models = {}
        for s in a.seeds:
            if not tr.completed(opt, s, config, stats, fp, SOURCE):
                raise RuntimeError(f"Unfinished seed {s} in {a.dest}")
            ck = a.dest / "weights" / str(s) / "best.pt"
            model = DRCDualNet(**config)
            model.load_state_dict(tr.load(ck), strict=True)
            models[s] = (model.to(a.device).eval(), config, stats, tr.digest(ck))
        return models
