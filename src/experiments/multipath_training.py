"""Adapter for the existing model factory, training loop and I/Q transform."""
from argparse import Namespace
from importlib import import_module
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.feature_dataset import _preprocess_iq
from src.experiments.multipath_frames import digest, sample
from src.signal.pilot_fir import compensate, equalize, descriptor, crossfit
from src.training.trainer import TrainConfig, Trainer
from src.utils.logger import setup_logger
from src.utils.seed import seed_everything

factory = import_module("scripts.11_train_model")


class Frames:
    def __init__(self, folder, group, stats=None):
        self.meta = pd.read_csv(folder/"frames.csv")
        self.label = torch.tensor(self.meta.label.values, dtype=torch.long)
        self.iq = torch.empty(len(self.label),2,8192)
        branch = "y" if group in "CD" else "x"
        self.stats = stats
        self.features = None
        cd = []
        i = 0
        for file in sorted(folder.glob("????.npz")):
            with np.load(file) as data:
                ids = data["ids"]
                for frame_id, iq in zip(ids, data[branch], strict=True):
                    if (self.meta.frame_id.iat[i] != frame_id or
                            digest(iq) != self.meta[branch+"_hash"].iat[i]):
                        raise ValueError(f"Shared waveform mismatch: {frame_id}")
                    self.iq[i] = torch.from_numpy(_preprocess_iq(iq))
                    i += 1
                if group in "BD":
                    cd.append(data[branch+"_cd"])
        if i != len(self.label):
            raise ValueError("Incomplete cache")
        if cd:
            values = np.concatenate(cd)
            if stats is None:
                if folder.name != "train":
                    raise ValueError("Missing training statistics")
                std = values.std(0) + 1e-8
                self.stats = [values.mean(0).tolist(), np.where(std>1e-8,std,1.).tolist()]
            mean, std = np.array(self.stats, np.float32)
            self.features = torch.from_numpy((values-mean)/std)

    def __len__(self):
        return len(self.label)

    def __getitem__(self,i):
        batch = dict(iq=self.iq[i], label=self.label[i])
        if self.features is not None:
            batch["evm_features"] = self.features[i]
        return batch


def build(group):
    dual = group in "BD"
    args = Namespace(model="drc_dualnet" if dual else "paper_iqformer",
                     model_config="configs/model/" + ("dualnet_iq_evm" if dual else "paper_iqformer")+".yaml")
    return factory.build_model(args, num_classes=7, hoc_dim=1, evm_dim=48 if dual else None)


def train(cfg, out, group, seed, device, *, cache=None):
    cache = out if cache is None else cache
    folder = out/f"{group}_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    setup_logger(log_file=folder/"train.log", reset=True)
    seed_everything(seed)
    tc = TrainConfig(**cfg["train"], device=device)
    data = Frames(cache/"train",group)
    val = Frames(cache/"val",group,data.stats)
    options = dict(batch_size=tc.batch_size, pin_memory=device=="cuda", num_workers=0)
    trainer = Trainer(build(group), DataLoader(data,shuffle=True,**options),
                      DataLoader(val,**options),tc,folder,
                      criterion=factory.DRCTrainingLoss(lambda_gate=0.), config_for_checkpoint=dict(group=group,seed=seed,stats=data.stats,train=tc.to_dict()))
    last = folder/"last.pt"
    result = trainer.fit(resume_from=last if last.exists() else None)
    (folder/"done.json").write_text(json.dumps(result,indent=2))


def restore(out, group, seed, device):
    state = torch.load(out/f"{group}_{seed}"/"best.pt",map_location="cpu",weights_only=False)
    model = build(group)
    model.load_state_dict(state["model_state_dict"])
    return model.to(device).eval(),state["config"]["stats"]


@torch.inference_mode()
def evaluate(cfg,out,split,group,seed,device, *, cache=None, checkpoints=None):
    cache = out if cache is None else cache
    checkpoints = out if checkpoints is None else checkpoints
    (out/split).mkdir(parents=True, exist_ok=True)
    path = out/split/f"{group}_{seed}.csv"
    if path.exists():
        return
    model,stats = restore(checkpoints,group,seed,device)
    data = Frames(cache/split,group,stats)
    predictions = []
    for batch in DataLoader(data,batch_size=cfg["train"]["batch_size"]):
        kw = {k:v.to(device) for k,v in batch.items() if k!="label"}
        logits = model(**kw,hoc=None,meta=None)
        predictions.extend(logits.argmax(1).tolist())
    table = data.meta[["frame_id","label","snr"]].copy()
    table["prediction"] = predictions
    table.to_csv(path.with_suffix(".tmp"),index=False)
    path.with_suffix(".tmp").replace(path)


@torch.inference_mode()
def benchmark(cfg,out, *, checkpoints=None):
    checkpoints = out if checkpoints is None else checkpoints
    torch.set_num_threads(1)
    frames = [sample(cfg,"val",i%7,i%len(cfg["snr"]),0)[0] for i in range(14)]
    rows = []
    for group in ["FIR","A","B","C","D"]:
        if group!="FIR":
            model,stats = restore(checkpoints,group,cfg["seeds"][0],"cpu")
        for i,s in enumerate(frames):
            p,b = s.pilot_indices,s.pilot_symbols
            start = time.perf_counter_ns()
            x,_ = compensate(s.iq,p,b)
            residual = None
            if group in ("C","D","FIR"):
                if group=="FIR":
                    start = time.perf_counter_ns()
                x,_,matrix = equalize(x,p,b)
                if group=="D":
                    residual,_ = crossfit(matrix,b)
            if group!="FIR":
                features = None
                if group in "BD":
                    mean,std = np.array(stats,np.float32)
                    features = torch.from_numpy((descriptor(x,p,b,residual)-mean)/std)[None]
                model(torch.from_numpy(_preprocess_iq(x))[None],None,None,evm_features=features)
            elapsed = (time.perf_counter_ns()-start)/1e6
            if i>=3:
                rows.append(dict(group=group,ms=elapsed,repeat=i-2,threads=1,warmup=3,
                                 cpu=platform.processor()))
    df = pd.DataFrame(rows)
    df.to_csv(out/"latency.csv",index=False)
    df.groupby("group").ms.agg(["mean","median","std","count"]).to_csv(out/"latency_ms.csv")
