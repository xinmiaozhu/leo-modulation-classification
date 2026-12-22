"""Run or resume all four branches. Use --smoke for an isolated pipeline test."""
import argparse
import json
import os
from pathlib import Path
import sys
import hashlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import pandas as pd
import yaml
from src.experiments.multipath_frames import prepare
from src.signal.pilot_fir import DCFT, MODS


def configure(smoke):
    cfg = json.loads(Path("configs/experiment/multipath_fir_equalization.json").read_text(encoding="utf-8-sig"))
    cfg["train"] = yaml.safe_load(Path(cfg["training"]).read_text())["train"]
    cfg["train"]["num_workers"] = 0
    cfg.update(smoke=smoke, modulations=list(MODS), dcft=DCFT.dcft_config.to_dict(),
               pilot_search=DCFT.pilot_config.to_dict(), fir=dict(k=9,ridge=.01,lookahead_samples=4))
    if smoke:
        cfg.update(data_seed=41027,long_seed=41028,seeds=[41],counts=dict(train=2,val=1,static=1,long=1),draws=100)
        cfg["train"].update(epochs=1,batch_size=32)
    return cfg


def status(out, checkpoints, runs, active=None):
    rows = []
    for group,seed in runs:
        base = checkpoints/f"{group}_{seed}"
        state = ("complete" if (base/"done.json").exists() else
                 "running" if (group,seed)==active else
                 "paused" if (base/"last.pt").exists() else "pending")
        rows.append(dict(group=group,seed=seed,status=state))
    pd.DataFrame(rows).to_csv(out/"status.csv",index=False)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--stage", choices=[
        "all", "prepare", "train", "evaluate", "report", "benchmark", "diagnostics",
        "comparison-figure", "status",
    ], default="all")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    args = parser.parse_args()
    cfg = configure(args.smoke)
    name = "multipath_fir_equalization" + ("_smoke" if args.smoke else "")
    out = Path("outputs/results") / name
    cache = Path("data/experiments") / name
    checkpoints = Path("outputs/checkpoints") / name
    figures = out / "figures" if args.smoke else Path("outputs/figures/paper")
    if args.stage == "status":
        print((out / "status.csv").read_text(encoding="utf-8"), end="")
        return
    if args.stage == "comparison-figure":
        if args.smoke:
            parser.error("The paper figure requires the full experiment.")
        from src.plotting.channel_boundary import plot_multipath_comparison
        plot_multipath_comparison(
            out, figures / "multipath_fir_equalization_fig10_accuracy_vs_snr", cfg["snr"]
        )
        return
    if args.stage == "diagnostics":
        from src.experiments.multipath_report import validation_diagnostics
        validation_diagnostics(out, cache=cache/"val",
                               figure=figures/"multipath_fir_equalization_validation_pilot_mse_vs_snr")
        return
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    lock = out/"config.json"
    frozen = json.dumps(cfg,indent=2)
    if lock.exists() and lock.read_text()!=frozen:
        raise RuntimeError("Output already contains a different protocol")
    lock.write_text(frozen)
    files = [*Path("src").rglob("*.py"),Path(__file__).relative_to(ROOT),
             *Path("scripts").glob("09*.py"),*Path("scripts").glob("11*.py"),
             Path("configs/model/paper_iqformer.yaml"),Path("configs/model/dualnet_iq_evm.yaml")]
    head = Path(".git/HEAD").read_text().strip()
    revision = (Path(".git")/head[5:]).read_text().strip() if head.startswith("ref: ") else head
    record = dict(root=str(ROOT),git=revision,python=sys.executable,
                  sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    with (out/"invocations.jsonl").open("a") as log:
        print(json.dumps(dict(record,args=sys.argv)),file=log)
    runs = [(g,s) for s in cfg["seeds"] for g in "BDCA"]
    stage = args.stage
    if stage in ("all","prepare","train"):
        status(out,checkpoints,runs)
        prepare(cfg,cache,["train","val"],args.workers)
        if stage=="prepare":
            return
    if stage!="report":
        import torch
        from src.experiments.multipath_training import train,evaluate,benchmark
        torch.set_num_threads(4)
        print(torch.__version__,torch.cuda.get_device_name() if args.device=="cuda" else "cpu",flush=True)
    if stage in ("all","train"):
        for g,s in runs:
            if not (checkpoints/f"{g}_{s}"/"done.json").exists():
                status(out,checkpoints,runs,(g,s))
                print("Training",g,s,flush=True)
                train(cfg,checkpoints,g,s,args.device,cache=cache)
                status(out,checkpoints,runs)
    if stage in ("all","evaluate","benchmark"):
        if not all((checkpoints/f"{g}_{s}"/"done.json").exists() for g,s in runs):
            raise RuntimeError("Finish training before evaluation")
        if stage!="evaluate":
            benchmark(cfg,out,checkpoints=checkpoints)
        if stage!="benchmark":
            for split in ("static","long"):
                prepare(cfg,cache,[split],args.workers)
                for g,s in runs:
                    evaluate(cfg,out,split,g,s,args.device,cache=cache,checkpoints=checkpoints)
    if stage in ("all","report"):
        from src.experiments.multipath_report import report
        for split in ("static","long"):
            report(cfg,out/split,cache=cache/split,
                   figure=figures/f"multipath_fir_equalization_{split}_accuracy_vs_snr")
        if not args.smoke:
            from src.plotting.channel_boundary import plot_multipath_comparison
            plot_multipath_comparison(
                out, figures / "multipath_fir_equalization_fig10_accuracy_vs_snr", cfg["snr"]
            )


if __name__=="__main__":
    main()
