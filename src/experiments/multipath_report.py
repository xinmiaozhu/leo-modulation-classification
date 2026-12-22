"""Frame-paired, seed-paired evaluation for one channel at a time."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from src.plotting.common import (IEEE_TRANS_PALETTE, boxed_legend, format_ieee_axis,
                                 set_ieee_trans_style, set_panel_aspect_10_9)


def bootstrap(delta, draws, seed):
    """Input axes: seed, class, SNR, repetition. Collapse seed weights before frame draws."""
    rng = np.random.default_rng(seed)
    k, classes, levels, reps = delta.shape
    samples = []
    for start in range(0,draws,100):
        n = min(100,draws-start)
        weights = rng.multinomial(k,np.full(k,1/k),size=n)/k
        pooled = (weights @ delta.reshape(k,-1)).reshape(n,classes,levels,reps)
        idx = rng.integers(reps,size=pooled.shape)
        samples.append(np.take_along_axis(pooled,idx,axis=3).mean(axis=(1,3)))
    per_level = np.concatenate(samples)
    return np.percentile(np.c_[per_level,per_level.mean(1)], [2.5,97.5], axis=0)


def plot(table, path, smoke):
    path.parent.mkdir(parents=True, exist_ok=True)
    styles = [("A","IQFormer","black","o","--"),("B","IQCDNet","red","^","-."),
              ("C","IQFormer + EQ","blue","s",":"),("D","IQCDNet + EQ","green","D","-")]
    with plt.rc_context():
        set_ieee_trans_style()
        width,height = 210.088/72,184.58284/72
        fig,ax = plt.subplots(figsize=(width,height))
        for group,label,key,marker,ls in styles:
            d = table[(table.metric==group)&(table.snr!="all")]
            snr = d.snr.to_numpy(dtype=float)
            color = IEEE_TRANS_PALETTE[key]
            ax.plot(snr,d["mean"],label=label,color=color,linestyle=ls,marker=marker,
                    linewidth=1.45 if group=="D" else 1.15,markersize=3,
                    markeredgewidth=.75,markerfacecolor=color if group in "BD" else "white")
        ax.set(xticks=snr,xlim=(snr[0]-.5,snr[-1]+.5),ylim=(0,101.5),
               yticks=np.arange(0,101,20),xlabel="SNR (dB)",ylabel="Classification accuracy (%)")
        format_ieee_axis(ax)
        set_panel_aspect_10_9(ax)
        boxed_legend(ax,loc="upper right" if smoke else "lower right",fontsize=8.5,borderaxespad=.12)
        if smoke:
            ax.text(.04,.54,"SMOKE TEST",transform=ax.transAxes,fontsize=9,color=".4")
        fig.tight_layout(pad=.35)
        for ext in ("pdf","png"):
            fig.savefig(path.with_suffix(f".{ext}"),dpi=600,
                        bbox_inches=Bbox.from_bounds(0,0,width,height),pad_inches=0)
        plt.close(fig)


def report(cfg,folder, *, cache=None, figure=None):
    cache = folder if cache is None else cache
    canonical = figure is not None
    figure = folder/"accuracy_vs_snr" if figure is None else figure
    keys = ["frame_id","label","snr"]
    ref = pd.read_csv(cache/"frames.csv")[keys].sort_values(["label","snr","frame_id"]).reset_index(drop=True)
    reps = cfg["counts"][folder.name]
    expected = pd.MultiIndex.from_product([range(7),cfg["snr"]])
    counts = ref.groupby(["label","snr"]).size()
    if (ref.frame_id.duplicated().any() or not counts.index.equals(expected)
            or not counts.eq(reps).all()):
        raise ValueError("Invalid strata")
    scores = {}
    for g in "ABCD":
        rows = []
        for seed in cfg["seeds"]:
            df = pd.read_csv(folder/f"{g}_{seed}.csv").sort_values(["label","snr","frame_id"]).reset_index(drop=True)
            if not df[keys].equals(ref) or not df.prediction.isin(range(7)).all():
                raise ValueError(f"Invalid predictions: {g} {seed}")
            rows.append((df.label==df.prediction).to_numpy().reshape(7,len(cfg["snr"]),reps))
        scores[g] = np.stack(rows)*100.
    a,b,c,d = scores.values()
    scores.update({"D-C":d-c,"D-B":d-b,"C-A":c-a,"B-A":b-a,"(D-C)-(B-A)":(d-c)-(b-a)})
    ci = bootstrap(d-c,cfg["draws"],cfg["bootstrap_seed"])
    results = []
    for name,x in scores.items():
        means = x.mean(axis=(1,3))
        for i,(snr,v) in enumerate(zip([*cfg["snr"],"all"],np.c_[means,means.mean(1)].T)):
            row = dict(metric=name,snr=snr,unit="%" if len(name)==1 else "pp",
                       mean=v.mean(),seed_sd=v.std(ddof=1) if len(v)>1 else None)
            row.update({f"seed_{s}":value for s,value in zip(cfg["seeds"],v)})
            if name=="D-C":
                row.update(low95=ci[0,i],high95=ci[1,i])
            results.append(row)
    table = pd.DataFrame(results)
    table.to_csv(folder/("snr_summary.csv" if canonical else "metrics.csv"),index=False)
    table[table.snr.isin([5,"all"])].to_csv(folder/("accuracy_summary.csv" if canonical else "summary.csv"),index=False)
    plot(table,figure,cfg["smoke"])


def validation_diagnostics(out, *, cache=None, figure=None):
    """Compare fixed-phase scalar-only and FIR+scalar fits on the same valid pilots."""
    import json
    from src.experiments.multipath_frames import sample, digest
    from src.signal.pilot_fir import design, crossfit
    from src.utils.math_utils import to_complex

    cfg = json.loads((out/"config.json").read_text())
    folder = out/"val"
    cache = folder if cache is None else cache
    figure = folder/"median_pilot_mse_db" if figure is None else figure
    folder.mkdir(parents=True, exist_ok=True)
    figure.parent.mkdir(parents=True, exist_ok=True)
    template,_ = sample(cfg,"val",0,0,0)
    p,b = template.pilot_indices,template.pilot_symbols.astype(complex)
    frames = pd.read_csv(cache/"frames.csv").set_index("frame_id")
    rows = []
    for path in sorted(cache.glob("????.npz")):
        with np.load(path) as cache:
            for key,x in zip(cache["ids"],cache["x"],strict=True):
                if frames.at[key,"x_hash"] != digest(x):
                    raise ValueError(key)
                X,valid = design(to_complex(x),p)
                target = b[valid]
                center = X[:,4]
                parity = np.flatnonzero(valid)%2
                errors = []
                for fold in (0,1):
                    train = parity!=fold
                    gain = np.vdot(target[train],center[train]) / np.vdot(target[train],target[train])
                    errors.extend(abs(center[~train]/gain-target[~train])**2)
                eq,_ = crossfit((X,valid),b)
                rows.append((key,frames.at[key,"snr"],np.mean(errors),eq))
    data = pd.DataFrame(rows,columns=["frame_id","snr","scalar","fir"])
    if len(data)!=len(frames) or data.frame_id.duplicated().any():
        raise ValueError("Incomplete validation cache")
    data.to_csv(folder/"pilot_mse.csv",index=False)
    summary = 10*np.log10(data.groupby("snr")[["scalar","fir"]].median())
    summary.to_csv(folder/"median_pilot_mse_db.csv")
    with plt.rc_context():
        set_ieee_trans_style()
        width,height = 210.088/72,184.58284/72
        fig,ax = plt.subplots(figsize=(width,height))
        for name,label,color,marker,ls in [("scalar","DCFT","black","o","--"),
                                            ("fir","DCFT + EQ","red","^","-")]:
            ax.plot(summary.index,summary[name],marker=marker,linestyle=ls,label=label,
                    color=IEEE_TRANS_PALETTE[color],linewidth=1.15,markersize=3.,
                    markeredgewidth=.75,markerfacecolor="white" if name=="scalar" else IEEE_TRANS_PALETTE[color])
        ax.set(xticks=summary.index,xlim=(-10.5,20.5),xlabel="SNR (dB)",
               ylabel="Median held-out pilot MSE (dB)")
        format_ieee_axis(ax)
        set_panel_aspect_10_9(ax)
        boxed_legend(ax,loc="upper right",fontsize=8.5,borderaxespad=.12)
        fig.tight_layout(pad=.35)
        for ext in ("pdf","png"):
            fig.savefig(figure.with_suffix(f".{ext}"),dpi=600,
                        bbox_inches=Bbox.from_bounds(0,0,width,height),pad_inches=0)
        plt.close(fig)


if __name__=="__main__":
    from pathlib import Path
    validation_diagnostics(Path("outputs/multipath_fir/full"))
