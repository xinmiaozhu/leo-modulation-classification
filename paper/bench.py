from core import Path, copy, hashlib, module, np, os, p, pd, rx, torch, tr, valid
import importlib.util, time
from src.utils.math_utils import complex_to_iq


def dcs():
    source = Path(os.getenv("IQCD_DCS_SRC", "external/DCS-Net/models/model.py"))
    ck = Path(
        os.getenv("IQCD_DCS_CK", "outputs/results/grid4/dcs/weights/comp/41/best.pt")
    )
    valid(
        hashlib.sha256(source.read_text(encoding="utf-8").strip().encode()).hexdigest()
        == "5906cf7acd3c2b0a016975e0f8e8a0dba634b968658c2ef54d4e01be0e8e3036",
        source,
    )
    spec = importlib.util.spec_from_file_location("official_dcs", source)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    model = m.DCS_Net(num_classes=7)
    model.load_state_dict(tr.load(ck))
    return model.eval()


@torch.inference_mode()
def timing(a):
    b = module("37_benchmark_paper_models.py")
    info = pd.DataFrame(
        dict(
            method=[
                "mcnet",
                "satellite_cnn",
                "iqformer",
                "starnet",
                "stfgcn",
                "tldnn",
                "dcs_comp",
                "proposed",
            ],
            display_label=[
                "MCNet",
                "IQCNet",
                "IQFormer",
                "STARNet",
                "STF-GCN",
                "TLDNN",
                "DCS-Net",
                "IQCDNet",
            ],
        )
    )
    for k in ["network_cpu_median_ms", "end_to_end_cpu_median_ms"]:
        info[k] = np.nan
    codes = [
        "c3_mcnet",
        "c5_satellite_cnn",
        "c6_iqformer",
        "c7_starnet",
        "c8_stfgcn",
        "c9_tldnn",
        "dcs_comp",
        "proposed",
    ]
    records = rx.frames(a)
    from direct import measure

    measure(a, records)
    st = a.models[41][2]
    frames = []
    clock = time.perf_counter_ns
    for j, (_, raw, ix, ps) in enumerate(records[:3] + records):
        t = clock()
        z = a.rx.front(raw, ix, ps)
        iq = complex_to_iq(z).astype("f")
        t1 = clock()
        x0 = p._preprocess_iq(iq, "iq", "none")
        t2 = clock()
        x = p._preprocess_iq(iq, "iq", "zscore")
        t3 = clock()
        e = a.helper._standardize_evm(a.rx.vector(28, z, ix, ps), st)
        t4 = clock()
        if j >= 3:
            frames.append(
                dict(
                    frame_index=_,
                    common_ms=(t1 - t) / 1e6,
                    none_ms=(t2 - t1) / 1e6,
                    zscore_ms=(t3 - t2) / 1e6,
                    evm28_ms=(t4 - t3) / 1e6,
                )
            )
    times = pd.DataFrame(frames)
    p.save(a, "component_times", times)
    results = []
    for i, code in enumerate(codes):
        name = info.method[i]
        if name == "tldnn" and a.local and importlib.util.find_spec("einops") is None:
            print("Local fixture only: omit unavailable TLDNN timing")
            continue
        if (
            name == "stfgcn"
            and a.local
            and importlib.util.find_spec("torch_geometric") is None
        ):
            print("Local fixture only: omit unavailable STF-GCN timing")
            continue
        if name == "proposed":
            model = copy.deepcopy(a.models[41][0]).cpu().eval()
            rows = pd.read_csv(a.root / "main/iqcdnet_summary.csv")
            info.loc[i, ["mean_percent", "sample_sd_percent", "count"]] = [
                rows.accuracy.iloc[0],
                rows.seed_sd.iloc[0],
                len(a.seeds),
            ]
        elif name == "dcs_comp":
            if a.local:
                print("Local fixture only: omit unavailable DCS-Net timing")
                continue
            model = dcs()
        else:
            path = a.checkpoint_root.parent / name / "seed_41/best.pt"
            valid(path.is_file(), path)
            model = b._checkpoint_model(
                code, Path("."), None, None, None, checkpoint_overrides={code: path}
            )[0]
        fn = b._forward_callable(
            code,
            model,
            x0 if name == "tldnn" else x,
            None,
            e if name == "proposed" else None,
            torch.device("cpu"),
        )
        params = sum(v.numel() for v in model.parameters())
        macs = b._estimate_neural_macs(model, fn)
        ms = b._time_cpu(fn, 2 if a.smoke else 10, 3 if a.smoke else 50)
        neural = np.median(ms)
        total = (
            times.common_ms
            + (times.none_ms if name == "tldnn" else times.zscore_ms)
            + neural
        )
        if name == "proposed":
            total += times.evm28_ms
            valid(params == 93095 and macs == 96000640, (params, macs))

        info.loc[
            i,
            [
                "parameter_count",
                "params_k",
                "estimated_mmacs",
                "network_cpu_median_ms",
                "end_to_end_cpu_median_ms",
            ],
        ] = [params, params / 1000, macs / 1e6, neural, total.median()]
        results.extend(
            dict(method=name, repeat=j, inference_ms=t) for j, t in enumerate(ms)
        )
        print(
            name, params, macs, round(neural, 4), round(total.median(), 4), flush=True
        )
    p.save(a, "table_v", info)
    p.save(a, "network_times", pd.DataFrame(results))
