"""Reproduce the IQCDNet experiments from the repository root."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
]:
    os.environ[name] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(ROOT), str(PAPER), os.environ.get("PYTHONPATH", "")]
)
sys.path.insert(0, str(ROOT))
STAGES = [
    "grid3",
    "screen",
    "default",
    "main",
    "holdout",
    "features",
    "phase",
    "frontends",
    "carrier",
    "ablation",
    "iq_only",
    "length",
    "fine",
    "spacing",
    "independent",
    "fir",
    "confirm",
    "fir_cpu",
    "channel",
    "elevation",
    "baselines",
    "dcs",
    "timing",
    "report",
]


def verify_dependencies():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-enabled PyTorch installation is required for all stages together."
        )
    from types import SimpleNamespace
    from dcs_adapter import get_dcs

    get_dcs(SimpleNamespace(official=ROOT / "external/DCS-Net/models/model.py"))
    import torch_geometric, einops

    print(
        "Verified inputs and dependencies",
        torch.__version__,
        torch_geometric.__version__,
        einops.__version__,
    )


def call(*cmd):
    subprocess.run([sys.executable, "-B", *map(str, cmd)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["generate", "smoke", "all", "theory", *STAGES]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=1, help="Simultaneous seed fits")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep data integrity checks enabled.")
    if min(args.jobs, args.workers) < 1:
        parser.error("Positive worker counts required")
    if Path.cwd().resolve() != ROOT:
        parser.error("Start in the repository root")
    os.environ["IQCD_WORKERS"] = str(args.workers)
    stage = args.stage
    if stage == "generate":
        from simulate import generate

        generate()
        return
    if stage == "all":
        if args.device != "cuda":
            parser.error("Full training includes CUDA-only fine-SNR evaluation")
        if not Path("external/DCS-Net/models/model.py").is_file():
            parser.error("Install DCS-Net as documented first")
        if any((ROOT / "outputs/results/grid4").glob("*/weights/*/finished.json")):
            parser.error(
                "For a fresh fit use a new checkout without existing weights. Individual stages can resume."
            )
        verify_dependencies()
        for s in ["generate", "theory", *STAGES]:
            call(
                "paper/run.py",
                s,
                "--device",
                args.device,
                "--workers",
                args.workers,
                "--jobs",
                args.jobs,
            )
        return
    if stage == "theory":
        call("scripts/27_validate_leo_orbit_geometry.py")
        call(
            "scripts/28_validate_fresnel_margin_theory.py",
            "--waveform-validation",
            "--output-dir",
            "outputs/results/grid4/fresnel",
        )
        return
    if stage == "report":
        from reporting import publish

        publish()
        return
    if stage == "fine":
        if args.device != "cuda":
            parser.error("Fine-SNR stage needs --device cuda")
        for script in ["generate", "front", "cd", "predict", "check"]:
            call(PAPER / "fine" / (script + ".py"))
        return
    if stage == "baselines":
        call(
            "scripts/15_run_dcft_seeds.py",
            "--protocols",
            "B",
            "--methods",
            "mcnet",
            "satellite_cnn",
            "iqformer",
            "starnet",
            "stfgcn",
            "tldnn",
            "--seeds",
            41,
            73,
            107,
            149,
            211,
            "--stages",
            "train",
            "eval",
            "--device",
            args.device,
        )
        return
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if stage == "features":
        from prepare import features

        features(args.device)
    elif stage == "carrier":
        from src.experiments.carrier_representation import build_features, paths

        build_features(paths(), workers=args.workers)
        call(
            "scripts/49_plot_same_frame_constellation.py",
            "--frame-index",
            "27409",
            "--output",
            "outputs/results/grid4/report/fig8.pdf",
        )
    else:
        from pipeline import run

        run(stage, args.device, args.workers, args.jobs)


if __name__ == "__main__":
    main()
