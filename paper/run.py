"""Reproduce the IQCDNet experiments from the repository root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile
import shutil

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


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs():
    for name, expected in json.loads(
        (PAPER / "data_manifest.json").read_text()
    ).items():
        if not Path(name).is_file() or sha(name) != expected:
            raise ValueError(
                f"Install iqcdnet-data.tar before training. Missing or changed file: {name}"
            )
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


def install(file):
    # Only copy the expected names from a verified archive. Never overwrite a run.
    path = Path(file).resolve()

    def put(src, dest):
        dest = Path(dest)
        if dest.exists():
            incoming = hashlib.sha256()
            for block in iter(lambda: src.read(1048576), b""):
                incoming.update(block)
            if incoming.hexdigest() != sha(dest):
                raise FileExistsError(dest)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as out:
            shutil.copyfileobj(src, out)

    if path.suffix == ".tar":
        if (
            sha(path)
            != "2ded9c5121d3410d54cb8cfdf167d3c19bffb18cc936b53cfa3cdb1300607d83"
        ):
            raise ValueError("Unexpected dataset archive digest")
        with tarfile.open(path, "r:") as archive:
            for dest, checksum in json.loads(
                (PAPER / "data_manifest.json").read_text()
            ).items():
                with archive.extractfile(dest) as src:
                    put(src, dest)
                if sha(dest) != checksum:
                    raise ValueError(dest)
    else:
        if (
            sha(path)
            != "9a18ab091b01f5419eeac6601ff988acb172aae5ceba61ab0c3466ed4d6cf881"
        ):
            raise ValueError("Unexpected weight archive digest")
        with zipfile.ZipFile(path) as archive:
            for grid, directory in [(3, "grid3"), (4, "default")]:
                for seed in (41, 73, 107, 149, 211):
                    for name in ["best.pt", "finished.json"]:
                        with archive.open(f"weights/grid{grid}/{seed}/{name}") as src:
                            put(
                                src,
                                ROOT
                                / "outputs/results/grid4"
                                / directory
                                / "weights"
                                / str(seed)
                                / name,
                            )
    print("Verified and installed", path.name)


def call(*cmd):
    subprocess.run([sys.executable, "-B", *map(str, cmd)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["install", "smoke", "replay", "all", "theory", *STAGES]
    )
    parser.add_argument("files", nargs="*")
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
    if stage == "install":
        if not args.files:
            parser.error("Supply the data archive and/or weights archive")
        for f in args.files:
            install(f)
        return
    if args.files:
        parser.error("Only install takes filenames")
    if stage == "all":
        if args.device != "cuda":
            parser.error("Full training includes CUDA-only fine-SNR evaluation")
        if not Path("external/DCS-Net/models/model.py").is_file():
            parser.error("Install DCS-Net as documented first")
        if any((ROOT / "outputs/results/grid4").glob("*/weights/*/finished.json")):
            parser.error(
                "For a fresh fit use a new checkout without installed weights. Individual stages can resume."
            )
        verify_inputs()
        for s in ["theory", *STAGES]:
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
    if stage in ("replay", "report"):
        from reporting import publish

        publish(stage == "replay")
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
