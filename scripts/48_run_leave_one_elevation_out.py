#!/usr/bin/env python
"""Train and test leave-one-elevation-out models in the default impaired channel."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    if "--controlled-awgn" in sys.argv:
        sys.argv.remove("--controlled-awgn")
        from src.experiments.elevation_fixed_snr import main
    else:
        from src.experiments.elevation_joint import main
    # Retain the compatibility flag while making the fixed-SNR evaluation default.
    if not any(arg == "--ymin" or arg.startswith("--ymin=") for arg in sys.argv):
        sys.argv.extend(["--ymin", "0"])
    main()
