from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
import numpy
import pandas
import torch
import yaml

from src.uncertainty.model import WindU6  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the Wind-U6 cloud runtime")
    parser.add_argument("--raw-data", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was required but PyTorch cannot see a CUDA device")

    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "package_root": str(ROOT),
    }
    if args.raw_data is not None:
        raw = args.raw_data.expanduser().resolve()
        report["raw_data"] = str(raw)
        report["raw_data_exists"] = raw.is_file()
        if not raw.is_file():
            raise FileNotFoundError(raw)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
