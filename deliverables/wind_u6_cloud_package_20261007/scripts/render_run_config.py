from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a run-specific Wind-U6 config")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.base.read_text(encoding="utf-8"))
    config["data"]["input_dir"] = str(args.data_dir.resolve())
    config["data"]["run_dir"] = str(args.model_dir.resolve())
    rendered = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        if args.output.read_text(encoding="utf-8") != rendered:
            raise FileExistsError(f"Existing run config differs: {args.output}")
        return
    args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
