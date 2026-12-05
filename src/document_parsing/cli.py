import argparse
from pathlib import Path
from typing import Sequence

from .config import ParsingConfig
from .runner import run_parsing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse documents into normalized JSON."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/document_parsing.yaml"),
    )

    for name in ("dataset", "input_path", "output_dir"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = vars(build_parser().parse_args(argv))
    config_path = args.pop("config")
    config = ParsingConfig.load(config_path, args)
    summary = run_parsing(config)
    print(summary.to_dict(), flush=True)
