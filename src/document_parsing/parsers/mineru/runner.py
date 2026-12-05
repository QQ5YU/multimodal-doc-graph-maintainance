from __future__ import annotations

import subprocess
from pathlib import Path


class MineruParser:
    def __init__(self, command: str = "mineru", output_dir: Path = Path("artifacts/mineru")) -> None:
        self.command = command
        self.output_dir = output_dir

    def parse(self, input_path: Path) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                self.command,
                "parse",
                str(input_path),
                "-o",
                str(self.output_dir / f"{input_path.stem}.json"),
                "--tier",
                "flash",
                "--pages",
                "all",
                "--wait",
                "900",
            ],
            check=True,
        )
        content_lists = sorted(
            self._parsed_dir().rglob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not content_lists:
            raise FileNotFoundError(
                f"MinerU completed but produced no parse output in {self._parsed_dir()}"
            )
        return content_lists[0]

    def _parsed_dir(self) -> Path:
        # MinerU v4 stores parse results in its local doclib store.
        return Path.home() / ".mineru" / "doclib" / "parsed"
