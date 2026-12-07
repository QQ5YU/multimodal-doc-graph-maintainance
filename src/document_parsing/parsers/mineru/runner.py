from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

_TIER = "flash" 


class MineruParser:
    def __init__(
        self,
        command: str = "mineru",
        output_dir: Path = Path("artifacts/mineru"),
        home: Path | None = None,
    ) -> None:
        self.command = command
        self.output_dir = output_dir
        self.home = (home or Path("~/.mineru")).expanduser()

    def parse(self, input_path: Path) -> Path:
        subprocess.run(
            [
                self.command,
                "parse",
                str(input_path),
                "--tier",
                _TIER,
                "--pages",
                "all"
            ],
            check=True,
        )

        sha256 = _sha256_file(input_path)
        source_dir = self._parsed_dir() / sha256[:2] / sha256 / _TIER
        candidates = sorted(
            source_dir.glob("*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(
                f"MinerU completed but produced no parse output in {source_dir}"
            )

        dest_dir = self.output_dir / input_path.stem
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "content_list.json"
        shutil.copyfile(candidates[0], dest)
        images = candidates[0].parent / "images"
        if images.is_dir():
            shutil.copytree(images, dest_dir / "images", dirs_exist_ok=True)
        return dest

    def _parsed_dir(self) -> Path:
        return self.home / "doclib" / "parsed"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()
