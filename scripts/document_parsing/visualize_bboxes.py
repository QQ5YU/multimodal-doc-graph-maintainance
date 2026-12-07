from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from document_parsing.models import ParsedDocument, ParsedPage

logger = logging.getLogger(__name__)

TYPE_COLORS: dict[str, str] = {
    "paragraph": "#1f77b4",
    "table": "#2ca02c",
    "image": "#d62728",
    "sentence": "#17becf",
    "row": "#98df8a",
    "visual_object": "#e377c2",
}

DEFAULT_COLOR = "#ff7f0e"


def _draw_box_with_label(
    draw: ImageDraw.ImageDraw,
    bbox: tuple[float, float, float, float],
    color: str,
    label: str,
    width: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    text_bbox = draw.textbbox((x1, y1), label, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    pad = 2
    bg_y1 = max(0.0, y1 - text_h - pad * 2)
    bg_y2 = bg_y1 + text_h + pad * 2
    draw.rectangle([x1, bg_y1, x1 + text_w + pad * 2, bg_y2], fill=color)
    draw.text((x1 + pad, bg_y1 + pad), label, fill="white", font=font)


def render_page(
    page: ParsedPage,
    output_path: Path,
    repo_root: Path,
    show_fine: bool = True,
) -> bool:
    if not page.image_path:
        return False

    image_path = Path(page.image_path)
    if not image_path.is_absolute():
        image_path = repo_root / image_path
    if not image_path.exists():
        logger.warning("[skip] image not found: %s", image_path)
        return False

    with Image.open(image_path) as img:
        canvas = img.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for comp in page.components:
        if comp.bbox:
            color = TYPE_COLORS.get(comp.type, DEFAULT_COLOR)
            short_id = comp.component_id.split("_")[-1] if comp.component_id else ""
            label = f"{comp.type} ({short_id})" if short_id else comp.type
            _draw_box_with_label(draw, comp.bbox, color, label, width=4, font=font)

        if not show_fine:
            continue

        for child in comp.children:
            if child.bbox:
                child_color = TYPE_COLORS.get(child.type, DEFAULT_COLOR)
                short_cid = (
                    child.component_id.split("_")[-1] if child.component_id else ""
                )
                child_label = f"{child.type} ({short_cid})" if short_cid else child.type
                _draw_box_with_label(
                    draw, child.bbox, child_color, child_label, width=2, font=font
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return True


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(
        description="Draw coarse and fine component bboxes back onto page images."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to a parsed document JSON file or a directory of JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory to write annotated images.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root used to resolve relative image_path values.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of pages to render.",
    )
    parser.add_argument(
        "--coarse-only",
        action="store_true",
        help="Only draw coarse component bboxes (skip fine children).",
    )
    args = parser.parse_args()

    json_files = (
        sorted(args.input.glob("*.json")) if args.input.is_dir() else [args.input]
    )

    rendered = 0
    for json_file in json_files:
        document = ParsedDocument.from_dict(
            json.loads(json_file.read_text(encoding="utf-8"))
        )
        for page in document.pages:
            if args.limit is not None and rendered >= args.limit:
                logger.info("[done] rendered %s pages to %s", rendered, args.output_dir)
                return
            page_id = page.page_id
            if page_id in (".", "..") or "/" in page_id or "\\" in page_id:
                logger.warning("[skip] unsafe page_id: %s", page_id)
                continue
            out_file = args.output_dir / f"{page_id}.png"
            if render_page(
                page, out_file, repo_root=args.repo_root, show_fine=not args.coarse_only
            ):
                rendered += 1

    logger.info("[done] rendered %s pages to %s", rendered, args.output_dir)


if __name__ == "__main__":
    main()
