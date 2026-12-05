from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

TYPE_COLORS: dict[str, str] = {
    "paragraph": "#1f77b4",      # blue
    "table": "#2ca02c",          # green
    "image": "#d62728",          # red
    "sentence": "#17becf",       # cyan
    "row": "#98df8a",            # light green
    "visual_object": "#e377c2",  # magenta
}

DEFAULT_COLOR = "#ff7f0e"


def _draw_box_with_label(
    draw: ImageDraw.ImageDraw,
    bbox: list[float] | tuple[float, float, float, float],
    color: str,
    label: str,
    width: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    x1, y1, x2, y2 = [float(v) for v in bbox]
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
    page: dict[str, Any],
    output_path: Path,
    repo_root: Path,
    show_fine: bool = True,
) -> bool:
    image_path_str = page.get("image_path")
    if not image_path_str:
        return False

    image_path = Path(image_path_str)
    if not image_path.is_absolute():
        image_path = repo_root / image_path
    if not image_path.exists():
        print(f"[skip] image not found: {image_path}")
        return False

    with Image.open(image_path) as img:
        canvas = img.convert("RGB")

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for comp in page.get("components", []):
        comp_type = comp.get("type", "unknown")
        comp_bbox = comp.get("bbox")
        if comp_bbox and len(comp_bbox) == 4:
            color = TYPE_COLORS.get(comp_type, DEFAULT_COLOR)
            comp_id = comp.get("component_id") or ""
            short_id = comp_id.split("_")[-1] if comp_id else ""
            label = f"{comp_type} ({short_id})" if short_id else comp_type
            _draw_box_with_label(draw, comp_bbox, color, label, width=4, font=font)

        if not show_fine:
            continue

        for child in comp.get("children", []):
            child_type = child.get("type", "unknown")
            child_bbox = child.get("bbox")
            if child_bbox and len(child_bbox) == 4:
                child_color = TYPE_COLORS.get(child_type, DEFAULT_COLOR)
                child_id = child.get("component_id") or ""
                short_cid = child_id.split("_")[-1] if child_id else ""
                child_label = f"{child_type} ({short_cid})" if short_cid else child_type
                _draw_box_with_label(
                    draw, child_bbox, child_color, child_label, width=2, font=font
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return True


def main() -> None:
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
        data = json.loads(json_file.read_text(encoding="utf-8"))
        for page in data.get("pages", []):
            if args.limit is not None and rendered >= args.limit:
                print(f"[done] rendered {rendered} pages to {args.output_dir}")
                return
            page_id = page.get("page_id") or json_file.stem
            out_file = args.output_dir / f"{page_id}.png"
            if render_page(
                page, out_file, repo_root=args.repo_root, show_fine=not args.coarse_only
            ):
                rendered += 1

    print(f"[done] rendered {rendered} pages to {args.output_dir}")


if __name__ == "__main__":
    main()
