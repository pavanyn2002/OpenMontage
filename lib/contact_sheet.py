"""Labelled contact-sheet grids for picking stock shots by eye.

A contact sheet puts every candidate for one slot side by side, each tile
captioned with its index, source and title, so an agent (or a person) can
pick a shot from one image instead of opening a dozen files. Missing or
unreadable images become grey "no preview" tiles; the sheet is still
written.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

TILE_WIDTH = 640
IMAGE_HEIGHT = 360
LABEL_HEIGHT = 52
COLUMNS = 3
PADDING = 8
BACKGROUND = (24, 24, 24)
TILE_BACKGROUND = (48, 48, 48)
TEXT_COLOR = (235, 235, 235)
DIM_TEXT_COLOR = (170, 170, 170)
FONT_SIZE = 16
_FONT_CANDIDATES = ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")


@dataclass(frozen=True)
class SheetTile:
    """One cell: an image (or None for a placeholder) plus two caption lines."""

    image_path: Optional[Path]
    label: str
    caption: str = ""


def _load_font(size: int):
    from PIL import ImageFont

    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _fit_text(draw, text: str, font, max_width: int) -> str:
    """Trim ``text`` with an ellipsis until it fits ``max_width`` pixels."""
    if draw.textlength(text, font=font) <= max_width:
        return text
    while text and draw.textlength(text + "...", font=font) > max_width:
        text = text[:-1]
    return text + "..."


def _load_tile_image(path: Optional[Path], width: int, height: int):
    """Open and shrink an image to fit the tile; None when unreadable."""
    from PIL import Image

    if path is None or not Path(path).is_file():
        return None
    try:
        with Image.open(path) as img:
            img.draft("RGB", (width, height))  # cheap JPEG downscale on decode
            rgb = img.convert("RGB")
        rgb.thumbnail((width, height))
        return rgb
    except Exception:  # noqa: BLE001 - corrupt, unsupported or oversized file
        return None


def _draw_tile(sheet, draw, font, tile: SheetTile, x: int, y: int) -> None:
    draw.rectangle([x, y, x + TILE_WIDTH - 1, y + IMAGE_HEIGHT - 1], fill=TILE_BACKGROUND)
    image = _load_tile_image(tile.image_path, TILE_WIDTH, IMAGE_HEIGHT)
    if image is None:
        draw.text((x + 12, y + IMAGE_HEIGHT // 2 - 10), "no preview", fill=DIM_TEXT_COLOR, font=font)
    else:
        offset = ((TILE_WIDTH - image.width) // 2, (IMAGE_HEIGHT - image.height) // 2)
        sheet.paste(image, (x + offset[0], y + offset[1]))
    text_x = x + 6
    text_y = y + IMAGE_HEIGHT + 4
    max_text = TILE_WIDTH - 12
    draw.text((text_x, text_y), _fit_text(draw, tile.label, font, max_text),
              fill=TEXT_COLOR, font=font)
    if tile.caption:
        draw.text((text_x, text_y + FONT_SIZE + 6), _fit_text(draw, tile.caption, font, max_text),
                  fill=DIM_TEXT_COLOR, font=font)


def render_contact_sheet(
    tiles: Sequence[SheetTile], out_path: Path, *, columns: int = COLUMNS
) -> Path:
    """Write a JPEG grid of ``tiles`` to ``out_path`` and return it."""
    from PIL import Image, ImageDraw

    if not tiles:
        raise ValueError("render_contact_sheet needs at least one tile")
    columns = max(1, min(columns, len(tiles)))
    rows = (len(tiles) + columns - 1) // columns
    cell_h = IMAGE_HEIGHT + LABEL_HEIGHT
    width = PADDING + columns * (TILE_WIDTH + PADDING)
    height = PADDING + rows * (cell_h + PADDING)
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _load_font(FONT_SIZE)
    for i, tile in enumerate(tiles):
        row, col = divmod(i, columns)
        x = PADDING + col * (TILE_WIDTH + PADDING)
        y = PADDING + row * (cell_h + PADDING)
        _draw_tile(sheet, draw, font, tile, x, y)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=85)
    return out_path
