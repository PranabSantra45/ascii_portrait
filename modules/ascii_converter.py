"""High-resolution monochrome ASCII art converter with aspect-ratio correction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Dark-to-bright character ramp incorporating the requested character set
ASCII_RAMP = " .:-=+*&%$#@"

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
]


@dataclass
class AsciiFrame:
    """Rendered ASCII frame in both visual image and plain-text grid formats."""

    image_rgb: np.ndarray  # (H, W, 3) uint8
    text: str
    cols: int
    rows: int


def _resolve_font_path() -> Optional[str]:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def _load_monospace_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _resolve_font_path()
    if font_path is not None:
        return ImageFont.truetype(font_path, size=font_size)
    return ImageFont.load_default()


class AsciiConverter:
    """Converts grayscale eye frames into crisp white/grey ASCII images on pure black."""

    def __init__(
        self,
        ramp: str = ASCII_RAMP,
        target_render_width: int = 1600,
        black_cutoff: int = 12,
    ) -> None:
        self.ramp = ramp
        self.target_render_width = target_render_width
        self.black_cutoff = black_cutoff
        self._cache: Dict[int, Tuple[int, int, np.ndarray]] = {}

    def _get_glyph_bank(self, cols: int) -> Tuple[int, int, np.ndarray]:
        """Pre-rasterize ASCII glyphs at an optimal font size for the requested column count."""
        desired_cw = max(4, int(round(self.target_render_width / max(20, cols))))
        # Consolas advance width is ~0.55 * font_size
        font_size = max(7, min(32, int(round(desired_cw / 0.55))))
        if font_size in self._cache:
            return self._cache[font_size]

        font = _load_monospace_font(font_size)
        try:
            ascent, descent = font.getmetrics()
            raw_ch = ascent + descent
            cw = max(4, int(round(font.getlength("@"))))
        except AttributeError:
            bbox = font.getbbox("@")
            cw = max(4, bbox[2] - bbox[0])
            raw_ch = max(8, bbox[3] - bbox[1] + 2)

        ch = max(cw + 2, int(round(raw_ch * 0.88)))

        bank = np.zeros((len(self.ramp), ch, cw), dtype=np.float32)
        for idx, char in enumerate(self.ramp):
            if char == " ":
                continue
            tile = Image.new("L", (cw, ch), 0)
            draw = ImageDraw.Draw(tile)
            # Center horizontally and align cleanly vertically
            draw.text((0, 0), char, fill=255, font=font)
            arr = np.asarray(tile, dtype=np.float32) / 255.0
            bank[idx] = arr

        self._cache[font_size] = (cw, ch, bank)
        return cw, ch, bank

    def compute_grid_size(self, img_height: int, img_width: int, cols: int) -> Tuple[int, int, int, int]:
        """Compute aspect-ratio-corrected (cols, rows, cw, ch)."""
        cols = max(30, min(280, int(cols)))
        cw, ch, _ = self._get_glyph_bank(cols)
        cell_aspect = cw / float(ch)
        rows = max(12, int(round(cols * (img_height / float(max(1, img_width))) * cell_aspect)))
        return cols, rows, cw, ch

    def render(self, gray_image: np.ndarray, cols: int = 150) -> AsciiFrame:
        """Convert a grayscale image into an aspect-corrected white/grey ASCII image."""
        if gray_image.ndim == 3:
            gray_image = cv2.cvtColor(gray_image, cv2.COLOR_RGB2GRAY)

        h, w = gray_image.shape
        cols, rows, cw, ch = self.compute_grid_size(h, w, cols)
        _, _, glyph_bank = self._get_glyph_bank(cols)

        # Downsample cleanly with INTER_AREA to preserve fine eyelashes & iris tone
        sampled = cv2.resize(gray_image, (cols, rows), interpolation=cv2.INTER_AREA)

        # Pure black pixels remain space (' ') so background stays 100% #000000
        sampled_f = sampled.astype(np.float32)
        active = sampled_f > float(self.black_cutoff)

        num_chars = len(self.ramp)
        norm = np.clip((sampled_f - self.black_cutoff) / (255.0 - self.black_cutoff), 0.0, 1.0)
        char_indices = np.where(
            active,
            np.clip(1 + np.floor(norm * (num_chars - 1.0001)).astype(np.int32), 1, num_chars - 1),
            0,
        )

        # Monochrome white/grey brightness per character cell
        # Crisp contrast so sclera, catchlights, lashes, and skin tones read cleanly on pure black
        cell_luma = np.where(active, 28.0 + 227.0 * np.power(norm, 0.74), 0.0).astype(np.float32)

        tiles = glyph_bank[char_indices] * cell_luma[:, :, None, None]
        canvas_gray = tiles.transpose(0, 2, 1, 3).reshape(rows * ch, cols * cw)
        canvas_u8 = np.clip(canvas_gray, 0.0, 255.0).astype(np.uint8)
        canvas_rgb = np.repeat(canvas_u8[:, :, None], 3, axis=2)

        text_lines = ["".join(self.ramp[i] for i in row) for row in char_indices]
        return AsciiFrame(
            image_rgb=canvas_rgb,
            text="\n".join(text_lines),
            cols=cols,
            rows=rows,
        )
