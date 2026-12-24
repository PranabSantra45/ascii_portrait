"""PNG and animated GIF export utilities for ASCII eyes."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from .blink_animation import BlinkSequence


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _center_on_black_canvas(image_rgb: np.ndarray, pad_ratio: float = 0.14) -> Image.Image:
    """Center the ASCII eye render on a pure black background with cinematic margins."""
    h, w = image_rgb.shape[:2]
    pad_x = max(24, int(round(w * pad_ratio)))
    pad_y = max(36, int(round(max(w * 0.18, h * 0.28))))
    canvas = Image.new("RGB", (w + 2 * pad_x, h + 2 * pad_y), (0, 0, 0))
    canvas.paste(Image.fromarray(image_rgb), (pad_x, pad_y))
    return canvas


def _to_grayscale_palette_image(rgb_img: Image.Image) -> Image.Image:
    """Convert an RGB monochrome image to an exact 256-level grayscale palette image."""
    gray = rgb_img.convert("L")
    paletted = gray.convert("P")
    # Force exact neutral grayscale palette so GIF never introduces color tinting
    palette: List[int] = []
    for i in range(256):
        palette.extend([i, i, i])
    paletted.putpalette(palette)
    return paletted


def default_export_path(extension: str, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Generate a timestamped output file path inside output/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ext = extension.lstrip(".").lower()
    return output_dir / f"ascii_eyes_{stamp}.{ext}"


def export_ascii_png(image_rgb: np.ndarray, output_path: str | Path) -> Path:
    """Save a high-resolution centered ASCII eyes PNG on pure black background."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas = _center_on_black_canvas(image_rgb)
    canvas.save(out, format="PNG", optimize=True)
    return out


def export_blink_gif(
    sequence: BlinkSequence,
    output_path: str | Path,
    speed: float = 1.0,
) -> Path:
    """Export a smooth looping blink animation GIF with natural randomized-feel cadence."""
    if not sequence.frames:
        raise ValueError("BlinkSequence contains no frames to export.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    speed = max(0.25, float(speed))
    step_ms = max(25, int(round(sequence.frame_delay_ms / speed)))
    closed_hold_ms = max(40, int(round(75 / speed)))
    open_pause_1_ms = max(400, int(round(1900 / speed)))
    open_pause_2_ms = max(600, int(round(2700 / speed)))

    # Pre-convert unique frames to neutral grayscale-palette PIL images
    pil_frames = [
        _to_grayscale_palette_image(_center_on_black_canvas(f.image_rgb))
        for f in sequence.frames
    ]

    # Build two natural blinks in one seamless loop so cadence feels organic, not robotic:
    # Open hold -> Blink 1 -> Longer open hold -> Blink 2
    gif_frames: List[Image.Image] = []
    durations: List[int] = []

    def append_blink(initial_open_ms: int) -> None:
        # Frame 0 is open state
        gif_frames.append(pil_frames[0])
        durations.append(initial_open_ms)
        # Transition frames 1..-2 (closing -> closed hold -> opening)
        for idx in range(1, len(pil_frames) - 1):
            gif_frames.append(pil_frames[idx])
            # Slightly longer hold at peak closure (indices 4, 5)
            is_peak = idx in (4, 5)
            durations.append(closed_hold_ms if is_peak else step_ms)

    append_blink(open_pause_1_ms)
    append_blink(open_pause_2_ms)

    gif_frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out
