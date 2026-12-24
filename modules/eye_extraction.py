"""Eye region extraction, cinematic masking, and contrast enhancement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .face_detection import EyeLandmarks, FaceDetectionResult


@dataclass
class ExtractedEyes:
    """Isolated eye-region data ready for blink warping and ASCII conversion."""

    cropped_rgb: np.ndarray          # (H, W, 3) uint8, working resolution
    base_gray: np.ndarray            # (H, W) uint8, enhanced & masked on pure black
    raw_gray: np.ndarray             # (H, W) uint8, unmasked enhanced gray (used during blink warp)
    vignette_mask: np.ndarray        # (H, W) float32 in [0, 1]
    viewer_left_eye: Optional[EyeLandmarks]
    viewer_right_eye: Optional[EyeLandmarks]
    method: str
    crop_bbox: Tuple[int, int, int, int]


def _shift_and_scale_eye(
    eye: Optional[EyeLandmarks],
    x_offset: float,
    y_offset: float,
    scale_x: float,
    scale_y: float,
) -> Optional[EyeLandmarks]:
    if eye is None:
        return None

    def tx(arr: np.ndarray) -> np.ndarray:
        out = arr.copy().astype(np.float32)
        out[..., 0] = (out[..., 0] - x_offset) * scale_x
        out[..., 1] = (out[..., 1] - y_offset) * scale_y
        return out

    return EyeLandmarks(
        upper_lid=tx(eye.upper_lid),
        lower_lid=tx(eye.lower_lid),
        eyebrow=tx(eye.eyebrow),
        iris_center=tx(eye.iris_center),
    )


def enhance_eye_luminance(rgb_crop: np.ndarray) -> np.ndarray:
    """Convert RGB crop to contrast-balanced grayscale preserving eye & skin details."""
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)

    # Local contrast enhancement balances side-lit faces and reveals iris & lash detail
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    clahe_gray = clahe.apply(gray)
    blended = cv2.addWeighted(gray, 0.50, clahe_gray, 0.50, 0.0)

    # Gentle percentile stretch so highlights (sclera/catchlight) and darks (pupil/lashes) pop
    p_low, p_high = np.percentile(blended, (1.5, 99.0))
    if p_high > p_low + 10.0:
        stretched = np.clip((blended.astype(np.float32) - p_low) * (255.0 / (p_high - p_low)), 0.0, 255.0).astype(np.uint8)
    else:
        stretched = blended

    # Subtle unsharp mask for crisp eyelashes and catchlights
    blur = cv2.GaussianBlur(stretched, (0, 0), sigmaX=1.1)
    sharpened = cv2.addWeighted(stretched, 1.30, blur, -0.30, 0.0)

    norm = np.clip(sharpened.astype(np.float32) / 255.0, 0.0, 1.0)
    norm = np.power(norm, 0.94)
    return np.clip(norm * 255.0, 0, 255).astype(np.uint8)


def build_eye_vignette_mask(
    height: int,
    width: int,
    viewer_left_eye: Optional[EyeLandmarks],
    viewer_right_eye: Optional[EyeLandmarks],
    use_landmark_mask: bool = True,
) -> np.ndarray:
    """Build a soft feather mask isolating eyes, eyebrows, and immediate skin on black."""
    mask = np.zeros((height, width), dtype=np.float32)

    if use_landmark_mask and viewer_left_eye is not None and viewer_right_eye is not None:
        # Compute per-eye + eyebrow envelope centers and radii
        for eye in (viewer_left_eye, viewer_right_eye):
            pts = np.vstack([eye.upper_lid, eye.lower_lid, eye.eyebrow])
            min_x, min_y = pts.min(axis=0)
            max_x, max_y = pts.max(axis=0)
            cx = (min_x + max_x) * 0.5
            cy = (min_y + max_y) * 0.52
            rx = max(20.0, (max_x - min_x) * 0.72)
            ry = max(16.0, (max_y - min_y) * 0.80)

            # Eye-tilt angle
            outer = eye.upper_lid[0]
            inner = eye.upper_lid[-1]
            dx = inner[0] - outer[0]
            dy = inner[1] - outer[1]
            angle = float(np.degrees(np.arctan2(dy, dx))) if abs(dx) > 1e-3 else 0.0

            temp = np.zeros((height, width), dtype=np.float32)
            cv2.ellipse(
                temp,
                (int(round(cx)), int(round(cy))),
                (int(round(rx)), int(round(ry))),
                angle,
                0,
                360,
                1.0,
                -1,
            )
            mask = np.maximum(mask, temp)

        # Soft bridge across the upper nose / glabella connecting both eyes smoothly
        left_inner = viewer_left_eye.upper_lid[-1]
        right_inner = viewer_right_eye.upper_lid[-1]
        mid_x = int(round((left_inner[0] + right_inner[0]) * 0.5))
        mid_y = int(round((left_inner[1] + right_inner[1]) * 0.42))
        bridge_rx = max(18, int(round(abs(right_inner[0] - left_inner[0]) * 1.15)))
        bridge_ry = max(20, int(round(height * 0.38)))
        bridge = np.zeros((height, width), dtype=np.float32)
        cv2.ellipse(bridge, (mid_x, mid_y), (bridge_rx, bridge_ry), 0.0, 0, 360, 0.96, -1)
        mask = np.maximum(mask, bridge)

        sigma = max(12.0, min(width, height) * 0.11)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma * 0.9)
    else:
        # Smooth super-elliptical vignette for manual crops without exact landmarks
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        nx = (xx - width * 0.5) / max(1.0, width * 0.48)
        ny = (yy - height * 0.5) / max(1.0, height * 0.46)
        dist = np.power(np.abs(nx), 2.4) + np.power(np.abs(ny), 2.4)
        mask = np.clip(1.0 - np.clip((dist - 0.55) / 0.50, 0.0, 1.0), 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(8.0, width * 0.04))

    # Clamp outer border strictly to 0 so edges never leak grey pixels
    border_fade_x = np.ones(width, dtype=np.float32)
    border_fade_y = np.ones(height, dtype=np.float32)
    fx = max(4, int(width * 0.05))
    fy = max(4, int(height * 0.06))
    border_fade_x[:fx] = np.linspace(0.0, 1.0, fx)
    border_fade_x[-fx:] = np.linspace(1.0, 0.0, fx)
    border_fade_y[:fy] = np.linspace(0.0, 1.0, fy)
    border_fade_y[-fy:] = np.linspace(1.0, 0.0, fy)
    mask *= border_fade_y[:, None] * border_fade_x[None, :]

    return np.clip(mask, 0.0, 1.0)


def extract_eye_region(
    detection: FaceDetectionResult,
    target_width: int = 960,
) -> ExtractedEyes:
    """Crop the eye region, normalize working scale, and apply cinematic isolation."""
    if detection.eye_region_bbox is None:
        raise ValueError("Cannot extract eyes without a valid eye_region_bbox.")

    img_h, img_w = detection.image_rgb.shape[:2]
    x1, y1, x2, y2 = detection.eye_region_bbox
    x1 = max(0, min(img_w - 2, int(x1)))
    y1 = max(0, min(img_h - 2, int(y1)))
    x2 = max(x1 + 2, min(img_w, int(x2)))
    y2 = max(y1 + 2, min(img_h, int(y2)))

    crop_rgb = detection.image_rgb[y1:y2, x1:x2]
    ch, cw = crop_rgb.shape[:2]

    # Normalize working resolution so landmark warping & ASCII sampling are consistent
    scale = target_width / float(cw)
    new_w = max(160, int(round(cw * scale)))
    new_h = max(80, int(round(ch * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized_rgb = cv2.resize(crop_rgb, (new_w, new_h), interpolation=interp)

    scale_x = new_w / float(cw)
    scale_y = new_h / float(ch)
    v_left = _shift_and_scale_eye(detection.viewer_left_eye, x1, y1, scale_x, scale_y)
    v_right = _shift_and_scale_eye(detection.viewer_right_eye, x1, y1, scale_x, scale_y)

    raw_gray = enhance_eye_luminance(resized_rgb)
    use_lm_mask = detection.method in ("mediapipe", "mediapipe_crop")
    vignette = build_eye_vignette_mask(new_h, new_w, v_left, v_right, use_landmark_mask=use_lm_mask)
    base_gray = np.clip(raw_gray.astype(np.float32) * vignette, 0, 255).astype(np.uint8)

    return ExtractedEyes(
        cropped_rgb=resized_rgb,
        base_gray=base_gray,
        raw_gray=raw_gray,
        vignette_mask=vignette,
        viewer_left_eye=v_left,
        viewer_right_eye=v_right,
        method=detection.method,
        crop_bbox=(x1, y1, x2, y2),
    )
