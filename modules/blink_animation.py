"""Landmark-driven realistic eyelid blink animation engine."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from .ascii_converter import AsciiConverter, AsciiFrame
from .eye_extraction import ExtractedEyes
from .face_detection import EyeLandmarks


# Physiologically asymmetric blink curve: fast close, brief hold, smooth reopen
BLINK_CLOSURE_CURVE = [
    0.00,
    0.24,
    0.62,
    0.92,
    1.00,
    1.00,
    0.86,
    0.58,
    0.30,
    0.10,
    0.00,
]


@dataclass
class BlinkSequence:
    """Pre-rendered ASCII frames and timing metadata for smooth flicker-free playback."""

    frames: List[AsciiFrame]            # Indexed 0..N-1 matching BLINK_CLOSURE_CURVE
    gray_frames: List[np.ndarray]       # Corresponding grayscale eye frames
    frame_delay_ms: int = 45            # Base delay per blink step at 1.0x speed


def _sort_curve_lr(pts: np.ndarray) -> np.ndarray:
    order = np.argsort(pts[:, 0])
    return pts[order]


def _warp_single_eye(
    gray_img: np.ndarray,
    eye: EyeLandmarks,
    closure: float,
) -> np.ndarray:
    """Warp one eye realistically to closure t in [0, 1] using landmark contours."""
    if closure <= 1e-4:
        return gray_img

    h_img, w_img = gray_img.shape[:2]
    upper_pts = eye.upper_lid.astype(np.float32)
    lower_pts = eye.lower_lid.astype(np.float32)
    brow_pts = eye.eyebrow.astype(np.float32)

    # Identify outer/inner corners sorted left-to-right so eye tilt is small
    c1, c2 = upper_pts[0], upper_pts[-1]
    left_c, right_c = (c1, c2) if c1[0] <= c2[0] else (c2, c1)
    dx = float(right_c[0] - left_c[0])
    dy = float(right_c[1] - left_c[1])
    eye_width = max(12.0, float(np.hypot(dx, dy)))
    angle_deg = float(np.degrees(np.arctan2(dy, dx))) if eye_width > 1e-3 else 0.0

    all_eye_pts = np.vstack([upper_pts, lower_pts])
    eye_h = max(4.0, float(all_eye_pts[:, 1].max() - all_eye_pts[:, 1].min()))
    center = (float((left_c[0] + right_c[0]) * 0.5), float(all_eye_pts[:, 1].mean()))

    # Local ROI size generous enough for upper lid skin + lower lid + rotation
    pad_x = eye_width * 0.35
    pad_top = max(eye_h * 2.2, eye_width * 0.45)
    pad_bot = max(eye_h * 1.4, eye_width * 0.32)
    roi_w = int(np.ceil(eye_width + 2.0 * pad_x))
    roi_h = int(np.ceil(pad_top + pad_bot))

    if roi_w < 16 or roi_h < 16:
        return gray_img

    # Affine transform mapping global image -> horizontal eye-aligned ROI
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rot_mat[0, 2] += roi_w * 0.5 - center[0]
    rot_mat[1, 2] += pad_top - center[1]

    roi = cv2.warpAffine(
        gray_img,
        rot_mat,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    ).astype(np.float32)

    def to_roi(pts: np.ndarray) -> np.ndarray:
        ones = np.ones((len(pts), 1), dtype=np.float32)
        hom = np.hstack([pts, ones])
        return (rot_mat @ hom.T).T

    up_r = _sort_curve_lr(to_roi(upper_pts))
    lo_r = _sort_curve_lr(to_roi(lower_pts))
    br_r = _sort_curve_lr(to_roi(brow_pts))

    x_start = max(1, int(np.floor(min(up_r[0, 0], lo_r[0, 0]))))
    x_end = min(roi_w - 2, int(np.ceil(max(up_r[-1, 0], lo_r[-1, 0]))))
    if x_end <= x_start + 2:
        return gray_img

    xs = np.arange(roi_w, dtype=np.float32)
    y_up_raw = np.interp(xs, up_r[:, 0], up_r[:, 1])
    y_lo_raw = np.interp(xs, lo_r[:, 0], lo_r[:, 1])
    y_br_raw = np.interp(xs, br_r[:, 0], br_r[:, 1])

    # Smooth curves horizontally so landmark vertices never create kinks/notches
    smooth_k = max(5, int(eye_width * 0.22) | 1)
    y_up = cv2.GaussianBlur(y_up_raw[None, :], (smooth_k, 1), 0)[0]
    y_lo = cv2.GaussianBlur(y_lo_raw[None, :], (smooth_k, 1), 0)[0]
    y_br = cv2.GaussianBlur(y_br_raw[None, :], (smooth_k | 1, 1), 0)[0]

    # Horizontal taper envelope: 0 at outer/inner corners, 1 in middle
    span = max(1.0, float(x_end - x_start))
    s_norm = np.clip((xs - x_start) / span, 0.0, 1.0)
    corner_taper = np.maximum(0.0, np.sin(np.pi * s_norm)) ** 0.55

    # Taper gap smoothly to 0 at corners so inner/outer canthi never show a step seam
    gap = np.maximum(0.0, y_lo - y_up) * np.clip(corner_taper * 2.2, 0.0, 1.0)
    max_gap = max(3.0, float(gap[x_start : x_end + 1].max()))

    # Anchor above upper lid: smooth gentle arc safely below eyebrow (no dip/notch)
    ideal_top = y_up - max(12.0, max_gap * 1.45)
    brow_guard = y_br + max(6.0, max_gap * 0.35)
    y_top_raw = np.maximum(1.0, np.maximum(ideal_top, brow_guard))
    y_top_raw = np.minimum(y_top_raw, y_up - max(6.0, max_gap * 0.65))
    y_top_raw = np.maximum(1.0, y_top_raw)
    top_k = max(9, int(eye_width * 0.38) | 1)
    y_top = cv2.GaussianBlur(y_top_raw[None, :], (top_k, 1), 0)[0]
    y_top = np.minimum(y_top, y_up - max(5.0, max_gap * 0.50))
    y_top = np.maximum(1.0, y_top)

    y_bot = np.minimum(float(roi_h - 2), y_lo + max(8.0, max_gap * 0.85))

    # Realistic blink asymmetry: upper lid descends ~86%, lower lid rises ~14%
    y_up_t = y_up + 0.86 * closure * gap
    y_lo_t = y_lo - 0.14 * closure * gap

    # Clean upward-pointing open eyelashes only in the narrow strip right above y_up,
    # leaving the natural upper eyelid skin and crease intact with zero seams.
    skin_clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    roi_skin_clean = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, skin_clean_kernel)
    roi_skin_clean = cv2.GaussianBlur(roi_skin_clean, (5, 3), 0)
    yy_tmp = np.arange(roi_h, dtype=np.float32)[:, None]
    lash_zone = (yy_tmp <= y_up[None, :] + 1.0) & (yy_tmp >= y_up[None, :] - max(5.0, max_gap * 0.35))
    lash_zone_f = cv2.GaussianBlur(lash_zone.astype(np.float32), (7, 5), 0) * corner_taper[None, :]
    skin_blend = min(0.82, closure * 0.85) * lash_zone_f
    roi_for_upper = roi * (1.0 - skin_blend) + roi_skin_clean * skin_blend

    # Sample original upper-lid lash intensity so the person's actual lash darkness moves with the lid
    lash_darkness = np.zeros(roi_w, dtype=np.float32)
    for x in range(x_start, x_end + 1):
        yu = int(np.clip(round(y_up[x]), 2, roi_h - 3))
        yt = int(np.clip(round(y_top[x]), 1, yu - 1))
        skin_val = float(np.median(roi_for_upper[yt:yu, x])) if yu > yt else float(roi_for_upper[yu - 1, x])
        lash_val = float(np.min(roi[max(0, yu - 2) : min(roi_h, yu + 2), x]))
        lash_darkness[x] = np.clip((skin_val - lash_val) / max(30.0, skin_val), 0.18, 0.72)
    lash_darkness = cv2.GaussianBlur(lash_darkness[None, :], (11, 1), 0)[0]

    # Build inverse mapping coordinates (map_x, map_y)
    yy, xx = np.mgrid[0:roi_h, 0:roi_w].astype(np.float32)
    map_y = yy.copy()

    # Vectorized column-wise piecewise warp inside [x_start, x_end]
    valid_x = (xx >= x_start) & (xx <= x_end) & (gap[None, :] > 0.5)

    y_top_2d = y_top[None, :]
    y_up_2d = y_up[None, :]
    y_lo_2d = y_lo[None, :]
    y_bot_2d = y_bot[None, :]
    y_up_t_2d = y_up_t[None, :]
    y_lo_t_2d = y_lo_t[None, :]

    # 1. Descending upper eyelid skin: [y_top, y_up_t] <- [y_top, y_up - 2.0]
    upper_mask = valid_x & (yy >= y_top_2d) & (yy <= y_up_t_2d)
    u_den = np.maximum(1.0, y_up_t_2d - y_top_2d)
    u_param = np.clip((yy - y_top_2d) / u_den, 0.0, 1.0)
    src_upper_end = np.maximum(y_top_2d + 1.0, y_up_2d - 2.0)
    upper_src_y = y_top_2d + u_param * (src_upper_end - y_top_2d)
    map_y = np.where(upper_mask, upper_src_y, map_y)

    # 2. Rising lower eyelid skin: [y_lo_t, y_bot] <- [y_lo + 1.0, y_bot]
    lower_mask = valid_x & (yy >= y_lo_t_2d) & (yy <= y_bot_2d)
    l_den = np.maximum(1.0, y_bot_2d - y_lo_t_2d)
    l_param = np.clip((yy - y_lo_t_2d) / l_den, 0.0, 1.0)
    src_lower_start = np.minimum(y_bot_2d - 1.0, y_lo_2d + 1.0)
    lower_src_y = src_lower_start + l_param * (y_bot_2d - src_lower_start)
    map_y = np.where(lower_mask, lower_src_y, map_y)

    # Remap base ROI (preserving stationary iris/pupil) and clean upper-skin ROI, then composite
    xx_f32 = np.ascontiguousarray(xx, dtype=np.float32)
    map_y_f32 = np.ascontiguousarray(map_y, dtype=np.float32)
    warped_roi = cv2.remap(
        roi_for_upper, xx_f32, map_y_f32, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    edge_fade = np.clip(u_param / 0.18, 0.0, 1.0) * corner_taper[None, :] * upper_mask
    upper_alpha = cv2.GaussianBlur(edge_fade.astype(np.float32), (5, 5), 0)
    warped_base = cv2.remap(
        roi, xx_f32, map_y_f32, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    warped_roi = warped_base * (1.0 - upper_alpha) + warped_roi * upper_alpha

    # Natural anatomical shading along the descending upper-lid fold & eyelash curve
    lash_sigma = max(1.0, max_gap * 0.055)
    dist_to_lid = yy - y_up_t_2d

    # Soft spherical dome contour on the closed eyelid skin
    dome_shade = 1.0 + 0.06 * closure * np.sin(np.pi * u_param) * upper_mask
    warped_roi *= dome_shade

    # Crisp curved eyelash line moving along y_up_t (stronger in center, tapers at corners)
    lash_band = np.exp(-0.5 * (dist_to_lid / lash_sigma) ** 2)
    lash_strength = (0.30 + 0.62 * closure) * lash_darkness[None, :] * corner_taper[None, :]
    lash_atten = 1.0 - np.clip(lash_band * lash_strength * valid_x, 0.0, 0.72)
    warped_roi *= lash_atten

    # Subtle lid cast shadow just below the descending upper lid over the visible eyeball
    eye_open_mask = valid_x & (yy > y_up_t_2d) & (yy < y_lo_t_2d)
    shadow_depth = max(1.2, max_gap * 0.12)
    cast_shadow = np.exp(-np.maximum(0.0, dist_to_lid) / shadow_depth)
    warped_roi *= 1.0 - 0.25 * closure * cast_shadow * eye_open_mask

    # Soft blend mask inside ROI so outer ROI edges never show seams
    roi_alpha = np.zeros((roi_h, roi_w), dtype=np.float32)
    mx = max(6, int(pad_x * 0.35))
    my = max(6, int(min(pad_top, pad_bot) * 0.25))
    roi_alpha[my : roi_h - my, mx : roi_w - mx] = 1.0
    roi_alpha = cv2.GaussianBlur(roi_alpha, (0, 0), sigmaX=max(4.0, pad_x * 0.28))

    # Map warped ROI back into original image coordinates
    inv_rot = cv2.invertAffineTransform(rot_mat)
    warped_back = cv2.warpAffine(
        warped_roi,
        inv_rot,
        (w_img, h_img),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    alpha_back = cv2.warpAffine(
        roi_alpha,
        inv_rot,
        (w_img, h_img),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    out = gray_img.astype(np.float32) * (1.0 - alpha_back) + warped_back * alpha_back
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def generate_blink_frame_gray(extracted: ExtractedEyes, closure: float) -> np.ndarray:
    """Generate a single isolated grayscale eye frame at blink closure t in [0, 1]."""
    frame = extracted.raw_gray.copy()
    if closure > 1e-4:
        if extracted.viewer_left_eye is not None:
            frame = _warp_single_eye(frame, extracted.viewer_left_eye, closure)
        if extracted.viewer_right_eye is not None:
            frame = _warp_single_eye(frame, extracted.viewer_right_eye, closure)

    masked = np.clip(frame.astype(np.float32) * extracted.vignette_mask, 0.0, 255.0)
    return masked.astype(np.uint8)


def build_blink_sequence(
    extracted: ExtractedEyes,
    converter: AsciiConverter,
    cols: int = 150,
) -> BlinkSequence:
    """Pre-render all unique blink transition frames for smooth zero-flicker animation."""
    gray_frames: List[np.ndarray] = []
    ascii_frames: List[AsciiFrame] = []

    open_gray = generate_blink_frame_gray(extracted, 0.0)
    open_ascii = converter.render(open_gray, cols=cols)

    # Cache by closure value so identical states (e.g., 0.0 and 1.0) reuse exact frames
    cached_gray: dict[float, np.ndarray] = {0.0: open_gray}
    cached_ascii: dict[float, AsciiFrame] = {0.0: open_ascii}

    for closure in BLINK_CLOSURE_CURVE:
        if closure not in cached_ascii:
            g = generate_blink_frame_gray(extracted, closure)
            a = converter.render(g, cols=cols)
            cached_gray[closure] = g
            cached_ascii[closure] = a
        gray_frames.append(cached_gray[closure])
        ascii_frames.append(cached_ascii[closure])

    return BlinkSequence(frames=ascii_frames, gray_frames=gray_frames, frame_delay_ms=42)


def sample_natural_blink_interval_ms(speed: float = 1.0) -> int:
    """Return a randomized natural inter-blink pause in milliseconds."""
    base_sec = random.uniform(2.1, 4.6)
    # Occasional natural double-blink pause (short 280ms gap)
    if random.random() < 0.14:
        base_sec = random.uniform(0.24, 0.42)
    return max(120, int(round((base_sec * 1000.0) / max(0.25, speed))))
