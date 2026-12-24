"""Face and eye landmark detection using MediaPipe FaceLandmarker with OpenCV fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps


# Ordered MediaPipe 478-landmark indices (outer corner -> inner corner)
# In frontal images, subject's RIGHT eye is on the viewer's LEFT;
# subject's LEFT eye is on the viewer's RIGHT.
RIGHT_EYE_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133]
RIGHT_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_IRIS = [468, 469, 470, 471, 472]

LEFT_EYE_UPPER = [263, 466, 388, 387, 386, 385, 384, 398, 362]
LEFT_EYE_LOWER = [263, 249, 390, 373, 374, 380, 381, 382, 362]
LEFT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LEFT_IRIS = [473, 474, 475, 476, 477]

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "face_landmarker.task"
)


@dataclass
class EyeLandmarks:
    """Pixel coordinates of one eye's contours and eyebrow."""

    upper_lid: np.ndarray  # (9, 2) outer -> inner
    lower_lid: np.ndarray  # (9, 2) outer -> inner
    eyebrow: np.ndarray    # (10, 2)
    iris_center: np.ndarray  # (2,)


@dataclass
class FaceDetectionResult:
    """Result of automatic or fallback face and eye detection."""

    detected: bool
    method: str  # "mediapipe", "opencv_haar", or "none"
    image_rgb: np.ndarray
    eye_region_bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2)
    face_bbox: Optional[Tuple[int, int, int, int]] = None
    viewer_left_eye: Optional[EyeLandmarks] = None
    viewer_right_eye: Optional[EyeLandmarks] = None
    all_landmarks: Optional[np.ndarray] = None
    message: str = ""


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Load an image file (JPG, JPEG, PNG, WEBP) with EXIF orientation applied."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            img = img.convert("RGB")
        return np.asarray(img, dtype=np.uint8)


class FaceEyeDetector:
    """Detects faces, eye contours, and eyebrows from photographs."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self._landmarker: Optional[mp.tasks.vision.FaceLandmarker] = None

    def _get_landmarker(self) -> Optional[mp.tasks.vision.FaceLandmarker]:
        if self._landmarker is not None:
            return self._landmarker
        if not self.model_path.exists():
            return None

        # Read model bytes so Windows paths with spaces never fail C++ file open.
        model_bytes = self.model_path.read_bytes()
        base_options = mp.tasks.BaseOptions(model_asset_buffer=model_bytes)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        return self._landmarker

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, image_rgb: np.ndarray) -> FaceDetectionResult:
        """Detect face and eye landmarks; fall back to OpenCV Haar cascades if needed."""
        mp_result = self._detect_mediapipe(image_rgb)
        if mp_result is not None:
            return mp_result

        haar_result = self._detect_opencv_haar(image_rgb)
        if haar_result is not None:
            return haar_result

        return FaceDetectionResult(
            detected=False,
            method="none",
            image_rgb=image_rgb,
            message="Automatic face/eye detection failed. Please use Manual Crop.",
        )

    def detect_in_crop(
        self, image_rgb: np.ndarray, crop_bbox: Tuple[int, int, int, int]
    ) -> FaceDetectionResult:
        """Try MediaPipe on a padded manual crop to recover landmarks for blinking."""
        h, w = image_rgb.shape[:2]
        x1, y1, x2, y2 = crop_bbox
        cw, ch = max(1, x2 - x1), max(1, y2 - y1)

        # Pad significantly downward/outward so FaceLandmarker can see facial proportions
        pad_x = int(cw * 0.45)
        pad_top = int(ch * 0.70)
        pad_bot = int(ch * 1.60)
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_top)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_bot)

        sub = image_rgb[py1:py2, px1:px2]
        res = self._detect_mediapipe(sub)
        if res is not None and res.all_landmarks is not None:
            offset = np.array([px1, py1], dtype=np.float32)
            shifted_all = res.all_landmarks + offset
            v_left = self._shift_eye(res.viewer_left_eye, offset)
            v_right = self._shift_eye(res.viewer_right_eye, offset)
            return FaceDetectionResult(
                detected=True,
                method="mediapipe_crop",
                image_rgb=image_rgb,
                eye_region_bbox=crop_bbox,
                viewer_left_eye=v_left,
                viewer_right_eye=v_right,
                all_landmarks=shifted_all,
                message="Landmarks recovered inside manual crop.",
            )

        # Synthetic fallback eye boxes from crop proportions so blink still works smoothly
        v_left, v_right = self._synthesize_eyes_from_crop(crop_bbox)
        return FaceDetectionResult(
            detected=True,
            method="manual",
            image_rgb=image_rgb,
            eye_region_bbox=crop_bbox,
            viewer_left_eye=v_left,
            viewer_right_eye=v_right,
            message="Using manual crop region (approximate eye geometry).",
        )

    def _detect_mediapipe(self, image_rgb: np.ndarray) -> Optional[FaceDetectionResult]:
        landmarker = self._get_landmarker()
        if landmarker is None:
            return None

        h, w = image_rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image_rgb))
        result = landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        viewer_left = EyeLandmarks(
            upper_lid=pts[RIGHT_EYE_UPPER].copy(),
            lower_lid=pts[RIGHT_EYE_LOWER].copy(),
            eyebrow=pts[RIGHT_EYEBROW].copy(),
            iris_center=pts[468].copy() if len(pts) > 468 else pts[RIGHT_EYE_UPPER].mean(axis=0),
        )
        viewer_right = EyeLandmarks(
            upper_lid=pts[LEFT_EYE_UPPER].copy(),
            lower_lid=pts[LEFT_EYE_LOWER].copy(),
            eyebrow=pts[LEFT_EYEBROW].copy(),
            iris_center=pts[473].copy() if len(pts) > 473 else pts[LEFT_EYE_UPPER].mean(axis=0),
        )

        # Compute tightly proportioned eye + eyebrow region bbox
        eye_bbox = self._compute_eye_region_bbox(viewer_left, viewer_right, w, h)
        fx1 = int(max(0, np.floor(pts[:, 0].min())))
        fy1 = int(max(0, np.floor(pts[:, 1].min())))
        fx2 = int(min(w, np.ceil(pts[:, 0].max())))
        fy2 = int(min(h, np.ceil(pts[:, 1].max())))

        return FaceDetectionResult(
            detected=True,
            method="mediapipe",
            image_rgb=image_rgb,
            eye_region_bbox=eye_bbox,
            face_bbox=(fx1, fy1, fx2, fy2),
            viewer_left_eye=viewer_left,
            viewer_right_eye=viewer_right,
            all_landmarks=pts,
            message="Detected 478 facial landmarks via MediaPipe Face Mesh.",
        )

    def _detect_opencv_haar(self, image_rgb: np.ndarray) -> Optional[FaceDetectionResult]:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        h, w = gray.shape

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None

        # Pick largest detected face
        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        upper_face = gray[fy : fy + int(fh * 0.6), fx : fx + fw]
        eyes = eye_cascade.detectMultiScale(upper_face, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))

        if len(eyes) >= 2:
            # Take two largest eyes sorted left-to-right
            eyes_sorted = sorted(
                sorted(eyes, key=lambda r: r[2] * r[3], reverse=True)[:2],
                key=lambda r: r[0],
            )
            e1, e2 = eyes_sorted[0], eyes_sorted[1]
            ex1 = fx + min(e1[0], e2[0])
            ex2 = fx + max(e1[0] + e1[2], e2[0] + e2[2])
            ey1 = fy + min(e1[1], e2[1])
            ey2 = fy + max(e1[1] + e1[3], e2[1] + e2[3])
            span_w = ex2 - ex1
            span_h = ey2 - ey1
            x1 = max(0, int(ex1 - span_w * 0.18))
            x2 = min(w, int(ex2 + span_w * 0.18))
            y1 = max(0, int(ey1 - span_h * 0.55))
            y2 = min(h, int(ey2 + span_h * 0.35))
        else:
            x1 = max(0, int(fx + fw * 0.10))
            x2 = min(w, int(fx + fw * 0.90))
            y1 = max(0, int(fy + fh * 0.18))
            y2 = min(h, int(fy + fh * 0.50))

        bbox = (x1, y1, x2, y2)
        v_left, v_right = self._synthesize_eyes_from_crop(bbox)
        return FaceDetectionResult(
            detected=True,
            method="opencv_haar",
            image_rgb=image_rgb,
            eye_region_bbox=bbox,
            face_bbox=(int(fx), int(fy), int(fx + fw), int(fy + fh)),
            viewer_left_eye=v_left,
            viewer_right_eye=v_right,
            message="Detected eye region via OpenCV Haar Cascade fallback.",
        )

    @staticmethod
    def _compute_eye_region_bbox(
        v_left: EyeLandmarks, v_right: EyeLandmarks, img_w: int, img_h: int
    ) -> Tuple[int, int, int, int]:
        key_pts = np.vstack(
            [
                v_left.upper_lid,
                v_left.lower_lid,
                v_left.eyebrow,
                v_right.upper_lid,
                v_right.lower_lid,
                v_right.eyebrow,
            ]
        )
        min_x, min_y = key_pts.min(axis=0)
        max_x, max_y = key_pts.max(axis=0)

        span_w = max(1.0, max_x - min_x)
        span_h = max(1.0, max_y - min_y)

        # Include subtle temple/cheek skin context without forehead/mouth
        x1 = int(max(0, np.floor(min_x - span_w * 0.14)))
        x2 = int(min(img_w, np.ceil(max_x + span_w * 0.14)))
        y1 = int(max(0, np.floor(min_y - span_h * 0.36)))
        y2 = int(min(img_h, np.ceil(max_y + span_h * 0.50)))
        return (x1, y1, x2, y2)

    @staticmethod
    def _shift_eye(eye: Optional[EyeLandmarks], offset: np.ndarray) -> Optional[EyeLandmarks]:
        if eye is None:
            return None
        return EyeLandmarks(
            upper_lid=eye.upper_lid + offset,
            lower_lid=eye.lower_lid + offset,
            eyebrow=eye.eyebrow + offset,
            iris_center=eye.iris_center + offset,
        )

    @staticmethod
    def _synthesize_eyes_from_crop(
        bbox: Tuple[int, int, int, int]
    ) -> Tuple[EyeLandmarks, EyeLandmarks]:
        """Build smooth proportional eye curves for a crop when exact landmarks are absent."""
        x1, y1, x2, y2 = bbox
        cw = max(20.0, float(x2 - x1))
        ch = max(10.0, float(y2 - y1))

        def make_eye(cx: float, cy: float, ew: float, eh: float) -> EyeLandmarks:
            ts = np.linspace(-1.0, 1.0, 9)
            xs = cx + ts * (ew * 0.5)
            arc = np.sqrt(np.clip(1.0 - ts**2, 0.0, 1.0))
            upper = np.column_stack([xs, cy - arc * (eh * 0.52)])
            lower = np.column_stack([xs, cy + arc * (eh * 0.42)])
            brow = np.column_stack([xs, cy - eh * 1.15 - arc * (eh * 0.25)])
            return EyeLandmarks(
                upper_lid=upper.astype(np.float32),
                lower_lid=lower.astype(np.float32),
                eyebrow=brow.astype(np.float32),
                iris_center=np.array([cx, cy], dtype=np.float32),
            )

        eye_y = y1 + ch * 0.56
        eye_w = cw * 0.24
        eye_h = ch * 0.22
        v_left = make_eye(x1 + cw * 0.28, eye_y, eye_w, eye_h)
        v_right = make_eye(x1 + cw * 0.72, eye_y, eye_w, eye_h)
        return v_left, v_right
