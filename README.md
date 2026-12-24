# Realistic ASCII Eyes Animation

A Python computer-vision desktop application that transforms a real person's portrait photograph into an animated, high-resolution ASCII art representation of **only their eyes** with a realistic blinking cycle.

## Project Structure

```text
ascii_eyes/
    main.py                     # CustomTkinter desktop UI & live blink scheduler
    requirements.txt            # Python dependencies
    modules/
        face_detection.py       # MediaPipe FaceLandmarker (478 landmarks) + OpenCV Haar fallback
        eye_extraction.py       # Eye+brow ROI cropping, feathered black mask, contrast enhancement
        ascii_converter.py      # Vectorized aspect-corrected white/grey ASCII renderer
        blink_animation.py      # Landmark-driven eyelid occlusion & skin-warp blink engine
        image_export.py         # Centered PNG & neutral-grayscale looping GIF exporter
    assets/
        face_landmarker.task    # Official MediaPipe Face Landmarker model
    output/                     # Default folder for exported PNG and GIF files
```

## Setup & Execution

1. Install dependencies (Python 3.10–3.13):

```bash
cd ascii_eyes
pip install -r requirements.txt
```

2. Run the application:

```bash
python main.py
```

## Controls & Features

- **Upload Photograph**: Load `.jpg`, `.jpeg`, `.png`, or `.webp` portraits.
- **Manual Crop**: Click `Manual Crop` anytime (or drag directly on the preview if automatic detection fails) to select the eye region manually.
- **Generate ASCII Eyes**: Extracts only the eyes, eyelashes, eyebrows, and immediate surrounding skin onto a pure black canvas.
- **Start / Pause Animation**: Toggles the natural randomized blink cycle.
- **ASCII Density**: Adjust character resolution (`100` to `340` columns).
- **Animation Speed**: Adjust blink speed (`0.4x` to `2.2x`).
- **Export PNG / Export GIF**: Save centered high-resolution PNG stills or looping animated GIFs to `output/`.

## Notes & Limitations on Closed-Eye Reconstruction

- Since a single still photograph only shows the open eye, `blink_animation.py` synthesizes intermediate and closed-eye frames by warping the person's actual upper eyelid skin downward (~86% upper lid travel, ~14% lower lid rise) along MediaPipe's eye-contour landmarks while occluding the stationary iris/pupil and translating a tapered eyelash contour.
- If automatic landmark detection fails and the image is cropped manually without recoverable landmarks, the app falls back to proportional elliptical eye contours; for best anatomical accuracy, use clear, well-lit, near-frontal portraits.
