# ASCII Eyes

A Python computer-vision desktop application that transforms a real person's portrait photograph into an animated, high-resolution ASCII art representation of **only their eyes** with a realistic blinking cycle.

## Screenshots

Place screenshots in `docs/screenshots/` and update these paths when the images are available.

### Main interface

![ASCII Eyes main interface](docs/screenshots/main-interface.png)

### Generated ASCII eyes

![Generated blinking ASCII eyes](docs/screenshots/generated-eyes.png)

### Manual crop mode

![Manual eye-region crop](docs/screenshots/manual-crop.png)

Suggested captures include the empty window, uploaded portrait preview, generated blinking eyes, and the manual crop selection.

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

## Features

- **Portrait upload**: Load `.jpg`, `.jpeg`, `.png`, or `.webp` portraits.
- **Automatic eye detection**: Uses MediaPipe Face Landmarker with an OpenCV Haar fallback.
- **Manual crop**: Drag over both eyes and eyebrows when automatic detection needs help.
- **Eye-only extraction**: Keeps the eyes, eyebrows, eyelashes, and nearby skin on a pure black canvas.
- **High-resolution ASCII rendering**: Produces aspect-corrected grayscale ASCII artwork.
- **Adjustable density**: Change the output width from `100` to `340` columns.
- **Realistic blink synthesis**: Generates eyelid, iris-occlusion, skin-warp, and eyelash motion frames.
- **Natural blink timing**: Uses randomized intervals between blink cycles.
- **Adjustable speed**: Change playback from `0.4x` to `2.2x`.
- **Live preview**: View the centered animated result in the black viewport.
- **PNG export**: Save a high-resolution open-eye still frame.
- **GIF export**: Save a looping animated blink GIF to `output/`.
- **Dark cinematic UI**: CustomTkinter interface focused on the ASCII viewport.

## Workflow

1. Click **Upload Photograph** and select a clear, preferably near-frontal portrait.
2. Wait for automatic face and eye detection.
3. If detection fails, enable **Manual Crop** and drag a box over both eyes and eyebrows.
4. Click **Generate ASCII Eyes**.
5. Tune **ASCII Density** and **Animation Speed**.
6. Use **Start Animation** or **Pause Animation**.
7. Export the result with **Export PNG** or **Export GIF**.

## Controls

| Control | Description |
| --- | --- |
| **Upload Photograph** | Select a supported portrait image. |
| **Manual Crop** | Toggle drag-to-select mode for the eye region. |
| **Generate ASCII Eyes** | Extract and render the selected eye region. |
| **Start / Pause Animation** | Start or stop the blink cycle. |
| **ASCII Density** | Set output width from 100 to 340 columns. |
| **Animation Speed** | Set playback speed from 0.4x to 2.2x. |
| **Export PNG** | Export the current still frame. |
| **Export GIF** | Export the complete looping blink animation. |

## Notes & Limitations on Closed-Eye Reconstruction

- Since a single still photograph only shows the open eye, `blink_animation.py` synthesizes intermediate and closed-eye frames by warping the person's actual upper eyelid skin downward (~86% upper lid travel, ~14% lower lid rise) along MediaPipe's eye-contour landmarks while occluding the stationary iris/pupil and translating a tapered eyelash contour.
- If automatic landmark detection fails and the image is cropped manually without recoverable landmarks, the app falls back to proportional elliptical eye contours; for best anatomical accuracy, use clear, well-lit, near-frontal portraits.

## Best Results

- Use a well-lit portrait with both eyes visible.
- Near-frontal images produce the most accurate landmarks and blink motion.
- Side angles, sunglasses, heavy shadows, and occluded eyes can reduce detection quality.
- Manual crop can recover the region, but it cannot always recover accurate facial landmarks.

## License

No license has been specified yet. Add a license file before publishing this project for reuse.
