"""Realistic ASCII Eyes Animation - Desktop Application."""

from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional, Tuple

import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from modules.ascii_converter import AsciiConverter
from modules.blink_animation import (
    BlinkSequence,
    build_blink_sequence,
    sample_natural_blink_interval_ms,
)
from modules.eye_extraction import ExtractedEyes, extract_eye_region
from modules.face_detection import FaceDetectionResult, FaceEyeDetector, load_image_rgb
from modules.image_export import (
    DEFAULT_OUTPUT_DIR,
    default_export_path,
    export_ascii_png,
    export_blink_gif,
)


APP_TITLE = "ASCII Eyes — Realistic Blink Portrait"
SUPPORTED_FILETYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.webp"),
    ("JPEG", "*.jpg *.jpeg"),
    ("PNG", "*.png"),
    ("WEBP", "*.webp"),
    ("All files", "*.*"),
]


class AsciiEyesApp(ctk.CTk):
    """Minimalist cinematic GUI for converting portrait eyes into blinking ASCII art."""

    def __init__(self) -> None:
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title(APP_TITLE)
        self.geometry("1320x820")
        self.minsize(1040, 680)
        self.configure(fg_color="#050507")

        # Core pipeline components
        self.detector = FaceEyeDetector()
        self.converter = AsciiConverter(target_render_width=1600)

        # Application state
        self.image_path: Optional[Path] = None
        self.image_rgb: Optional[np.ndarray] = None
        self.detection: Optional[FaceDetectionResult] = None
        self.extracted: Optional[ExtractedEyes] = None
        self.sequence: Optional[BlinkSequence] = None

        # Manual crop interaction state
        self.manual_crop_mode: bool = False
        self.manual_bbox: Optional[Tuple[int, int, int, int]] = None
        self._drag_start: Optional[Tuple[int, int]] = None
        self._preview_scale: float = 1.0
        self._preview_offset: Tuple[int, int] = (0, 0)
        self._preview_tk_img: Optional[ImageTk.PhotoImage] = None

        # Animation state
        self.is_playing: bool = False
        self._anim_after_id: Optional[str] = None
        self._blink_step_idx: int = 0
        self._in_blink: bool = False
        self._current_ascii_idx: int = 0
        self._ascii_tk_img: Optional[ImageTk.PhotoImage] = None
        self._density_after_id: Optional[str] = None

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left control panel
        sidebar = ctk.CTkFrame(
            self,
            width=330,
            corner_radius=0,
            fg_color="#0E0E12",
            border_width=1,
            border_color="#1D1D24",
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)

        header = ctk.CTkLabel(
            sidebar,
            text="ASCII EYES",
            font=ctk.CTkFont(family="Consolas", size=20, weight="bold"),
            text_color="#F4F4F5",
        )
        header.grid(row=0, column=0, padx=20, pady=(20, 2), sticky="w")

        subtitle = ctk.CTkLabel(
            sidebar,
            text="Photographic Eye & Blink Engine",
            font=ctk.CTkFont(size=12),
            text_color="#8A8A98",
        )
        subtitle.grid(row=1, column=0, padx=20, pady=(0, 14), sticky="w")

        # Upload & Manual Crop buttons
        btn_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        btn_row.grid(row=2, column=0, padx=20, pady=(0, 10), sticky="ew")
        btn_row.grid_columnconfigure(0, weight=1)
        btn_row.grid_columnconfigure(1, weight=0)

        self.upload_btn = ctk.CTkButton(
            btn_row,
            text="Upload Photograph",
            height=36,
            fg_color="#F4F4F5",
            hover_color="#D4D4D8",
            text_color="#09090B",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_upload,
        )
        self.upload_btn.grid(row=0, column=0, padx=(0, 8), sticky="ew")

        self.crop_btn = ctk.CTkButton(
            btn_row,
            text="Manual Crop",
            width=105,
            height=36,
            fg_color="#1E1E26",
            hover_color="#2C2C38",
            text_color="#E4E4E7",
            border_width=1,
            border_color="#32323E",
            command=self._toggle_manual_crop,
            state="disabled",
        )
        self.crop_btn.grid(row=0, column=1)

        # Original Image Preview
        preview_lbl = ctk.CTkLabel(
            sidebar,
            text="ORIGINAL PREVIEW",
            font=ctk.CTkFont(family="Consolas", size=11, weight="bold"),
            text_color="#71717A",
        )
        preview_lbl.grid(row=3, column=0, padx=20, pady=(4, 4), sticky="w")

        preview_container = ctk.CTkFrame(
            sidebar,
            height=210,
            fg_color="#050507",
            border_width=1,
            border_color="#22222A",
            corner_radius=8,
        )
        preview_container.grid(row=4, column=0, padx=20, pady=(0, 12), sticky="ew")
        preview_container.grid_propagate(False)
        preview_container.grid_rowconfigure(0, weight=1)
        preview_container.grid_columnconfigure(0, weight=1)

        self.preview_canvas = tk.Canvas(
            preview_container,
            bg="#050507",
            highlightthickness=0,
            cursor="arrow",
        )
        self.preview_canvas.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        self.preview_canvas.bind("<Configure>", lambda _e: self._draw_preview())
        self.preview_canvas.bind("<ButtonPress-1>", self._on_preview_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_preview_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_preview_release)

        # Generate & Play/Pause buttons
        self.generate_btn = ctk.CTkButton(
            sidebar,
            text="Generate ASCII Eyes",
            height=38,
            fg_color="#272732",
            hover_color="#353544",
            text_color="#FAFAFA",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_generate,
            state="disabled",
        )
        self.generate_btn.grid(row=5, column=0, padx=20, pady=(0, 8), sticky="ew")

        self.play_btn = ctk.CTkButton(
            sidebar,
            text="Pause Animation",
            height=36,
            fg_color="#18181E",
            hover_color="#252530",
            text_color="#E4E4E7",
            border_width=1,
            border_color="#2E2E3A",
            command=self._toggle_animation,
            state="disabled",
        )
        self.play_btn.grid(row=6, column=0, padx=20, pady=(0, 14), sticky="ew")

        # ASCII Density Slider
        density_header = ctk.CTkFrame(sidebar, fg_color="transparent")
        density_header.grid(row=7, column=0, padx=20, pady=(0, 2), sticky="ew")
        density_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            density_header,
            text="ASCII Density",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#D4D4D8",
        ).grid(row=0, column=0, sticky="w")
        self.density_val_lbl = ctk.CTkLabel(
            density_header,
            text="240 cols",
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color="#A1A1AA",
        )
        self.density_val_lbl.grid(row=0, column=1, sticky="e")

        self.density_slider = ctk.CTkSlider(
            sidebar,
            from_=100,
            to=340,
            number_of_steps=48,
            fg_color="#22222B",
            progress_color="#D4D4D8",
            button_color="#FAFAFA",
            button_hover_color="#E4E4E7",
            command=self._on_density_change,
        )
        self.density_slider.set(240)
        self.density_slider.grid(row=8, column=0, padx=20, pady=(0, 12), sticky="ew")

        # Animation Speed Slider
        speed_header = ctk.CTkFrame(sidebar, fg_color="transparent")
        speed_header.grid(row=9, column=0, padx=20, pady=(0, 2), sticky="ew")
        speed_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            speed_header,
            text="Animation Speed",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#D4D4D8",
        ).grid(row=0, column=0, sticky="w")
        self.speed_val_lbl = ctk.CTkLabel(
            speed_header,
            text="1.0x",
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color="#A1A1AA",
        )
        self.speed_val_lbl.grid(row=0, column=1, sticky="e")

        self.speed_slider = ctk.CTkSlider(
            sidebar,
            from_=0.4,
            to=2.2,
            number_of_steps=18,
            fg_color="#22222B",
            progress_color="#D4D4D8",
            button_color="#FAFAFA",
            button_hover_color="#E4E4E7",
            command=self._on_speed_change,
        )
        self.speed_slider.set(1.0)
        self.speed_slider.grid(row=10, column=0, padx=20, pady=(0, 16), sticky="ew")

        # Export buttons
        export_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        export_row.grid(row=11, column=0, padx=20, pady=(0, 12), sticky="ew")
        export_row.grid_columnconfigure(0, weight=1)
        export_row.grid_columnconfigure(1, weight=1)

        self.export_png_btn = ctk.CTkButton(
            export_row,
            text="Export PNG",
            height=36,
            fg_color="#18181E",
            hover_color="#272733",
            border_width=1,
            border_color="#32323E",
            command=self._on_export_png,
            state="disabled",
        )
        self.export_png_btn.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self.export_gif_btn = ctk.CTkButton(
            export_row,
            text="Export GIF",
            height=36,
            fg_color="#18181E",
            hover_color="#272733",
            border_width=1,
            border_color="#32323E",
            command=self._on_export_gif,
            state="disabled",
        )
        self.export_gif_btn.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        # Status readout
        self.status_lbl = ctk.CTkLabel(
            sidebar,
            text="Upload a portrait (JPG, PNG, WEBP) to begin.",
            font=ctk.CTkFont(size=12),
            text_color="#9CA3AF",
            wraplength=286,
            justify="left",
        )
        self.status_lbl.grid(row=12, column=0, padx=20, pady=(4, 16), sticky="sw")
        sidebar.grid_rowconfigure(12, weight=1)

        # Pure Black Centered ASCII Viewport
        viewport = ctk.CTkFrame(self, corner_radius=0, fg_color="#000000")
        viewport.grid(row=0, column=1, sticky="nsew")
        viewport.grid_rowconfigure(0, weight=1)
        viewport.grid_columnconfigure(0, weight=1)

        self.ascii_canvas = tk.Canvas(
            viewport,
            bg="#000000",
            highlightthickness=0,
        )
        self.ascii_canvas.grid(row=0, column=0, sticky="nsew")
        self.ascii_canvas.bind("<Configure>", lambda _e: self._render_current_ascii_to_canvas())

        self._draw_empty_viewport()

    # ------------------------------------------------------------------
    # Upload & Detection
    # ------------------------------------------------------------------
    def _on_upload(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Select a Portrait Photograph",
            filetypes=SUPPORTED_FILETYPES,
        )
        if not path_str:
            return

        try:
            rgb = load_image_rgb(path_str)
        except Exception as exc:
            messagebox.showerror("Image Load Error", f"Could not read image:\n{exc}")
            return

        self._stop_animation()
        self.image_path = Path(path_str)
        self.image_rgb = rgb
        self.manual_bbox = None
        self.manual_crop_mode = False
        self.extracted = None
        self.sequence = None
        self.crop_btn.configure(state="normal", text="Manual Crop", fg_color="#1E1E26")
        self.generate_btn.configure(state="normal")
        self.play_btn.configure(state="disabled", text="Start Animation")
        self.export_png_btn.configure(state="disabled")
        self.export_gif_btn.configure(state="disabled")

        self._set_status("Detecting face and eye landmarks...")
        self.update_idletasks()

        det = self.detector.detect(rgb)
        self.detection = det
        self._draw_preview()

        if det.detected and det.eye_region_bbox is not None:
            self._set_status(f"{det.message}\nGenerating ASCII eyes...")
            self.after(20, self._on_generate)
        else:
            self.manual_crop_mode = True
            self.crop_btn.configure(text="Exit Crop", fg_color="#3F3F52")
            self.preview_canvas.configure(cursor="crosshair")
            self._set_status(
                "Automatic eye detection failed. Drag a rectangle over the eyes in the preview."
            )

    def _toggle_manual_crop(self) -> None:
        if self.image_rgb is None:
            return
        self.manual_crop_mode = not self.manual_crop_mode
        if self.manual_crop_mode:
            self.crop_btn.configure(text="Exit Crop", fg_color="#3F3F52")
            self.preview_canvas.configure(cursor="crosshair")
            self._set_status("Manual Crop: click and drag across both eyes and eyebrows.")
        else:
            self.crop_btn.configure(text="Manual Crop", fg_color="#1E1E26")
            self.preview_canvas.configure(cursor="arrow")
            self._set_status("Manual crop mode exited.")

    # ------------------------------------------------------------------
    # Preview & Interactive Manual Cropping
    # ------------------------------------------------------------------
    def _draw_preview(self) -> None:
        self.preview_canvas.delete("all")
        cw = max(1, self.preview_canvas.winfo_width())
        ch = max(1, self.preview_canvas.winfo_height())

        if self.image_rgb is None:
            self.preview_canvas.create_text(
                cw // 2,
                ch // 2,
                text="No photo loaded",
                fill="#52525B",
                font=("Consolas", 10),
            )
            return

        ih, iw = self.image_rgb.shape[:2]
        scale = min((cw - 8) / float(iw), (ch - 8) / float(ih))
        disp_w = max(1, int(round(iw * scale)))
        disp_h = max(1, int(round(ih * scale)))
        ox = (cw - disp_w) // 2
        oy = (ch - disp_h) // 2

        self._preview_scale = scale
        self._preview_offset = (ox, oy)

        pil_thumb = Image.fromarray(self.image_rgb).resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        self._preview_tk_img = ImageTk.PhotoImage(pil_thumb)
        self.preview_canvas.create_image(ox, oy, anchor="nw", image=self._preview_tk_img)

        # Draw active crop box
        bbox = self.manual_bbox or (self.detection.eye_region_bbox if self.detection else None)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            rx1 = ox + x1 * scale
            ry1 = oy + y1 * scale
            rx2 = ox + x2 * scale
            ry2 = oy + y2 * scale
            color = "#38BDF8" if self.manual_bbox else "#F4F4F5"
            self.preview_canvas.create_rectangle(
                rx1, ry1, rx2, ry2, outline=color, width=2, dash=(4, 2)
            )

    def _canvas_to_image_coords(self, cx: int, cy: int) -> Tuple[int, int]:
        assert self.image_rgb is not None
        ih, iw = self.image_rgb.shape[:2]
        ox, oy = self._preview_offset
        ix = int(round((cx - ox) / max(1e-6, self._preview_scale)))
        iy = int(round((cy - oy) / max(1e-6, self._preview_scale)))
        return max(0, min(iw, ix)), max(0, min(ih, iy))

    def _on_preview_press(self, event: tk.Event) -> None:
        if not self.manual_crop_mode or self.image_rgb is None:
            return
        self._drag_start = (event.x, event.y)

    def _on_preview_drag(self, event: tk.Event) -> None:
        if not self.manual_crop_mode or self._drag_start is None or self.image_rgb is None:
            return
        x0, y0 = self._drag_start
        self._draw_preview()
        self.preview_canvas.create_rectangle(
            x0, y0, event.x, event.y, outline="#38BDF8", width=2
        )

    def _on_preview_release(self, event: tk.Event) -> None:
        if not self.manual_crop_mode or self._drag_start is None or self.image_rgb is None:
            return
        x0, y0 = self._drag_start
        self._drag_start = None
        ix1, iy1 = self._canvas_to_image_coords(x0, y0)
        ix2, iy2 = self._canvas_to_image_coords(event.x, event.y)
        bx1, bx2 = min(ix1, ix2), max(ix1, ix2)
        by1, by2 = min(iy1, iy2), max(iy1, iy2)

        if bx2 - bx1 < 24 or by2 - by1 < 12:
            self._set_status("Crop box too small — drag a wider box covering both eyes.")
            self._draw_preview()
            return

        self.manual_bbox = (bx1, by1, bx2, by2)
        self.manual_crop_mode = False
        self.crop_btn.configure(text="Manual Crop", fg_color="#1E1E26")
        self.preview_canvas.configure(cursor="arrow")

        self.detection = self.detector.detect_in_crop(self.image_rgb, self.manual_bbox)
        self._draw_preview()
        self._on_generate()

    # ------------------------------------------------------------------
    # ASCII Generation & Blink Playback
    # ------------------------------------------------------------------
    def _on_generate(self) -> None:
        if self.image_rgb is None or self.detection is None:
            return
        if not self.detection.detected or self.detection.eye_region_bbox is None:
            self._set_status("No eye region selected. Use Manual Crop on the preview image.")
            return

        self._stop_animation()
        cols = int(round(self.density_slider.get()))
        self._set_status(f"Generating ASCII eyes ({cols} cols)...")
        self.update_idletasks()

        try:
            self.extracted = extract_eye_region(self.detection, target_width=960)
            self.sequence = build_blink_sequence(self.extracted, self.converter, cols=cols)
        except Exception as exc:
            messagebox.showerror("Generation Error", f"Failed to generate ASCII eyes:\n{exc}")
            return

        self._current_ascii_idx = 0
        self._render_current_ascii_to_canvas()

        self.play_btn.configure(state="normal", text="Pause Animation")
        self.export_png_btn.configure(state="normal")
        self.export_gif_btn.configure(state="normal")

        frame0 = self.sequence.frames[0]
        method_label = self.extracted.method.replace("_", " ").title()
        self._set_status(
            f"Ready ({method_label}) • Grid: {frame0.cols}×{frame0.rows} chars\n"
            f"Animating natural blink cycle."
        )
        self._start_animation()

    def _rebuild_sequence_only(self) -> None:
        """Fast re-render when only ASCII density changes."""
        if self.extracted is None:
            return
        was_playing = self.is_playing
        self._stop_animation()
        cols = int(round(self.density_slider.get()))
        self.sequence = build_blink_sequence(self.extracted, self.converter, cols=cols)
        self._current_ascii_idx = 0
        self._render_current_ascii_to_canvas()
        frame0 = self.sequence.frames[0]
        self._set_status(f"Updated density • Grid: {frame0.cols}×{frame0.rows} chars")
        if was_playing:
            self._start_animation()

    def _on_density_change(self, val: float) -> None:
        cols = int(round(val))
        self.density_val_lbl.configure(text=f"{cols} cols")
        if self._density_after_id is not None:
            self.after_cancel(self._density_after_id)
        if self.extracted is not None:
            self._density_after_id = self.after(120, self._rebuild_sequence_only)

    def _on_speed_change(self, val: float) -> None:
        self.speed_val_lbl.configure(text=f"{val:.1f}x")

    def _toggle_animation(self) -> None:
        if self.sequence is None:
            return
        if self.is_playing:
            self._stop_animation()
            self.play_btn.configure(text="Start Animation")
            self._current_ascii_idx = 0
            self._render_current_ascii_to_canvas()
        else:
            self._start_animation()
            self.play_btn.configure(text="Pause Animation")

    def _start_animation(self) -> None:
        if self.sequence is None:
            return
        self.is_playing = True
        self._in_blink = False
        self._blink_step_idx = 0
        self._current_ascii_idx = 0
        self._render_current_ascii_to_canvas()
        wait_ms = sample_natural_blink_interval_ms(float(self.speed_slider.get()))
        self._anim_after_id = self.after(wait_ms, self._begin_blink)

    def _stop_animation(self) -> None:
        self.is_playing = False
        self._in_blink = False
        if self._anim_after_id is not None:
            self.after_cancel(self._anim_after_id)
            self._anim_after_id = None

    def _begin_blink(self) -> None:
        if not self.is_playing or self.sequence is None:
            return
        self._in_blink = True
        self._blink_step_idx = 1
        self._advance_blink()

    def _advance_blink(self) -> None:
        if not self.is_playing or self.sequence is None:
            return
        if self._blink_step_idx >= len(self.sequence.frames):
            # Blink complete -> hold natural open eyes until next randomized interval
            self._in_blink = False
            self._current_ascii_idx = 0
            self._render_current_ascii_to_canvas()
            wait_ms = sample_natural_blink_interval_ms(float(self.speed_slider.get()))
            self._anim_after_id = self.after(wait_ms, self._begin_blink)
            return

        self._current_ascii_idx = self._blink_step_idx
        self._render_current_ascii_to_canvas()

        speed = max(0.25, float(self.speed_slider.get()))
        is_peak = self._blink_step_idx in (4, 5)
        base_delay = 70 if is_peak else self.sequence.frame_delay_ms
        delay = max(18, int(round(base_delay / speed)))

        self._blink_step_idx += 1
        self._anim_after_id = self.after(delay, self._advance_blink)

    def _draw_empty_viewport(self) -> None:
        self.ascii_canvas.delete("all")
        cw = max(1, self.ascii_canvas.winfo_width())
        ch = max(1, self.ascii_canvas.winfo_height())
        self.ascii_canvas.create_text(
            cw // 2,
            ch // 2,
            text="UPLOAD A PORTRAIT TO RENDER ASCII EYES",
            fill="#2E2E36",
            font=("Consolas", 13),
        )

    def _render_current_ascii_to_canvas(self) -> None:
        if self.sequence is None or not self.sequence.frames:
            self._draw_empty_viewport()
            return

        frame = self.sequence.frames[self._current_ascii_idx].image_rgb
        cw = max(1, self.ascii_canvas.winfo_width())
        ch = max(1, self.ascii_canvas.winfo_height())

        fh, fw = frame.shape[:2]
        # Keep generous cinematic black margin around the centered eyes
        max_w = max(40, int(cw * 0.88))
        max_h = max(40, int(ch * 0.82))
        scale = min(max_w / float(fw), max_h / float(fh))
        disp_w = max(1, int(round(fw * scale)))
        disp_h = max(1, int(round(fh * scale)))

        pil_img = Image.fromarray(frame)
        if disp_w != fw or disp_h != fh:
            resample = Image.Resampling.BILINEAR if scale < 1.0 else Image.Resampling.BICUBIC
            pil_img = pil_img.resize((disp_w, disp_h), resample)

        self._ascii_tk_img = ImageTk.PhotoImage(pil_img)
        self.ascii_canvas.delete("all")
        self.ascii_canvas.create_image(cw // 2, ch // 2, anchor="center", image=self._ascii_tk_img)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def _on_export_png(self) -> None:
        if self.sequence is None:
            return
        suggested = default_export_path("png")
        save_path = filedialog.asksaveasfilename(
            title="Export ASCII Eyes PNG",
            initialdir=str(DEFAULT_OUTPUT_DIR),
            initialfile=suggested.name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png")],
        )
        if not save_path:
            return

        try:
            out = export_ascii_png(self.sequence.frames[0].image_rgb, save_path)
            self._set_status(f"Saved PNG to:\n{out.name}")
        except Exception as exc:
            messagebox.showerror("Export Error", f"Failed to export PNG:\n{exc}")

    def _on_export_gif(self) -> None:
        if self.sequence is None:
            return
        suggested = default_export_path("gif")
        save_path = filedialog.asksaveasfilename(
            title="Export Blinking ASCII Eyes GIF",
            initialdir=str(DEFAULT_OUTPUT_DIR),
            initialfile=suggested.name,
            defaultextension=".gif",
            filetypes=[("GIF Animation", "*.gif")],
        )
        if not save_path:
            return

        speed = float(self.speed_slider.get())
        seq = self.sequence
        self.export_gif_btn.configure(state="disabled")
        self._set_status("Encoding looping blink GIF...")

        def worker() -> None:
            try:
                out = export_blink_gif(seq, save_path, speed=speed)
                self.after(0, lambda: self._finish_gif_export(out, None))
            except Exception as exc:
                self.after(0, lambda err=exc: self._finish_gif_export(None, err))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_gif_export(self, out_path: Optional[Path], error: Optional[Exception]) -> None:
        self.export_gif_btn.configure(state="normal")
        if error is not None:
            messagebox.showerror("Export Error", f"Failed to export GIF:\n{error}")
            self._set_status("GIF export failed.")
        elif out_path is not None:
            self._set_status(f"Saved animated GIF to:\n{out_path.name}")

    def _set_status(self, text: str) -> None:
        self.status_lbl.configure(text=text)

    def _on_close(self) -> None:
        self._stop_animation()
        self.detector.close()
        self.destroy()


def main() -> None:
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app = AsciiEyesApp()
    app.mainloop()


if __name__ == "__main__":
    main()
