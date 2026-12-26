from __future__ import annotations

import threading
import tkinter as tk
from typing import Callable

import cv2
import mss
import numpy as np

from config import BoardRegion


BOARD_NORM_SIZE = 320
CELL_SIZE = BOARD_NORM_SIZE // 8


class ScreenCapturer:
    """Thread-safe screen capturer using per-thread mss instances (required by Windows GDI)."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> mss.mss:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def close_thread_instance(self) -> None:
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._local.sct = None

    def grab_board(self, region: BoardRegion) -> np.ndarray:
        if not region.is_valid():
            raise ValueError("Область доски не задана или слишком мала.")
        sct = self._get_sct()
        raw = sct.grab(region.to_mss_monitor())
        # mss returns BGRA; drop alpha channel to BGR for OpenCV.
        frame_bgra = np.asarray(raw, dtype=np.uint8)
        return np.ascontiguousarray(frame_bgra[:, :, :3])

    @staticmethod
    def get_virtual_screen_bounds() -> BoardRegion:
        with mss.mss() as sct:
            mon = sct.monitors[0]
            return BoardRegion(
                left=int(mon["left"]),
                top=int(mon["top"]),
                width=int(mon["width"]),
                height=int(mon["height"]),
            )


def normalize_board_frame(frame_bgr: np.ndarray, size: int = BOARD_NORM_SIZE) -> np.ndarray:
    if frame_bgr.shape[0] == size and frame_bgr.shape[1] == size:
        return frame_bgr
    return cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)


def compute_frame_diff(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    norm_a = normalize_board_frame(frame_a)
    norm_b = normalize_board_frame(frame_b)
    gray_a = cv2.cvtColor(norm_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(norm_b, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray_a, gray_b)
    return float(np.mean(diff))


def compute_square_diff_matrix(
    reference_bgr: np.ndarray,
    current_bgr: np.ndarray,
    margin_ratio: float = 0.14,
) -> np.ndarray:
    """Return an 8x8 matrix of visual change scores per square.

    Crops inner margins of each cell to ignore board coordinate labels (a-h, 1-8)
    and square border highlights.
    """
    ref_norm = normalize_board_frame(reference_bgr, BOARD_NORM_SIZE)
    cur_norm = normalize_board_frame(current_bgr, BOARD_NORM_SIZE)

    ref_blur = cv2.GaussianBlur(ref_norm, (3, 3), 0)
    cur_blur = cv2.GaussianBlur(cur_norm, (3, 3), 0)

    color_diff = cv2.absdiff(ref_blur, cur_blur).astype(np.float32)
    gray_ref = cv2.cvtColor(ref_blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_cur = cv2.cvtColor(cur_blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_diff = np.abs(gray_ref - gray_cur)
    max_channel_diff = np.max(color_diff, axis=2)

    # Structural edge diff highlights real piece arrival/departure even under color-tint highlights.
    gx_ref = cv2.Sobel(gray_ref, cv2.CV_32F, 1, 0, ksize=3)
    gy_ref = cv2.Sobel(gray_ref, cv2.CV_32F, 0, 1, ksize=3)
    gx_cur = cv2.Sobel(gray_cur, cv2.CV_32F, 1, 0, ksize=3)
    gy_cur = cv2.Sobel(gray_cur, cv2.CV_32F, 0, 1, ksize=3)
    edge_diff = np.abs(cv2.magnitude(gx_ref, gy_ref) - cv2.magnitude(gx_cur, gy_cur)) * 0.35

    combined = 0.35 * gray_diff + 0.30 * max_channel_diff + 0.35 * edge_diff

    margin = max(2, int(CELL_SIZE * margin_ratio))
    scores = np.zeros((8, 8), dtype=np.float32)

    for row in range(8):
        y0 = row * CELL_SIZE + margin
        y1 = (row + 1) * CELL_SIZE - margin
        for col in range(8):
            x0 = col * CELL_SIZE + margin
            x1 = (col + 1) * CELL_SIZE - margin
            patch = combined[y0:y1, x0:x1]
            # Blend mean and 80th percentile so small pieces (pawns) still score strongly.
            scores[row, col] = float(
                0.55 * np.mean(patch) + 0.45 * np.percentile(patch, 80)
            )

    return scores


def compute_square_occupancy_matrix(
    frame_bgr: np.ndarray,
    margin_ratio: float = 0.16,
) -> np.ndarray:
    """Return an 8x8 matrix of interior edge energy per square (high = piece, low = empty)."""
    norm = normalize_board_frame(frame_bgr, BOARD_NORM_SIZE)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    margin = max(3, int(CELL_SIZE * margin_ratio))
    energy = np.zeros((8, 8), dtype=np.float32)
    for row in range(8):
        y0 = row * CELL_SIZE + margin
        y1 = (row + 1) * CELL_SIZE - margin
        for col in range(8):
            x0 = col * CELL_SIZE + margin
            x1 = (col + 1) * CELL_SIZE - margin
            energy[row, col] = float(np.mean(mag[y0:y1, x0:x1]))
    return energy


def detect_occupied_squares(occupancy_matrix: np.ndarray) -> np.ndarray:
    """Classify each square in the 8x8 grid as occupied (True) or empty (False)."""
    # At least 32 of 64 squares are empty in any standard chess position.
    empty_floor = float(np.percentile(occupancy_matrix, 25))
    occ_peak = float(np.percentile(occupancy_matrix, 90))
    span = max(0.0, occ_peak - empty_floor)
    threshold = max(empty_floor + 6.0, min(28.0, empty_floor + 0.14 * span))
    return occupancy_matrix >= threshold


class RegionSelectorOverlay:
    """Fullscreen translucent overlay to select the 8x8 chess board area with the mouse."""

    def __init__(
        self,
        parent: tk.Misc,
        on_selected: Callable[[BoardRegion], None],
        on_cancel: Callable[[], None] | None = None,
        hint_text: str = "Выделите мышью ровно 8x8 область доски (Esc или ПКМ для отмены)",
    ) -> None:
        self._parent = parent
        self._on_selected = on_selected
        self._on_cancel = on_cancel

        bounds = ScreenCapturer.get_virtual_screen_bounds()
        self._offset_x = bounds.left
        self._offset_y = bounds.top

        self._win = tk.Toplevel(parent)
        self._win.overrideredirect(True)
        self._win.attributes("-topmost", True)
        self._win.attributes("-alpha", 0.30)
        self._win.configure(bg="#0B0E12", cursor="crosshair")
        self._win.geometry(f"{bounds.width}x{bounds.height}+{bounds.left}+{bounds.top}")

        self._canvas = tk.Canvas(
            self._win,
            bg="#0B0E12",
            highlightthickness=0,
            cursor="crosshair",
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)

        self._start_x: int | None = None
        self._start_y: int | None = None
        self._start_root_x: int | None = None
        self._start_root_y: int | None = None
        self._rect_id: int | None = None
        self._grid_ids: list[int] = []
        self._label_id: int | None = None

        self._hint_id = self._canvas.create_text(
            bounds.width // 2,
            42,
            text=hint_text,
            fill="#F4F7FA",
            font=("Segoe UI", 14, "bold"),
        )

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<ButtonPress-3>", self._cancel)
        self._win.bind("<Escape>", self._cancel)
        self._win.focus_force()
        self._win.grab_set()

    def _clear_grid(self) -> None:
        for item_id in self._grid_ids:
            self._canvas.delete(item_id)
        self._grid_ids.clear()

    def _on_press(self, event: tk.Event) -> None:
        self._start_x = event.x
        self._start_y = event.y
        self._start_root_x = event.x_root
        self._start_root_y = event.y_root
        if self._rect_id is not None:
            self._canvas.delete(self._rect_id)
        if self._label_id is not None:
            self._canvas.delete(self._label_id)
        self._clear_grid()

        self._rect_id = self._canvas.create_rectangle(
            event.x,
            event.y,
            event.x,
            event.y,
            outline="#E5A93C",
            width=3,
            fill="#283546",
            stipple="gray25",
        )

    def _on_drag(self, event: tk.Event) -> None:
        if self._start_x is None or self._start_y is None or self._rect_id is None:
            return

        x0, y0 = min(self._start_x, event.x), min(self._start_y, event.y)
        x1, y1 = max(self._start_x, event.x), max(self._start_y, event.y)
        self._canvas.coords(self._rect_id, x0, y0, x1, y1)

        self._clear_grid()
        width = x1 - x0
        height = y1 - y0
        if width >= 48 and height >= 48:
            for i in range(1, 8):
                gx = x0 + (width * i) / 8.0
                gy = y0 + (height * i) / 8.0
                self._grid_ids.append(
                    self._canvas.create_line(
                        gx, y0, gx, y1, fill="#E5A93C", width=1, dash=(3, 3)
                    )
                )
                self._grid_ids.append(
                    self._canvas.create_line(
                        x0, gy, x1, gy, fill="#E5A93C", width=1, dash=(3, 3)
                    )
                )

        if self._label_id is not None:
            self._canvas.delete(self._label_id)
        abs_x = min(self._start_root_x or 0, event.x_root)
        abs_y = min(self._start_root_y or 0, event.y_root)
        self._label_id = self._canvas.create_text(
            x0 + 6,
            max(16, y0 - 16),
            anchor="w",
            text=f"{abs_x}, {abs_y}  ({width} x {height} px)",
            fill="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
        )

    def _on_release(self, event: tk.Event) -> None:
        if (
            self._start_x is None
            or self._start_y is None
            or self._start_root_x is None
            or self._start_root_y is None
        ):
            self._cancel()
            return

        rx0 = min(self._start_root_x, event.x_root)
        ry0 = min(self._start_root_y, event.y_root)
        rx1 = max(self._start_root_x, event.x_root)
        ry1 = max(self._start_root_y, event.y_root)
        width = rx1 - rx0
        height = ry1 - ry0

        self._close()
        if width < 64 or height < 64:
            if self._on_cancel:
                self._on_cancel()
            return

        region = BoardRegion(
            left=int(rx0),
            top=int(ry0),
            width=int(width),
            height=int(height),
        )
        self._on_selected(region)

    def _cancel(self, _event: tk.Event | None = None) -> None:
        self._close()
        if self._on_cancel:
            self._on_cancel()

    def _close(self) -> None:
        try:
            self._win.grab_release()
        except tk.TclError:
            pass
        try:
            self._win.destroy()
        except tk.TclError:
            pass
