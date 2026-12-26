from __future__ import annotations

import logging
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import chess

from accuracy_limiter import AccuracyLimitConfig, GameScoreContext
from board_tracker import BoardTracker, SyncResult, TrackerEvent
from chess_com_masker import (
    ChessComMasker,
    ChessComMaskerSettings,
    SideGameStats,
    blend_live_and_external_stats,
)
from config import AppConfig, BoardRegion, DEFAULT_CONFIG_PATH, save_config
from engine_worker import (
    AnalysisResult,
    EngineState,
    EngineWorker,
)
from game_review import GameReviewTracker, MOVE_CATEGORIES
from i18n import LANGUAGES, normalize_lang, tr
from masking_widget import MaskingControlsPanel, MaskingMiniWindow, OpponentStatsDialog
from screen_capture import RegionSelectorOverlay, ScreenCapturer


logger = logging.getLogger(__name__)

# Palette: dark charcoal workspace paired with tournament green board and amber hint accent.
COLORS = {
    "bg": "#15181C",
    "panel": "#1D2228",
    "panel_alt": "#242A32",
    "border": "#303843",
    "text": "#EDF1F5",
    "text_muted": "#9AA6B4",
    "accent": "#4E9A51",
    "accent_hover": "#5CB05F",
    "amber": "#E5A93C",
    "amber_hover": "#F0BA54",
    "danger": "#D9534F",
    "danger_bg": "#3A1E20",
    "btn": "#28303A",
    "btn_hover": "#333D4A",
    "sync_btn": "#2B4257",
    "sync_btn_hover": "#365470",
    "board_light": "#EEEED2",
    "board_dark": "#769656",
    "last_light": "#F6F669",
    "last_dark": "#BACA2B",
    "hint_from": "#F2C14E",
    "hint_to": "#E59A2B",
    "arrow_fill": "#E59A2B",
    "arrow_outline": "#1C160A",
}

FILLED_PIECE_GLYPHS = {
    chess.KING: "\u265A",
    chess.QUEEN: "\u265B",
    chess.ROOK: "\u265C",
    chess.BISHOP: "\u265D",
    chess.KNIGHT: "\u265E",
    chess.PAWN: "\u265F",
}

STATUS_KEYS = (
    "status_paused",
    "status_waiting_opponent",
    "status_analysing",
    "status_your_turn",
    "status_needs_check",
)


class ChessBoardCanvas(tk.Canvas):
    """8x8 chess board widget with orientation flip, square highlights, and best-move arrow."""

    def __init__(self, parent: tk.Misc, size: int = 520) -> None:
        super().__init__(
            parent,
            width=size,
            height=size,
            bg=COLORS["bg"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        self._board = chess.Board()
        self._orientation = chess.WHITE
        self._last_move: chess.Move | None = None
        self._hint_from: int | None = None
        self._hint_to: int | None = None
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_state(
        self,
        board: chess.Board,
        orientation_color: str,
        last_move: chess.Move | None = None,
        hint_from: int | None = None,
        hint_to: int | None = None,
    ) -> None:
        self._board = board.copy(stack=False)
        self._orientation = (
            chess.BLACK if orientation_color.lower() == "black" else chess.WHITE
        )
        self._last_move = last_move
        self._hint_from = hint_from
        self._hint_to = hint_to
        self.redraw()

    def _square_to_rc(self, square: chess.Square) -> tuple[int, int]:
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        if self._orientation == chess.WHITE:
            return 7 - rank_idx, file_idx
        return rank_idx, 7 - file_idx

    def redraw(self) -> None:
        self.delete("all")
        w = max(240, self.winfo_width())
        h = max(240, self.winfo_height())
        side = min(w, h)
        sq_size = side / 8.0
        ox = (w - side) / 2.0
        oy = (h - side) / 2.0

        last_squares: set[int] = set()
        if self._last_move is not None:
            last_squares = {self._last_move.from_square, self._last_move.to_square}

        coord_font = ("Segoe UI", max(8, int(sq_size * 0.17)), "bold")
        piece_font = ("Segoe UI Symbol", max(14, int(sq_size * 0.62)))

        for row in range(8):
            for col in range(8):
                if self._orientation == chess.WHITE:
                    file_idx = col
                    rank_idx = 7 - row
                else:
                    file_idx = 7 - col
                    rank_idx = row

                sq = chess.square(file_idx, rank_idx)
                is_light = (file_idx + rank_idx) % 2 == 1

                if sq == self._hint_from:
                    fill = COLORS["hint_from"]
                elif sq == self._hint_to:
                    fill = COLORS["hint_to"]
                elif sq in last_squares:
                    fill = COLORS["last_light"] if is_light else COLORS["last_dark"]
                else:
                    fill = COLORS["board_light"] if is_light else COLORS["board_dark"]

                x0 = ox + col * sq_size
                y0 = oy + row * sq_size
                x1 = x0 + sq_size
                y1 = y0 + sq_size
                self.create_rectangle(x0, y0, x1, y1, fill=fill, outline="")

                if sq in (self._hint_from, self._hint_to):
                    inset = max(2.0, sq_size * 0.04)
                    self.create_rectangle(
                        x0 + inset,
                        y0 + inset,
                        x1 - inset,
                        y1 - inset,
                        outline="#FFFFFF",
                        width=2,
                    )

                label_color = "#2C3B1F" if is_light else "#F4F6E8"
                if sq in (self._hint_from, self._hint_to):
                    label_color = "#1A1407"

                if col == 0:
                    self.create_text(
                        x0 + sq_size * 0.08,
                        y0 + sq_size * 0.14,
                        text=str(rank_idx + 1),
                        fill=label_color,
                        font=coord_font,
                        anchor="nw",
                    )
                if row == 7:
                    self.create_text(
                        x1 - sq_size * 0.08,
                        y1 - sq_size * 0.06,
                        text=chess.FILE_NAMES[file_idx],
                        fill=label_color,
                        font=coord_font,
                        anchor="se",
                    )

                piece = self._board.piece_at(sq)
                if piece is not None:
                    self._draw_piece(
                        x0 + sq_size / 2.0,
                        y0 + sq_size / 2.0,
                        piece,
                        piece_font,
                    )

        if self._hint_from is not None and self._hint_to is not None:
            self._draw_move_arrow(ox, oy, sq_size, self._hint_from, self._hint_to)

    def _draw_piece(
        self,
        cx: float,
        cy: float,
        piece: chess.Piece,
        font: tuple[str, int],
    ) -> None:
        glyph = FILLED_PIECE_GLYPHS[piece.piece_type]
        if piece.color == chess.WHITE:
            fg = "#FFFFFF"
            outline = "#181C20"
            offsets = ((-1.5, 0), (1.5, 0), (0, -1.5), (0, 1.5), (-1, -1), (1, 1), (-1, 1), (1, -1))
        else:
            fg = "#16191D"
            outline = "#F2F4F7"
            offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))

        for dx, dy in offsets:
            self.create_text(cx + dx, cy + dy, text=glyph, fill=outline, font=font)
        self.create_text(cx, cy, text=glyph, fill=fg, font=font)

    def _draw_move_arrow(
        self,
        ox: float,
        oy: float,
        sq_size: float,
        from_sq: int,
        to_sq: int,
    ) -> None:
        r0, c0 = self._square_to_rc(from_sq)
        r1, c1 = self._square_to_rc(to_sq)

        x0 = ox + (c0 + 0.5) * sq_size
        y0 = oy + (r0 + 0.5) * sq_size
        x1 = ox + (c1 + 0.5) * sq_size
        y1 = oy + (r1 + 0.5) * sq_size

        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1.0:
            return

        ux = dx / dist
        uy = dy / dist
        start_x = x0 + ux * (sq_size * 0.14)
        start_y = y0 + uy * (sq_size * 0.14)
        end_x = x1 - ux * (sq_size * 0.10)
        end_y = y1 - uy * (sq_size * 0.10)

        shaft_w = max(6.0, sq_size * 0.15)
        head_len = max(14.0, sq_size * 0.34)
        head_w = max(10.0, sq_size * 0.22)

        self.create_line(
            start_x,
            start_y,
            end_x,
            end_y,
            fill=COLORS["arrow_outline"],
            width=shaft_w + 4.0,
            capstyle=tk.ROUND,
            arrow=tk.LAST,
            arrowshape=(head_len + 3.0, head_len + 5.0, head_w + 2.0),
        )
        self.create_line(
            start_x,
            start_y,
            end_x,
            end_y,
            fill=COLORS["arrow_fill"],
            width=shaft_w,
            capstyle=tk.ROUND,
            arrow=tk.LAST,
            arrowshape=(head_len, head_len + 2.0, head_w),
        )


class EvalBarCanvas(tk.Canvas):
    """Vertical advantage bar showing White vs Black evaluation."""

    def __init__(self, parent: tk.Misc, width: int = 22) -> None:
        super().__init__(
            parent,
            width=width,
            bg="#262A30",
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        self._white_ratio = 0.5
        self._orientation_white = True
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_eval(
        self,
        score_cp: int | None,
        mate: int | None,
        orientation_color: str,
    ) -> None:
        self._orientation_white = orientation_color.lower() != "black"
        if mate is not None:
            self._white_ratio = 0.96 if mate > 0 else 0.04
        elif score_cp is not None:
            clamped = max(-1500, min(1500, score_cp))
            self._white_ratio = 1.0 / (1.0 + math.exp(-clamped / 240.0))
        else:
            self._white_ratio = 0.5
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w = max(12, self.winfo_width())
        h = max(120, self.winfo_height())

        white_h = h * self._white_ratio
        if self._orientation_white:
            self.create_rectangle(0, 0, w, h - white_h, fill="#2A2F36", outline="")
            self.create_rectangle(0, h - white_h, w, h, fill="#E8ECF0", outline="")
        else:
            self.create_rectangle(0, 0, w, white_h, fill="#E8ECF0", outline="")
            self.create_rectangle(0, white_h, w, h, fill="#2A2F36", outline="")

        mid = h / 2.0
        self.create_line(0, mid, w, mid, fill=COLORS["amber"], width=1)


class ChessAssistantApp:
    """Main desktop application coordinating full UI, always-on-top Mini HUD, capture, and Stockfish."""

    def __init__(self, root: tk.Tk, config: AppConfig) -> None:
        self.root = root
        self.config = config
        self.lang = normalize_lang(config.language)

        self.tracker = BoardTracker(
            player_color=config.player_color,
            frame_diff_threshold=config.frame_diff_threshold,
            confirm_frames=config.confirm_frames,
        )
        self.capturer = ScreenCapturer()

        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._capture_stop = threading.Event()
        self._capture_running = threading.Event()
        self._capture_thread: threading.Thread | None = None

        self._engine_ready = False
        self._last_analysis: AnalysisResult | None = None
        self._manual_analysis_requested = False
        self._status_key = "status_paused"
        self._last_sync_matched = 64
        self._overlay: RegionSelectorOverlay | None = None

        # Full game review tracker (both White and Black).
        self.review_tracker = GameReviewTracker()
        self._review_win: tk.Toplevel | None = None
        self._review_widgets: dict[str, object] = {}

        self._mini_win: tk.Toplevel | None = None
        self._mini_board_visible = bool(config.mini_board_visible)
        self._mini_board_canvas: ChessBoardCanvas | None = None
        self._mini_masker_panel: MaskingControlsPanel | None = None
        self._mini_drag_x = 0
        self._mini_drag_y = 0

        # Плавающее мини-окно адаптивной маскировки под Chess.com (поверх доски)
        self.chess_com_masker = ChessComMasker()
        self._masker_win: MaskingMiniWindow | None = None
        self._masker_overlay_visible = bool(config.masker_overlay_visible)
        self._masker_manually_positioned = (
            config.masker_overlay_x is not None and config.masker_overlay_y is not None
        )

        # Состояние тумблера и ползунка ослабления точности (0..100%)
        self.acc_limit_enabled_var = tk.BooleanVar(value=bool(config.accuracy_limit_enabled))
        self.acc_limit_percent_var = tk.IntVar(value=int(config.accuracy_limit_percent))
        self._acc_slider_syncing = False

        self._setup_window()
        self._setup_styles()
        self._build_ui()

        self.engine_worker = EngineWorker(
            stockfish_path=self.config.stockfish_path,
            threads=self.config.threads,
            hash_mb=self.config.hash_mb,
            on_result=lambda res: self._ui_queue.put(("analysis", res)),
            on_state_change=lambda st: self._ui_queue.put(("engine_state", st)),
            chess_com_masker=self.chess_com_masker,
        )
        self.engine_worker.start()

        self._start_capture_thread()
        self._apply_language_texts()
        self._refresh_board_view()
        self._update_history_view()
        self._set_status("status_paused", self._t("msg_press_start"))
        self._refresh_masking_ui()

        self.root.bind("<Configure>", self._on_root_configure)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(40, self._process_ui_queue)
        if self._masker_overlay_visible:
            self.root.after(140, self._show_masking_overlay)

    def _t(self, key: str, **kwargs: object) -> str:
        return tr(self.lang, key, **kwargs)

    def _setup_window(self) -> None:
        self.root.title(self._t("app_title"))
        self.root.configure(bg=COLORS["bg"])
        self.root.geometry("1060x700")
        self.root.minsize(920, 620)
        self._apply_window_icon()

    def _apply_window_icon(self) -> None:
        import sys
        base_dirs = [Path(__file__).resolve().parent]
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            base_dirs.insert(0, Path(meipass))
        if getattr(sys, "frozen", False):
            base_dirs.insert(0, Path(sys.executable).resolve().parent)

        for base in base_dirs:
            ico = base / "assets" / "icon.ico"
            if ico.is_file():
                try:
                    self.root.iconbitmap(str(ico))
                    return
                except tk.TclError:
                    pass

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=COLORS["bg"])
        style.configure("Panel.TFrame", background=COLORS["panel"])
        style.configure("TNotebook", background=COLORS["panel"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=COLORS["panel_alt"],
            foreground=COLORS["text_muted"],
            padding=(12, 6),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["btn_hover"])],
            foreground=[("selected", COLORS["text"])],
        )
        style.configure(
            "Review.Treeview",
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["panel_alt"],
            borderwidth=0,
            rowheight=24,
            font=("Consolas", 9),
        )
        style.configure(
            "Review.Treeview.Heading",
            background=COLORS["panel"],
            foreground=COLORS["text_muted"],
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Review.Treeview",
            background=[("selected", COLORS["sync_btn"])],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure(
            "Accuracy.Horizontal.TScale",
            background=COLORS["amber"],
            troughcolor=COLORS["panel_alt"],
            borderwidth=0,
            sliderthickness=14,
        )
        style.configure(
            "AccuracyMuted.Horizontal.TScale",
            background=COLORS["border"],
            troughcolor=COLORS["panel_alt"],
            borderwidth=0,
            sliderthickness=14,
        )

    def _build_ui(self) -> None:
        main = tk.Frame(self.root, bg=COLORS["bg"], padx=14, pady=12)
        main.pack(fill=tk.BOTH, expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2, minsize=395)
        main.rowconfigure(0, weight=1)

        # Left column: eval bar + 8x8 chess board + footer.
        left = tk.Frame(main, bg=COLORS["bg"])
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(1, weight=1)

        self.eval_bar = EvalBarCanvas(left, width=22)
        self.eval_bar.grid(row=0, column=0, sticky="ns", padx=(0, 8))

        self.board_canvas = ChessBoardCanvas(left, size=540)
        self.board_canvas.grid(row=0, column=1, sticky="nsew")

        board_footer = tk.Frame(left, bg=COLORS["bg"], pady=8)
        board_footer.grid(row=1, column=0, columnspan=2, sticky="ew")

        self.turn_label = tk.Label(
            board_footer,
            text="",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
        )
        self.turn_label.pack(side=tk.LEFT)

        self.sync_badge_label = tk.Label(
            board_footer,
            text="",
            bg=COLORS["bg"],
            fg=COLORS["accent"],
            font=("Consolas", 9, "bold"),
            padx=10,
        )
        self.sync_badge_label.pack(side=tk.LEFT)

        color_frame = tk.Frame(board_footer, bg=COLORS["bg"])
        color_frame.pack(side=tk.RIGHT)

        self.your_color_lbl = tk.Label(
            color_frame,
            text="",
            bg=COLORS["bg"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
        )
        self.your_color_lbl.pack(side=tk.LEFT, padx=(0, 6))

        self.white_btn = self._make_button(
            color_frame,
            "White",
            lambda: self._set_player_color("white"),
            padx=10,
            pady=3,
        )
        self.white_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.black_btn = self._make_button(
            color_frame,
            "Black",
            lambda: self._set_player_color("black"),
            padx=10,
            pady=3,
        )
        self.black_btn.pack(side=tk.LEFT)

        # Right column: recommendation card, warning banner, controls, accuracy limiter, tabs.
        right = tk.Frame(main, bg=COLORS["bg"])
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)

        rec_card = tk.Frame(
            right,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=14,
            pady=12,
        )
        rec_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        rec_card.columnconfigure(0, weight=1)

        status_row = tk.Frame(rec_card, bg=COLORS["panel"])
        status_row.grid(row=0, column=0, sticky="ew")

        self.status_dot = tk.Canvas(
            status_row,
            width=10,
            height=10,
            bg=COLORS["panel"],
            highlightthickness=0,
        )
        self.status_dot.pack(side=tk.LEFT, padx=(0, 8))
        self._status_dot_oval = self.status_dot.create_oval(
            1, 1, 9, 9, fill=COLORS["text_muted"], outline=""
        )

        self.status_label = tk.Label(
            status_row,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.depth_label = tk.Label(
            status_row,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
        )
        self.depth_label.pack(side=tk.RIGHT)

        # Quick language buttons (RU / EN / PL) in top-right of recommendation card.
        lang_bar = tk.Frame(status_row, bg=COLORS["panel"])
        lang_bar.pack(side=tk.RIGHT, padx=(0, 8))
        self._lang_btns: dict[str, tk.Button] = {}
        for code in ("ru", "en", "pl"):
            b = self._make_button(
                lang_bar,
                code.upper(),
                lambda c=code: self._set_language(c),
                padx=5,
                pady=1,
                font=("Segoe UI", 8, "bold"),
            )
            b.pack(side=tk.LEFT, padx=1)
            self._lang_btns[code] = b

        move_row = tk.Frame(rec_card, bg=COLORS["panel"], pady=8)
        move_row.grid(row=1, column=0, sticky="ew")

        move_left = tk.Frame(move_row, bg=COLORS["panel"])
        move_left.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.rec_title_lbl = tk.Label(
            move_left,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.rec_title_lbl.pack(anchor="w")

        move_line = tk.Frame(move_left, bg=COLORS["panel"])
        move_line.pack(anchor="w")

        self.best_move_san_label = tk.Label(
            move_line,
            text="--",
            bg=COLORS["panel"],
            fg=COLORS["amber"],
            font=("Segoe UI", 30, "bold"),
        )
        self.best_move_san_label.pack(side=tk.LEFT)

        self.best_move_uci_label = tk.Label(
            move_line,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Consolas", 14, "bold"),
            padx=10,
        )
        self.best_move_uci_label.pack(side=tk.LEFT, anchor="s", pady=(0, 6))

        eval_box = tk.Frame(
            move_row,
            bg=COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=12,
            pady=6,
        )
        eval_box.pack(side=tk.RIGHT, anchor="center")

        self.eval_title_lbl = tk.Label(
            eval_box,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8),
        )
        self.eval_title_lbl.pack()

        self.eval_label = tk.Label(
            eval_box,
            text="0.00",
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 18, "bold"),
            width=6,
        )
        self.eval_label.pack()

        self.pv_label = tk.Label(
            rec_card,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Consolas", 9),
            anchor="w",
            justify=tk.LEFT,
            wraplength=355,
        )
        self.pv_label.grid(row=2, column=0, sticky="ew")

        # Prominent side-by-side accuracy strip: Left = You, Right = Opponent.
        acc_strip = tk.Frame(rec_card, bg=COLORS["panel"], pady=6)
        acc_strip.grid(row=3, column=0, sticky="ew")
        acc_strip.columnconfigure(0, weight=1)
        acc_strip.columnconfigure(1, weight=1)

        you_acc_box = tk.Frame(
            acc_strip,
            bg=COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=10,
            pady=5,
        )
        you_acc_box.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.you_acc_title_lbl = tk.Label(
            you_acc_box,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.you_acc_title_lbl.pack(anchor="w")

        self.you_acc_val_lbl = tk.Label(
            you_acc_box,
            text="--",
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 16, "bold"),
            anchor="w",
        )
        self.you_acc_val_lbl.pack(anchor="w")

        opp_acc_box = tk.Frame(
            acc_strip,
            bg=COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=10,
            pady=5,
        )
        opp_acc_box.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.opp_acc_title_lbl = tk.Label(
            opp_acc_box,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.opp_acc_title_lbl.pack(anchor="w")

        self.opp_acc_val_lbl = tk.Label(
            opp_acc_box,
            text="--",
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 16, "bold"),
            anchor="w",
        )
        self.opp_acc_val_lbl.pack(anchor="w")

        self.detail_label = tk.Label(
            rec_card,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
            anchor="w",
            justify=tk.LEFT,
            wraplength=355,
            pady=2,
        )
        self.detail_label.grid(row=4, column=0, sticky="ew")

        # Missing Stockfish banner (hidden when ready).
        self.engine_banner = tk.Frame(
            right,
            bg=COLORS["danger_bg"],
            highlightthickness=1,
            highlightbackground=COLORS["danger"],
            padx=12,
            pady=8,
        )
        self.engine_banner_label = tk.Label(
            self.engine_banner,
            text="",
            bg=COLORS["danger_bg"],
            fg="#FFD7D5",
            font=("Segoe UI", 9),
            anchor="w",
            justify=tk.LEFT,
            wraplength=355,
        )
        self.engine_banner_label.pack(fill=tk.X, pady=(0, 6))

        self.browse_sf_banner_btn = self._make_button(
            self.engine_banner,
            "",
            self._browse_stockfish,
            bg=COLORS["danger"],
            hover_bg="#E26460",
            fg="#FFFFFF",
            padx=10,
            pady=4,
        )
        self.browse_sf_banner_btn.pack(anchor="w")

        # Controls grid
        controls = tk.Frame(right, bg=COLORS["bg"])
        controls.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)

        self.start_btn = self._make_button(
            controls,
            "",
            self._toggle_capture,
            bg=COLORS["accent"],
            hover_bg=COLORS["accent_hover"],
            fg="#FFFFFF",
            font=("Segoe UI", 11, "bold"),
            pady=8,
        )
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 6))

        self.mini_mode_btn = self._make_button(
            controls,
            "",
            self._enter_mini_mode,
            bg="#343D4B",
            hover_bg="#424E60",
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            pady=8,
        )
        self.mini_mode_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 6))

        self.select_region_btn = self._make_button(
            controls, "", self._start_region_selection, pady=6
        )
        self.select_region_btn.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(0, 6))

        self.coords_btn = self._make_button(
            controls, "", self._open_region_coords_dialog, pady=6
        )
        self.coords_btn.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(0, 6))

        self.undo_btn = self._make_button(controls, "", self._undo_move, pady=6)
        self.undo_btn.grid(row=2, column=0, sticky="ew", padx=(0, 4), pady=(0, 6))

        self.manual_btn = self._make_button(
            controls, "", self._open_manual_input_dialog, pady=6
        )
        self.manual_btn.grid(row=2, column=1, sticky="ew", padx=(4, 0), pady=(0, 6))

        self.live_sync_btn = self._make_button(
            controls,
            "",
            self._sync_with_screen_now,
            bg=COLORS["sync_btn"],
            hover_bg=COLORS["sync_btn_hover"],
            fg="#FFFFFF",
            pady=6,
        )
        self.live_sync_btn.grid(row=3, column=0, sticky="ew", padx=(0, 4), pady=(0, 6))

        self.analyse_now_btn = self._make_button(
            controls, "", self._trigger_analysis_now, pady=6
        )
        self.analyse_now_btn.grid(row=3, column=1, sticky="ew", padx=(4, 0), pady=(0, 6))

        self.new_game_btn = self._make_button(controls, "", self._new_game, pady=6)
        self.new_game_btn.grid(row=4, column=0, sticky="ew", padx=(0, 4))

        self.review_btn = self._make_button(
            controls,
            "",
            self._open_review_window,
            bg="#343D4B",
            hover_bg="#424E60",
            fg="#FFFFFF",
            pady=6,
        )
        self.review_btn.grid(row=4, column=1, sticky="ew", padx=(4, 0))

        self.masker_overlay_btn = self._make_button(
            controls,
            "",
            self._toggle_masking_overlay,
            bg="#2B4257",
            hover_bg="#365470",
            fg="#FFFFFF",
            pady=5,
        )
        self.masker_overlay_btn.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(6, 0))

        # Компактная карточка настройки функции ослабления точности (тумблер + ползунок 0-100%)
        self.acc_limit_card = tk.Frame(
            right,
            bg=COLORS["panel"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            padx=10,
            pady=7,
        )
        self.acc_limit_card.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        self.acc_limit_card.columnconfigure(0, weight=1)

        acc_top_row = tk.Frame(self.acc_limit_card, bg=COLORS["panel"])
        acc_top_row.grid(row=0, column=0, sticky="ew")

        self.acc_toggle_btn = self._make_button(
            acc_top_row,
            "",
            self._toggle_accuracy_limit,
            bg=COLORS["btn"],
            hover_bg=COLORS["btn_hover"],
            fg=COLORS["text"],
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
        )
        self.acc_toggle_btn.pack(side=tk.LEFT)

        self.acc_mode_badge_lbl = tk.Label(
            acc_top_row,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Consolas", 9, "bold"),
        )
        self.acc_mode_badge_lbl.pack(side=tk.RIGHT)

        acc_slider_row = tk.Frame(self.acc_limit_card, bg=COLORS["panel"], pady=4)
        acc_slider_row.grid(row=1, column=0, sticky="ew")
        acc_slider_row.columnconfigure(1, weight=1)

        self.acc_slider_title_lbl = tk.Label(
            acc_slider_row,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8),
        )
        self.acc_slider_title_lbl.grid(row=0, column=0, sticky="w", padx=(0, 8))

        self.acc_slider = ttk.Scale(
            acc_slider_row,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.acc_limit_percent_var,
            command=self._on_accuracy_slider_drag,
        )
        self.acc_slider.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        self.acc_slider.bind("<ButtonRelease-1>", self._on_accuracy_slider_commit)
        self.acc_slider.bind("<KeyRelease>", self._on_accuracy_slider_commit)

        self.acc_slider_val_lbl = tk.Label(
            acc_slider_row,
            text=f"{self.config.accuracy_limit_percent}%",
            bg=COLORS["panel"],
            fg=COLORS["amber"],
            font=("Consolas", 10, "bold"),
            width=5,
            anchor="e",
        )
        self.acc_slider_val_lbl.grid(row=0, column=2, sticky="e")

        self.acc_hint_lbl = tk.Label(
            self.acc_limit_card,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8),
            anchor="w",
            justify=tk.LEFT,
            wraplength=355,
        )
        self.acc_hint_lbl.grid(row=2, column=0, sticky="ew")

        # Tabs: History & Settings
        self.tabs = ttk.Notebook(right)
        self.tabs.grid(row=4, column=0, sticky="nsew")

        self.history_tab = tk.Frame(self.tabs, bg=COLORS["panel"], padx=10, pady=8)
        self.settings_tab = tk.Frame(self.tabs, bg=COLORS["panel"], padx=10, pady=8)
        self.tabs.add(self.history_tab, text="")
        self.tabs.add(self.settings_tab, text="")

        self._build_history_tab(self.history_tab)
        self._build_settings_tab(self.settings_tab)
        self._update_color_buttons()
        self._update_lang_buttons()

    def _build_history_tab(self, parent: tk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(1, weight=1)

        region_bar = tk.Frame(parent, bg=COLORS["panel"])
        region_bar.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.region_lbl = tk.Label(
            region_bar,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
        )
        self.region_lbl.pack(side=tk.LEFT)

        self.region_info_label = tk.Label(
            region_bar,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Consolas", 9),
        )
        self.region_info_label.pack(side=tk.LEFT, padx=(6, 0))

        self.sync_btn = self._make_button(
            region_bar,
            "",
            self._resync_reference_frame,
            padx=8,
            pady=2,
            font=("Segoe UI", 8),
        )
        self.sync_btn.pack(side=tk.RIGHT)

        text_wrap = tk.Frame(
            parent,
            bg=COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        text_wrap.grid(row=1, column=0, sticky="nsew")
        text_wrap.columnconfigure(0, weight=1)
        text_wrap.rowconfigure(0, weight=1)

        self.history_text = tk.Text(
            text_wrap,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 10),
            relief=tk.FLAT,
            state=tk.DISABLED,
            wrap=tk.WORD,
            padx=8,
            pady=6,
            height=6,
        )
        self.history_text.grid(row=0, column=0, sticky="nsew")

        scroll = ttk.Scrollbar(text_wrap, orient=tk.VERTICAL, command=self.history_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.history_text.configure(yscrollcommand=scroll.set)

    def _build_settings_tab(self, parent: tk.Frame) -> None:
        parent.columnconfigure(1, weight=1)

        self.sf_path_var = tk.StringVar(value=self.config.stockfish_path)
        self.threads_var = tk.StringVar(value=str(self.config.threads))
        self.hash_var = tk.StringVar(value=str(self.config.hash_mb))
        self.movetime_var = tk.StringVar(value=str(self.config.movetime_ms))
        self.poll_var = tk.StringVar(value=str(self.config.poll_interval_ms))
        self.threshold_var = tk.StringVar(value=f"{self.config.frame_diff_threshold:.1f}")
        self.confirm_var = tk.StringVar(value=str(self.config.confirm_frames))

        self.sf_lbl = tk.Label(
            parent,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 9),
        )
        self.sf_lbl.grid(row=0, column=0, sticky="w", pady=(0, 6))

        sf_row = tk.Frame(parent, bg=COLORS["panel"])
        sf_row.grid(row=0, column=1, sticky="ew", pady=(0, 6))
        sf_row.columnconfigure(0, weight=1)

        self._make_entry(sf_row, self.sf_path_var).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self._make_button(sf_row, "...", self._browse_stockfish, padx=8, pady=2).grid(
            row=0, column=1
        )

        fields_box = tk.Frame(parent, bg=COLORS["panel"])
        fields_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 8))
        fields_box.columnconfigure(1, weight=1)
        fields_box.columnconfigure(3, weight=1)

        self._settings_labels: dict[str, tk.Label] = {}
        grid_fields = [
            ("lbl_movetime", self.movetime_var, "lbl_threads", self.threads_var),
            ("lbl_hash", self.hash_var, "lbl_poll", self.poll_var),
            ("lbl_threshold", self.threshold_var, "lbl_confirm", self.confirm_var),
        ]

        for idx, (k1, v1, k2, v2) in enumerate(grid_fields):
            lbl1 = tk.Label(
                fields_box,
                text="",
                bg=COLORS["panel"],
                fg=COLORS["text_muted"],
                font=("Segoe UI", 8),
            )
            lbl1.grid(row=idx, column=0, sticky="w", padx=(0, 4), pady=3)
            self._settings_labels[k1] = lbl1
            self._make_entry(fields_box, v1, width=8).grid(
                row=idx, column=1, sticky="ew", padx=(0, 10), pady=3
            )

            lbl2 = tk.Label(
                fields_box,
                text="",
                bg=COLORS["panel"],
                fg=COLORS["text_muted"],
                font=("Segoe UI", 8),
            )
            lbl2.grid(row=idx, column=2, sticky="w", padx=(0, 4), pady=3)
            self._settings_labels[k2] = lbl2
            self._make_entry(fields_box, v2, width=8).grid(
                row=idx, column=3, sticky="ew", pady=3
            )

        self.save_settings_btn = self._make_button(
            parent,
            "",
            self._apply_settings,
            bg=COLORS["accent"],
            hover_bg=COLORS["accent_hover"],
            fg="#FFFFFF",
            pady=5,
        )
        self.save_settings_btn.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        self.low_pc_btn = self._make_button(
            parent,
            "",
            self._apply_low_pc_preset,
            bg=COLORS["panel_alt"],
            hover_bg=COLORS["btn_hover"],
            fg=COLORS["text"],
            font=("Segoe UI", 8, "bold"),
            pady=4,
        )
        self.low_pc_btn.grid(row=3, column=0, columnspan=2, sticky="ew")

    # ------------------------------------------------------------------
    # Mini HUD (always-on-top compact floating window for single monitor)
    # ------------------------------------------------------------------
    def _enter_mini_mode(self) -> None:
        if self._mini_win is not None and self._mini_win.winfo_exists():
            self._mini_win.lift()
            return

        self.root.withdraw()

        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=COLORS["border"])

        w = 316
        h = 532 if self._mini_board_visible else 242
        if self.config.mini_x is not None and self.config.mini_y is not None:
            pos_x, pos_y = self.config.mini_x, self.config.mini_y
        else:
            screen_w = self.root.winfo_screenwidth()
            pos_x = max(16, screen_w - w - 24)
            pos_y = 64
        win.geometry(f"{w}x{h}+{pos_x}+{pos_y}")

        inner = tk.Frame(win, bg=COLORS["panel"], padx=10, pady=8)
        inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        # Draggable header bar
        header = tk.Frame(inner, bg=COLORS["panel_alt"], padx=6, pady=3, cursor="fleur")
        header.pack(fill=tk.X, pady=(0, 6))

        self._mini_title_lbl = tk.Label(
            header,
            text=self._t("mini_title"),
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8, "bold"),
            cursor="fleur",
        )
        self._mini_title_lbl.pack(side=tk.LEFT)

        self._mini_sync_lbl = tk.Label(
            header,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["accent"],
            font=("Consolas", 8, "bold"),
            padx=6,
            cursor="fleur",
        )
        self._mini_sync_lbl.pack(side=tk.LEFT)

        close_x = tk.Button(
            header,
            text="x",
            command=self._on_close,
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            activebackground=COLORS["danger"],
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            font=("Segoe UI", 8, "bold"),
            padx=5,
            cursor="hand2",
        )
        close_x.pack(side=tk.RIGHT)

        expand_top = tk.Button(
            header,
            text="[]",
            command=self._exit_mini_mode,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["btn_hover"],
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            font=("Consolas", 8, "bold"),
            padx=5,
            cursor="hand2",
        )
        expand_top.pack(side=tk.RIGHT, padx=(0, 2))

        for drag_widget in (header, self._mini_title_lbl, self._mini_sync_lbl):
            drag_widget.bind("<ButtonPress-1>", self._on_mini_drag_start)
            drag_widget.bind("<B1-Motion>", self._on_mini_drag_motion)
            drag_widget.bind("<ButtonRelease-1>", self._on_mini_drag_end)

        # Status line + quick White/Black side switcher
        st_row = tk.Frame(inner, bg=COLORS["panel"])
        st_row.pack(fill=tk.X)

        self._mini_dot = tk.Canvas(
            st_row, width=8, height=8, bg=COLORS["panel"], highlightthickness=0
        )
        self._mini_dot.pack(side=tk.LEFT, padx=(0, 6))
        self._mini_dot_oval = self._mini_dot.create_oval(
            1, 1, 7, 7, fill=COLORS["text_muted"], outline=""
        )

        self._mini_status_lbl = tk.Label(
            st_row,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self._mini_status_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self._mini_black_btn = self._make_button(
            st_row,
            self._t("black"),
            lambda: self._set_player_color("black"),
            font=("Segoe UI", 7, "bold"),
            padx=5,
            pady=1,
        )
        self._mini_black_btn.pack(side=tk.RIGHT, padx=(2, 0))

        self._mini_white_btn = self._make_button(
            st_row,
            self._t("white"),
            lambda: self._set_player_color("white"),
            font=("Segoe UI", 7, "bold"),
            padx=5,
            pady=1,
        )
        self._mini_white_btn.pack(side=tk.RIGHT)

        # Main move + eval row
        mid = tk.Frame(inner, bg=COLORS["panel"], pady=4)
        mid.pack(fill=tk.X)

        self._mini_move_san = tk.Label(
            mid,
            text=self.best_move_san_label.cget("text"),
            bg=COLORS["panel"],
            fg=COLORS["amber"],
            font=("Segoe UI", 22, "bold"),
        )
        self._mini_move_san.pack(side=tk.LEFT)

        self._mini_move_uci = tk.Label(
            mid,
            text=self.best_move_uci_label.cget("text"),
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Consolas", 11, "bold"),
            padx=6,
        )
        self._mini_move_uci.pack(side=tk.LEFT, anchor="s", pady=(0, 4))

        self._mini_eval = tk.Label(
            mid,
            text=self.eval_label.cget("text"),
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 13, "bold"),
            padx=8,
            pady=3,
        )
        self._mini_eval.pack(side=tk.RIGHT)

        # Dedicated accuracy bar in Mini HUD (Left = You, Right = Opponent)
        acc_hud = tk.Frame(inner, bg=COLORS["panel_alt"], padx=6, pady=2)
        acc_hud.pack(fill=tk.X, pady=(0, 4))

        self._mini_you_acc = tk.Label(
            acc_hud,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self._mini_you_acc.pack(side=tk.LEFT)

        self._mini_opp_acc = tk.Label(
            acc_hud,
            text="",
            bg=COLORS["panel_alt"],
            fg=COLORS["text_muted"],
            font=("Consolas", 9, "bold"),
            anchor="e",
        )
        self._mini_opp_acc.pack(side=tk.RIGHT)

        # Компактная строка управления ослаблением точности прямо в Mini HUD
        acc_lim_hud = tk.Frame(inner, bg=COLORS["panel"], pady=2)
        acc_lim_hud.pack(fill=tk.X, pady=(0, 3))

        self._mini_acc_toggle_btn = self._make_button(
            acc_lim_hud,
            "",
            self._toggle_accuracy_limit,
            bg=COLORS["btn"],
            hover_bg=COLORS["btn_hover"],
            fg=COLORS["text_muted"],
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=2,
        )
        self._mini_acc_toggle_btn.pack(side=tk.LEFT, padx=(0, 6))

        self._mini_acc_slider = ttk.Scale(
            acc_lim_hud,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.acc_limit_percent_var,
            command=self._on_accuracy_slider_drag,
        )
        self._mini_acc_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._mini_acc_slider.bind("<ButtonRelease-1>", self._on_accuracy_slider_commit)
        self._mini_acc_slider.bind("<KeyRelease>", self._on_accuracy_slider_commit)

        # Компактная панель адаптивной маскировки Chess.com прямо в Mini HUD
        self._mini_masker_panel = MaskingControlsPanel(
            inner,
            lang=self.lang,
            enabled=bool(self.config.masker_enabled),
            accuracy_gap=int(self.config.masker_accuracy_gap),
            on_toggle=self._toggle_chess_com_masker,
            on_gap_change=self._set_masker_accuracy_gap,
            on_open_opponent_dialog=self._open_opponent_stats_dialog,
            compact_header=True,
            bg=COLORS["panel"],
        )
        self._mini_masker_panel.pack(fill=tk.X, pady=(2, 2))
        self._mini_masker_panel.bind(
            "<<MaskingExpandedChanged>>",
            lambda _e: self._resize_mini_hud(),
        )

        # Two-row quick controls bar (fits cleanly at all Windows DPI scales)
        btn_bar = tk.Frame(inner, bg=COLORS["panel"])
        btn_bar.pack(fill=tk.X, pady=(4, 0))
        btn_bar.columnconfigure(0, weight=1)
        btn_bar.columnconfigure(1, weight=1)
        btn_bar.columnconfigure(2, weight=1)

        self._mini_start_btn = self._make_button(
            btn_bar,
            self._t("btn_pause") if self._capture_running.is_set() else self._t("btn_start"),
            self._toggle_capture,
            bg=COLORS["amber"] if self._capture_running.is_set() else COLORS["accent"],
            hover_bg=COLORS["amber_hover"] if self._capture_running.is_set() else COLORS["accent_hover"],
            fg="#18150D" if self._capture_running.is_set() else "#FFFFFF",
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2), pady=(0, 3))

        self._mini_region_btn = self._make_button(
            btn_bar,
            self._t("btn_mini_region"),
            self._start_region_selection,
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_region_btn.grid(row=0, column=1, sticky="ew", padx=2, pady=(0, 3))

        self._mini_sync_btn = self._make_button(
            btn_bar,
            self._t("btn_mini_sync"),
            self._sync_with_screen_now,
            bg=COLORS["sync_btn"],
            hover_bg=COLORS["sync_btn_hover"],
            fg="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_sync_btn.grid(row=0, column=2, sticky="ew", padx=(2, 0), pady=(0, 3))

        self._mini_board_btn = self._make_button(
            btn_bar,
            self._t("btn_mini_board"),
            self._toggle_mini_board,
            bg=COLORS["accent"] if self._mini_board_visible else COLORS["btn"],
            hover_bg=COLORS["accent_hover"] if self._mini_board_visible else COLORS["btn_hover"],
            fg="#FFFFFF" if self._mini_board_visible else COLORS["text"],
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_board_btn.grid(row=1, column=0, sticky="ew", padx=(0, 2))

        self._mini_new_btn = self._make_button(
            btn_bar,
            self._t("btn_mini_new"),
            self._new_game,
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_new_btn.grid(row=1, column=1, sticky="ew", padx=2)

        self._mini_expand_btn = self._make_button(
            btn_bar,
            self._t("btn_mini_expand"),
            self._exit_mini_mode,
            font=("Segoe UI", 8, "bold"),
            padx=4,
            pady=3,
        )
        self._mini_expand_btn.grid(row=1, column=2, sticky="ew", padx=(2, 0))

        # Compact 8x8 board inside Mini HUD (visible by default, toggleable with Board button)
        self._mini_board_frame = tk.Frame(inner, bg=COLORS["panel"], pady=6)
        self._mini_board_canvas = ChessBoardCanvas(self._mini_board_frame, size=274)
        self._mini_board_canvas.pack()
        if self._mini_board_visible:
            self._mini_board_frame.pack(fill=tk.BOTH, expand=True)

        self._mini_win = win
        self._mini_win.update_idletasks()
        self._sync_mini_hud()
        self._refresh_board_view()

    def _resize_mini_hud(self) -> None:
        """Динамически пересчитывает высоту Mini HUD с учётом раскрытой панели маскировки и доски."""
        if self._mini_win is None or not self._mini_win.winfo_exists():
            return
        self._mini_win.update_idletasks()
        x = self._mini_win.winfo_x()
        y = self._mini_win.winfo_y()
        self._mini_win.geometry(f"316x532+{x}+{y}")
        req_h = max(250, self._mini_win.winfo_reqheight())
        if not self._mini_board_visible:
            # В скрытом состоянии учитываем высоту без фрейма доски.
            req_h = min(req_h, 420)
        self._mini_win.geometry(f"316x{req_h}+{x}+{y}")

    def _toggle_mini_board(self) -> None:
        if self._mini_win is None or not self._mini_win.winfo_exists():
            return
        self._mini_board_visible = not self._mini_board_visible
        self.config.mini_board_visible = self._mini_board_visible
        save_config(self.config, DEFAULT_CONFIG_PATH)
        if self._mini_board_visible:
            self._mini_board_frame.pack(fill=tk.BOTH, expand=True)
        else:
            self._mini_board_frame.pack_forget()
        self._resize_mini_hud()
        self._mini_win.update_idletasks()
        self._sync_mini_hud()
        self._refresh_board_view()

    def _exit_mini_mode(self) -> None:
        if self._mini_win is not None and self._mini_win.winfo_exists():
            self.config.mini_x = self._mini_win.winfo_x()
            self.config.mini_y = self._mini_win.winfo_y()
            save_config(self.config, DEFAULT_CONFIG_PATH)
            self._mini_win.destroy()
        self._mini_win = None
        self._mini_board_canvas = None
        self._mini_masker_panel = None
        self.root.deiconify()
        self.root.lift()
        if self._masker_overlay_visible:
            if self._masker_win is not None and self._masker_win.winfo_exists():
                self._masker_win.deiconify()
                self._masker_win.lift()
            else:
                self._show_masking_overlay()

    def _on_mini_drag_start(self, event: tk.Event) -> None:
        self._mini_drag_x = event.x_root - (self._mini_win.winfo_x() if self._mini_win else 0)
        self._mini_drag_y = event.y_root - (self._mini_win.winfo_y() if self._mini_win else 0)

    def _on_mini_drag_motion(self, event: tk.Event) -> None:
        if self._mini_win is None or not self._mini_win.winfo_exists():
            return
        nx = event.x_root - self._mini_drag_x
        ny = event.y_root - self._mini_drag_y
        self._mini_win.geometry(f"+{nx}+{ny}")

    def _on_mini_drag_end(self, _event: tk.Event) -> None:
        if self._mini_win is None or not self._mini_win.winfo_exists():
            return
        self.config.mini_x = self._mini_win.winfo_x()
        self.config.mini_y = self._mini_win.winfo_y()
        save_config(self.config, DEFAULT_CONFIG_PATH)

    def _sync_mini_hud(self) -> None:
        if self._mini_win is None or not self._mini_win.winfo_exists():
            return
        self._mini_title_lbl.configure(text=self._t("mini_title"))
        self._mini_status_lbl.configure(text=self._t(self._status_key))
        self._mini_dot.itemconfigure(
            self._mini_dot_oval, fill=self._status_dot_color(self._status_key)
        )
        self._mini_move_san.configure(text=self.best_move_san_label.cget("text"))
        self._mini_move_uci.configure(text=self.best_move_uci_label.cget("text"))
        self._mini_eval.configure(text=self.eval_label.cget("text"))
        is_white = self.config.player_color == "white"
        you_sum = self.review_tracker.get_side_summary(is_white)
        opp_sum = self.review_tracker.get_side_summary(not is_white)
        you_txt = f"{you_sum.accuracy:.1f}%" if you_sum.accuracy is not None else "--"
        opp_txt = f"{opp_sum.accuracy:.1f}%" if opp_sum.accuracy is not None else "--"
        self._mini_you_acc.configure(
            text=f"{self._t('accuracy_you_hud')}: {you_txt}",
            fg=self._accuracy_color(you_sum.accuracy),
        )
        self._mini_opp_acc.configure(
            text=f"{self._t('accuracy_opp_hud')}: {opp_txt}",
            fg=self._accuracy_color(opp_sum.accuracy),
        )

        sync_color = (
            COLORS["accent"]
            if self._last_sync_matched >= 64
            else (COLORS["amber"] if self._last_sync_matched >= 62 else COLORS["danger"])
        )
        self._mini_sync_lbl.configure(text=f"{self._last_sync_matched}/64", fg=sync_color)

        running = self._capture_running.is_set()
        bg = COLORS["amber"] if running else COLORS["accent"]
        hover = COLORS["amber_hover"] if running else COLORS["accent_hover"]
        fg = "#18150D" if running else "#FFFFFF"
        self._mini_start_btn.configure(
            text=self._t("btn_pause") if running else self._t("btn_start"),
            bg=bg,
            activebackground=hover,
            fg=fg,
        )
        self._mini_start_btn.bind("<Enter>", lambda _e, h=hover: self._mini_start_btn.configure(bg=h))
        self._mini_start_btn.bind("<Leave>", lambda _e, b=bg: self._mini_start_btn.configure(bg=b))
        self._mini_region_btn.configure(text=self._t("btn_mini_region"))
        self._mini_sync_btn.configure(text=self._t("btn_mini_sync"))
        self._mini_new_btn.configure(text=self._t("btn_mini_new"))
        self._mini_expand_btn.configure(text=self._t("btn_mini_expand"))
        b_bg = COLORS["accent"] if self._mini_board_visible else COLORS["btn"]
        b_hv = COLORS["accent_hover"] if self._mini_board_visible else COLORS["btn_hover"]
        b_fg = "#FFFFFF" if self._mini_board_visible else COLORS["text"]
        self._mini_board_btn.configure(
            text=self._t("btn_mini_board"), bg=b_bg, activebackground=b_hv, fg=b_fg
        )
        self._mini_board_btn.bind("<Enter>", lambda _e, h=b_hv: self._mini_board_btn.configure(bg=h))
        self._mini_board_btn.bind("<Leave>", lambda _e, b=b_bg: self._mini_board_btn.configure(bg=b))

        is_white_side = self.config.player_color == "white"
        w_bg = COLORS["accent"] if is_white_side else COLORS["btn"]
        w_fg = "#FFFFFF" if is_white_side else COLORS["text_muted"]
        bl_bg = COLORS["accent"] if not is_white_side else COLORS["btn"]
        bl_fg = "#FFFFFF" if not is_white_side else COLORS["text_muted"]
        self._mini_white_btn.configure(text=self._t("white"), bg=w_bg, fg=w_fg)
        self._mini_white_btn.bind("<Leave>", lambda _e, b=w_bg: self._mini_white_btn.configure(bg=b))
        self._mini_black_btn.configure(text=self._t("black"), bg=bl_bg, fg=bl_fg)
        self._mini_black_btn.bind("<Leave>", lambda _e, b=bl_bg: self._mini_black_btn.configure(bg=b))
        self._refresh_accuracy_limit_controls()
        self._refresh_masking_ui()

    # ------------------------------------------------------------------
    # Chess.com Adaptive Masking (мини-окно поверх доски + интеграция)
    # ------------------------------------------------------------------
    def _build_masker_settings(self) -> ChessComMaskerSettings:
        """Формирует текущие настройки адаптивной маскировки под Chess.com."""
        return ChessComMaskerSettings(
            enabled=bool(self.config.masker_enabled),
            accuracy_gap=int(self.config.masker_accuracy_gap),
            max_brilliant_moves=int(self.config.masker_max_brilliant),
        )

    def _build_external_opponent_stats(self) -> SideGameStats | None:
        """Возвращает внешние/ручные ориентиры соперника (API или ручной ввод), если заданы."""
        has_manual = (
            self.config.opponent_manual_accuracy is not None
            or self.config.opponent_manual_rating is not None
            or self.config.opponent_manual_best_moves is not None
        )
        if not has_manual and not self.config.opponent_username:
            return None
        return SideGameStats(
            accuracy=self.config.opponent_manual_accuracy,
            game_rating=self.config.opponent_manual_rating,
            elo=self.config.opponent_manual_rating,
            best_moves=self.config.opponent_manual_best_moves or 0,
            username=self.config.opponent_username,
            source="manual" if has_manual else "api",
        )

    def _build_opponent_and_player_stats(self) -> tuple[SideGameStats, SideGameStats]:
        """Собирает объединённую статистику противника и игрока в формате Chess.com."""
        is_white = self.config.player_color == "white"
        ext_opp = self._build_external_opponent_stats()
        opp_prior = (
            ext_opp.game_rating
            if (ext_opp is not None and ext_opp.game_rating is not None)
            else (ext_opp.elo if ext_opp is not None else None)
        )
        live_opp = self.review_tracker.get_side_stats(not is_white, prior_rating=opp_prior)
        live_plr = self.review_tracker.get_side_stats(is_white)
        opp_stats = blend_live_and_external_stats(live_opp, ext_opp)
        return opp_stats, live_plr

    def _show_masking_overlay(self) -> None:
        """Открывает компактное плавающее мини-окно маскировки поверх доски."""
        if self._mini_win is not None and self._mini_win.winfo_exists():
            return
        if self._masker_win is not None and self._masker_win.winfo_exists():
            self._masker_win.deiconify()
            self._masker_win.lift()
            self._refresh_masking_ui()
            return

        win = MaskingMiniWindow(
            master=self.root,
            lang=self.lang,
            enabled=bool(self.config.masker_enabled),
            accuracy_gap=int(self.config.masker_accuracy_gap),
            on_toggle=self._toggle_chess_com_masker,
            on_gap_change=self._set_masker_accuracy_gap,
            on_open_opponent_dialog=self._open_opponent_stats_dialog,
            on_close=self._on_masker_overlay_closed,
            on_moved=self._on_masker_overlay_moved,
            initial_x=self.config.masker_overlay_x,
            initial_y=self.config.masker_overlay_y,
        )
        self._masker_win = win
        self._masker_overlay_visible = True
        self.config.masker_overlay_visible = True
        if not self._masker_manually_positioned:
            self.root.update_idletasks()
            win.position_over_board(self.board_canvas)
        self._refresh_masking_ui()

    def _hide_masking_overlay(self) -> None:
        """Скрывает плавающее мини-окно маскировки."""
        self._masker_overlay_visible = False
        self.config.masker_overlay_visible = False
        save_config(self.config, DEFAULT_CONFIG_PATH)
        if self._masker_win is not None and self._masker_win.winfo_exists():
            self._masker_win.destroy()
        self._masker_win = None
        self._refresh_masking_ui()

    def _toggle_masking_overlay(self) -> None:
        if self._masker_win is not None and self._masker_win.winfo_exists():
            self._hide_masking_overlay()
        else:
            self._masker_overlay_visible = True
            self.config.masker_overlay_visible = True
            save_config(self.config, DEFAULT_CONFIG_PATH)
            self._show_masking_overlay()

    def _on_masker_overlay_closed(self) -> None:
        self._hide_masking_overlay()

    def _on_masker_overlay_moved(self, x: int, y: int) -> None:
        self._masker_manually_positioned = True
        self.config.masker_overlay_x = int(x)
        self.config.masker_overlay_y = int(y)
        save_config(self.config, DEFAULT_CONFIG_PATH)

    def _on_root_configure(self, event: tk.Event) -> None:
        """При перемещении главного окна удерживает плавающее мини-окно поверх доски."""
        if event.widget is not self.root:
            return
        if (
            self._masker_win is not None
            and self._masker_win.winfo_exists()
            and not self._masker_manually_positioned
            and self.root.state() != "iconic"
        ):
            self._masker_win.position_over_board(self.board_canvas)

    def _toggle_chess_com_masker(self) -> None:
        """Включает или выключает режим адаптивной маскировки под Chess.com."""
        self.config.masker_enabled = not bool(self.config.masker_enabled)
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._refresh_masking_ui()
        self._notify_masker_changed()

    def _set_masker_accuracy_gap(self, gap: int) -> None:
        """Устанавливает выбранный разрыв точности с противником (+2%, +5%, +10%)."""
        self.config.masker_accuracy_gap = int(gap)
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._refresh_masking_ui()
        self._notify_masker_changed()

    def _open_opponent_stats_dialog(self) -> None:
        """Открывает компактный диалог загрузки/ввода статистики соперника (API или вручную)."""
        parent = self._active_parent()
        opp_stats, _ = self._build_opponent_and_player_stats()
        OpponentStatsDialog(
            parent=parent,
            lang=self.lang,
            current_username=self.config.opponent_username,
            current_manual_acc=self.config.opponent_manual_accuracy,
            current_manual_rating=self.config.opponent_manual_rating,
            current_manual_best=self.config.opponent_manual_best_moves,
            live_opp_stats=opp_stats,
            on_apply=self._apply_opponent_stats,
        )

    def _apply_opponent_stats(
        self,
        username: str,
        manual_acc: float | None,
        manual_rating: int | None,
        manual_best: int | None,
    ) -> None:
        """Сохраняет полученные от пользователя или из PubAPI параметры соперника."""
        self.config.opponent_username = username.strip()
        self.config.opponent_manual_accuracy = manual_acc
        self.config.opponent_manual_rating = manual_rating
        self.config.opponent_manual_best_moves = manual_best
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._refresh_masking_ui()
        if self._engine_ready and self.tracker.is_player_turn() and not self.tracker.is_game_over():
            self._request_engine_analysis(manual=self._manual_analysis_requested)

    def _refresh_masking_ui(self) -> None:
        """Синхронизирует статус во всех виджетах маскировки (оверлей, Mini HUD, главная кнопка)."""
        opp_stats, plr_stats = self._build_opponent_and_player_stats()
        masker_cfg = self._build_masker_settings()
        cur_rat, target_rat, br_used, br_max = self.chess_com_masker.compute_status_summary(
            opponent_stats=opp_stats,
            player_stats=plr_stats,
            settings=masker_cfg,
        )

        badge_parts: list[str] = []
        if self.config.opponent_username:
            badge_parts.append(f"@{self.config.opponent_username}")
        if self.config.opponent_manual_accuracy is not None:
            badge_parts.append(f"{self.config.opponent_manual_accuracy:.0f}%")
        if self.config.opponent_manual_rating is not None:
            badge_parts.append(f"R{self.config.opponent_manual_rating}")
        opp_badge = " · ".join(badge_parts) if badge_parts else None

        if self._masker_win is not None and self._masker_win.winfo_exists():
            self._masker_win.update_state(
                enabled=bool(self.config.masker_enabled),
                accuracy_gap=int(self.config.masker_accuracy_gap),
                current_rating=cur_rat,
                target_rating=target_rat,
                brilliant_used=br_used,
                brilliant_max=br_max,
                player_best=plr_stats.best_moves,
                opponent_best=opp_stats.best_moves,
                opponent_badge=opp_badge,
            )

        if self._mini_masker_panel is not None and self._mini_masker_panel.winfo_exists():
            self._mini_masker_panel.update_state(
                enabled=bool(self.config.masker_enabled),
                accuracy_gap=int(self.config.masker_accuracy_gap),
                current_rating=cur_rat,
                target_rating=target_rat,
                brilliant_used=br_used,
                brilliant_max=br_max,
                player_best=plr_stats.best_moves,
                opponent_best=opp_stats.best_moves,
                opponent_badge=opp_badge,
            )

        if hasattr(self, "masker_overlay_btn"):
            shown = self._masker_win is not None and self._masker_win.winfo_exists()
            prefix = "● " if shown else "○ "
            self.masker_overlay_btn.configure(text=f"{prefix}{self._t('masker_btn_overlay_show')}")

    def _notify_masker_changed(self) -> None:
        """Перезапускает анализ хода при изменении настроек адаптивной маскировки."""
        state_text = (
            f"{self._t('masker_toggle_on')} (+{self.config.masker_accuracy_gap}%)"
            if self.config.masker_enabled
            else self._t("masker_toggle_off")
        )
        self.detail_label.configure(text=state_text)
        if self._engine_ready and self.tracker.is_player_turn() and not self.tracker.is_game_over():
            self._request_engine_analysis(manual=self._manual_analysis_requested)

    def _format_masker_detail(self, res: AnalysisResult, san: str) -> str:
        """Формирует понятное пользователю пояснение выбора маскированного хода."""
        cls_key = f"cls_{res.masker_classification or 'best'}"
        cls_label = self._t(cls_key)
        reason = res.masker_reason or ""
        gap = self.config.masker_accuracy_gap
        target_acc = f"{res.masker_target_accuracy:.1f}" if res.masker_target_accuracy is not None else "--"
        best_san = res.best_move_san or "--"

        if reason in ("rating_cooling_top5", "rating_cooling_deep"):
            return self._t("masker_reason_rating_cooling", san=san, cls=cls_label, best=best_san)
        if reason == "brilliant_limit_replaced":
            return self._t("masker_reason_brilliant", san=san, cls=cls_label)
        if reason == "best_parity_excellent":
            return self._t("masker_reason_best_parity", san=san, cls=cls_label)
        if reason == "anti_sterile_inaccuracy":
            return self._t("masker_reason_inaccuracy", san=san, cls=cls_label)
        if res.masker_applied:
            return self._t("masker_reason_accuracy_gap", gap=gap, san=san, cls=cls_label, target=target_acc)
        return self._t("masker_reason_optimal", gap=gap, san=san, cls=cls_label)

    # ------------------------------------------------------------------
    # Accuracy Limiter controls (тумблер + ползунок 0..100%)
    # ------------------------------------------------------------------
    def _toggle_accuracy_limit(self) -> None:
        """Включает или выключает режим ослабления точности."""
        new_state = not bool(self.config.accuracy_limit_enabled)
        self.config.accuracy_limit_enabled = new_state
        self.acc_limit_enabled_var.set(new_state)
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._refresh_accuracy_limit_controls()
        self._notify_accuracy_limit_changed()

    def _on_accuracy_slider_drag(self, raw_val: str) -> None:
        """Обновляет отображаемый процент точности в реальном времени при перетаскивании."""
        if self._acc_slider_syncing:
            return
        try:
            pct = max(0, min(100, int(round(float(raw_val)))))
        except ValueError:
            return
        if pct == self.config.accuracy_limit_percent:
            return
        self._acc_slider_syncing = True
        try:
            self.config.accuracy_limit_percent = pct
            self.acc_limit_percent_var.set(pct)
            self._refresh_accuracy_limit_controls()
        finally:
            self._acc_slider_syncing = False

    def _on_accuracy_slider_commit(self, _event: tk.Event | None = None) -> None:
        """Сохраняет выбранное значение ползунка и обновляет рекомендацию хода."""
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._refresh_accuracy_limit_controls()
        self._notify_accuracy_limit_changed()

    def _refresh_accuracy_limit_controls(self) -> None:
        """Синхронизирует внешний вид тумблера и ползунка в главном окне и Mini HUD."""
        enabled = bool(self.config.accuracy_limit_enabled)
        pct = int(self.config.accuracy_limit_percent)

        # Кнопка-тумблер в главном окне
        if enabled:
            btn_text = f"● {self._t('acc_limit_title')}"
            btn_bg = COLORS["amber"]
            btn_hover = COLORS["amber_hover"]
            btn_fg = "#18150D"
            badge_text = self._t("acc_limit_mode_on", pct=pct)
            badge_fg = COLORS["amber"]
            scale_style = "Accuracy.Horizontal.TScale"
        else:
            btn_text = f"○ {self._t('acc_limit_title')}"
            btn_bg = COLORS["btn"]
            btn_hover = COLORS["btn_hover"]
            btn_fg = COLORS["text"]
            badge_text = self._t("acc_limit_mode_off")
            badge_fg = COLORS["text_muted"]
            scale_style = "AccuracyMuted.Horizontal.TScale"

        self.acc_toggle_btn.configure(
            text=btn_text,
            bg=btn_bg,
            activebackground=btn_hover,
            fg=btn_fg,
            activeforeground=btn_fg,
        )
        self.acc_toggle_btn.bind(
            "<Enter>", lambda _e, b=self.acc_toggle_btn, h=btn_hover: b.configure(bg=h)
        )
        self.acc_toggle_btn.bind(
            "<Leave>", lambda _e, b=self.acc_toggle_btn, c=btn_bg: b.configure(bg=c)
        )
        self.acc_mode_badge_lbl.configure(text=badge_text, fg=badge_fg)
        self.acc_slider_val_lbl.configure(
            text=f"{pct}%",
            fg=COLORS["amber"] if enabled else COLORS["text_muted"],
        )
        self.acc_slider.configure(style=scale_style)

        # Кнопка-тумблер и ползунок в Mini HUD
        if self._mini_win is not None and self._mini_win.winfo_exists():
            mini_text = (
                self._t("mini_acc_on", pct=pct) if enabled else self._t("mini_acc_off")
            )
            m_bg = COLORS["amber"] if enabled else COLORS["btn"]
            m_hover = COLORS["amber_hover"] if enabled else COLORS["btn_hover"]
            m_fg = "#18150D" if enabled else COLORS["text_muted"]
            self._mini_acc_toggle_btn.configure(
                text=mini_text,
                bg=m_bg,
                activebackground=m_hover,
                fg=m_fg,
                activeforeground=m_fg,
            )
            self._mini_acc_toggle_btn.bind(
                "<Enter>",
                lambda _e, b=self._mini_acc_toggle_btn, h=m_hover: b.configure(bg=h),
            )
            self._mini_acc_toggle_btn.bind(
                "<Leave>",
                lambda _e, b=self._mini_acc_toggle_btn, c=m_bg: b.configure(bg=c),
            )
            self._mini_acc_slider.configure(style=scale_style)

    def _notify_accuracy_limit_changed(self) -> None:
        """Перезапускает расчёт хода при изменении настроек ослабления точности."""
        state_label = (
            self._t("acc_limit_mode_on", pct=self.config.accuracy_limit_percent)
            if self.config.accuracy_limit_enabled
            else self._t("acc_limit_mode_off")
        )
        self.detail_label.configure(
            text=self._t("acc_limit_msg_updated", state=state_label)
        )
        if self._engine_ready and self.tracker.is_player_turn() and not self.tracker.is_game_over():
            self._request_engine_analysis(manual=self._manual_analysis_requested)

    # ------------------------------------------------------------------
    # Language switching
    # ------------------------------------------------------------------
    def _set_language(self, lang_code: str) -> None:
        code = normalize_lang(lang_code)
        if code == self.lang:
            return
        self.lang = code
        self.config.language = code
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._apply_language_texts()
        self._update_lang_buttons()
        self._refresh_board_view()
        self._update_history_view()
        self._sync_mini_hud()

    def _update_lang_buttons(self) -> None:
        for code, btn in self._lang_btns.items():
            active = code == self.lang
            bg = COLORS["accent"] if active else COLORS["btn"]
            fg = "#FFFFFF" if active else COLORS["text_muted"]
            btn.configure(bg=bg, fg=fg)
            btn.bind("<Leave>", lambda _e, b=btn, c=bg: b.configure(bg=c))

    def _apply_language_texts(self) -> None:
        self.root.title(self._t("app_title"))
        self.your_color_lbl.configure(text=self._t("your_color"))
        self.white_btn.configure(text=self._t("white"))
        self.black_btn.configure(text=self._t("black"))
        self.rec_title_lbl.configure(text=self._t("recommended_move"))
        self.eval_title_lbl.configure(text=self._t("eval_label"))
        self.browse_sf_banner_btn.configure(text=self._t("browse_stockfish"))
        if not self._engine_ready:
            self.engine_banner_label.configure(text=self._t("engine_missing_banner"))

        self._refresh_start_button_appearance()
        self.mini_mode_btn.configure(text=self._t("btn_mini_mode"))
        self.select_region_btn.configure(text=self._t("btn_select_region"))
        self.coords_btn.configure(text=self._t("btn_region_coords"))
        self.undo_btn.configure(text=self._t("btn_undo"))
        self.manual_btn.configure(text=self._t("btn_manual"))
        self.live_sync_btn.configure(text=self._t("btn_live_sync"))
        self.analyse_now_btn.configure(text=self._t("btn_analyse_now"))
        self.new_game_btn.configure(text=self._t("btn_new_game"))
        self.review_btn.configure(text=self._t("btn_game_review"))
        if hasattr(self, "masker_overlay_btn"):
            shown = self._masker_win is not None and self._masker_win.winfo_exists()
            self.masker_overlay_btn.configure(
                text=f"{'● ' if shown else '○ '}{self._t('masker_btn_overlay_show')}"
            )
        if self._masker_win is not None and self._masker_win.winfo_exists():
            self._masker_win.set_lang(self.lang)
        if self._mini_masker_panel is not None and self._mini_masker_panel.winfo_exists():
            self._mini_masker_panel.set_lang(self.lang)

        self.tabs.tab(self.history_tab, text=self._t("tab_game"))
        self.tabs.tab(self.settings_tab, text=self._t("tab_settings"))

        self.region_lbl.configure(text=self._t("region_label"))
        self.region_info_label.configure(
            text=self.config.board_region.format_short(self._t("region_none"))
        )
        self.sync_btn.configure(text=self._t("btn_resync_frame"))

        self.sf_lbl.configure(text=self._t("lbl_stockfish"))
        for key, lbl in self._settings_labels.items():
            lbl.configure(text=self._t(key))
        self.save_settings_btn.configure(text=self._t("btn_save_settings"))
        self.low_pc_btn.configure(text=self._t("btn_low_pc"))
        self.acc_slider_title_lbl.configure(text=self._t("acc_limit_slider_label"))
        self.acc_hint_lbl.configure(text=self._t("acc_limit_hint"))
        self._refresh_accuracy_limit_controls()

        self.status_label.configure(text=self._t(self._status_key))
        self._update_sync_badge(self._last_sync_matched)
        self._refresh_accuracy_display()
        self._refresh_review_window()
        if self._last_analysis is None:
            self.pv_label.configure(text=self._t("pv_waiting"))
        elif self._last_analysis.pv_san:
            self.pv_label.configure(
                text=self._t("pv_line", pv=" ".join(self._last_analysis.pv_san))
            )

    # ------------------------------------------------------------------
    # Widget factories
    # ------------------------------------------------------------------
    def _make_entry(
        self,
        parent: tk.Misc,
        variable: tk.StringVar,
        width: int | None = None,
    ) -> tk.Entry:
        kwargs: dict[str, object] = {
            "textvariable": variable,
            "bg": COLORS["panel_alt"],
            "fg": COLORS["text"],
            "insertbackground": COLORS["text"],
            "relief": tk.FLAT,
            "highlightthickness": 1,
            "highlightbackground": COLORS["border"],
            "highlightcolor": COLORS["amber"],
            "font": ("Consolas", 9),
        }
        if width is not None:
            kwargs["width"] = width
        return tk.Entry(parent, **kwargs)

    def _make_button(
        self,
        parent: tk.Misc,
        text: str,
        command: object,
        bg: str = COLORS["btn"],
        hover_bg: str = COLORS["btn_hover"],
        fg: str = COLORS["text"],
        font: tuple[object, ...] = ("Segoe UI", 9, "bold"),
        padx: int = 10,
        pady: int = 5,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover_bg,
            activeforeground=fg,
            relief=tk.FLAT,
            bd=0,
            cursor="hand2",
            font=font,
            padx=padx,
            pady=pady,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["amber"],
        )
        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_bg))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=bg))
        return btn

    # ------------------------------------------------------------------
    # Capture thread & event loop
    # ------------------------------------------------------------------
    def _start_capture_thread(self) -> None:
        self._capture_stop.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="ScreenCaptureWorker",
            daemon=True,
        )
        self._capture_thread.start()

    def _capture_loop(self) -> None:
        try:
            while not self._capture_stop.is_set():
                if not self._capture_running.is_set():
                    self._capture_stop.wait(0.10)
                    continue

                region = self.config.board_region
                if not region.is_valid():
                    self._capture_running.clear()
                    self._ui_queue.put(("capture_error", self._t("msg_select_region_first")))
                    continue

                try:
                    frame = self.capturer.grab_board(region)
                    event = self.tracker.process_frame(frame)
                    self._ui_queue.put(("tracker_event", event))
                except Exception as exc:
                    logger.exception("Screen capture loop error")
                    self._capture_running.clear()
                    self._ui_queue.put(("capture_error", f"Screen capture error: {exc}"))

                interval_sec = max(0.08, self.config.poll_interval_ms / 1000.0)
                self._capture_stop.wait(interval_sec)
        finally:
            self.capturer.close_thread_instance()

    def _process_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "engine_state":
                    self._handle_engine_state(payload)  # type: ignore[arg-type]
                elif kind == "analysis":
                    self._handle_analysis_result(payload)  # type: ignore[arg-type]
                elif kind == "tracker_event":
                    self._handle_tracker_event(payload)  # type: ignore[arg-type]
                elif kind == "sync_result":
                    self._handle_sync_result(payload)  # type: ignore[arg-type]
                elif kind == "capture_error":
                    self._handle_capture_error(str(payload))
        except queue.Empty:
            pass
        finally:
            if self.root.winfo_exists():
                self.root.after(40, self._process_ui_queue)

    def _handle_engine_state(self, state: EngineState) -> None:
        self._engine_ready = state.ready
        if state.ready:
            self.engine_banner.grid_forget()
            self.detail_label.configure(text=state.message)
            if self._capture_running.is_set() and self.tracker.is_player_turn():
                self._request_engine_analysis()
        else:
            self.engine_banner_label.configure(text=state.message or self._t("engine_missing_banner"))
            self.engine_banner.grid(row=1, column=0, sticky="ew", pady=(0, 10))
            self.detail_label.configure(text=state.message)

    @staticmethod
    def _accuracy_color(accuracy: float | None) -> str:
        if accuracy is None:
            return COLORS["text_muted"]
        if accuracy >= 85.0:
            return COLORS["accent"]
        if accuracy >= 65.0:
            return COLORS["amber"]
        return COLORS["danger"]

    def _refresh_accuracy_display(self) -> None:
        is_white = self.config.player_color == "white"
        you_sum = self.review_tracker.get_side_summary(is_white)
        opp_sum = self.review_tracker.get_side_summary(not is_white)

        self.you_acc_title_lbl.configure(text=self._t("accuracy_you_short"))
        self.opp_acc_title_lbl.configure(text=self._t("accuracy_opp_short"))

        if you_sum.accuracy is None:
            self.you_acc_val_lbl.configure(text="--", fg=COLORS["text_muted"])
        else:
            self.you_acc_val_lbl.configure(
                text=f"{you_sum.accuracy:.1f}%",
                fg=self._accuracy_color(you_sum.accuracy),
            )

        if opp_sum.accuracy is None:
            self.opp_acc_val_lbl.configure(text="--", fg=COLORS["text_muted"])
        else:
            self.opp_acc_val_lbl.configure(
                text=f"{opp_sum.accuracy:.1f}%",
                fg=self._accuracy_color(opp_sum.accuracy),
            )

        self._sync_mini_hud()
        self._refresh_review_window()

    def _record_confirmed_moves_for_review(self, count: int) -> None:
        if count <= 0:
            return
        board_now = self.tracker.get_board_copy()
        if len(board_now.move_stack) < count:
            return

        # Reconstruct (fen_before, fen_after, move) for each newly confirmed move in order.
        temp = board_now.copy(stack=True)
        popped: list[chess.Move] = []
        for _ in range(count):
            popped.append(temp.pop())
        popped.reverse()

        for mv in popped:
            fen_before = temp.fen()
            is_white = temp.turn == chess.WHITE
            san = temp.san(mv)
            temp.push(mv)
            fen_after = temp.fen()
            ply = len(temp.move_stack)
            self.review_tracker.record_move(
                fen_before=fen_before,
                fen_after=fen_after,
                move_uci=mv.uci(),
                move_san=san,
                is_white=is_white,
                ply=ply,
            )

    def _handle_analysis_result(self, res: AnalysisResult) -> None:
        if not res.error:
            # Если оценка позиции до хода соперника ещё не была кэширована (например, при
            # мгновенном 2-полуходовом ответе), сохраняем её для точного ревью соперника.
            if (
                res.opponent_prev_fen
                and not self.review_tracker.has_eval(res.opponent_prev_fen)
            ):
                self.review_tracker.record_eval(
                    fen=res.opponent_prev_fen,
                    score_cp=res.opponent_prev_score_cp,
                    mate=res.opponent_prev_mate,
                    score_text=res.opponent_prev_score_text or "0.00",
                    best_uci=res.opponent_prev_best_uci,
                    best_san=res.opponent_prev_best_san,
                )

            # В GameReviewTracker всегда передаётся истинный лучший ход Stockfish (best_move_*),
            # чтобы точность игрока и соперника оценивалась объективно.
            self.review_tracker.record_eval(
                fen=res.fen,
                score_cp=res.score_cp,
                mate=res.mate,
                score_text=res.score_text,
                best_uci=res.best_move_uci,
                best_san=res.best_move_san,
                complexity=res.position_complexity,
                second_best_cp=res.second_best_side_cp,
            )
            self._refresh_accuracy_display()

        # Handle eval-only result for grading moves without displaying opponent move hints.
        if res.eval_only:
            if not res.error and res.fen == self.tracker.get_fen():
                self.eval_label.configure(text=res.score_text)
                self.eval_bar.set_eval(res.score_cp, res.mate, self.config.player_color)
                self._sync_mini_hud()
            return

        if res.fen != self.tracker.get_fen():
            return

        manual_req = self._manual_analysis_requested
        self._manual_analysis_requested = False

        # Never display opponent moves as player recommendations unless explicitly requested.
        if not self.tracker.is_player_turn() and not manual_req:
            self._clear_hint_display()
            if self._capture_running.is_set():
                self._set_status("status_waiting_opponent", self._t("msg_wait_opponent"))
            self._refresh_board_view()
            self._sync_mini_hud()
            return

        self._last_analysis = res
        if res.error:
            self.best_move_san_label.configure(text="--")
            self.best_move_uci_label.configure(text="")
            self.pv_label.configure(text=self._t("pv_error", err=res.error))
            self._set_status("status_needs_check", res.error)
            self._refresh_board_view()
            self._sync_mini_hud()
            return

        # Отображаем выбранный ход (с учётом ослабления точности, если режим включён).
        san = res.recommended_move_san or res.best_move_san or "--"
        uci = res.recommended_move_uci or res.best_move_uci or ""
        self.best_move_san_label.configure(text=san)
        self.best_move_uci_label.configure(text=uci)
        self.eval_label.configure(text=res.score_text)
        self.eval_bar.set_eval(res.score_cp, res.mate, self.config.player_color)

        if res.depth is not None:
            self.depth_label.configure(text=self._t("depth_label", d=res.depth))
        else:
            self.depth_label.configure(text="")

        pv_moves = res.recommended_pv_san if res.recommended_pv_san else res.pv_san
        pv_text = " ".join(pv_moves) if pv_moves else self._t("pv_none")
        self.pv_label.configure(text=self._t("pv_line", pv=pv_text))

        if not self._capture_running.is_set():
            self._set_status("status_paused", self._t("msg_analysis_paused"))
        elif self.tracker.is_player_turn():
            self._set_status("status_your_turn", self._t("msg_best_move", san=san, uci=uci))
        else:
            self._set_status("status_waiting_opponent", self._t("msg_wait_opponent"))

        # Показываем пользователю пояснение работы маскировки Chess.com или ослабления точности.
        if self.config.masker_enabled:
            self.detail_label.configure(text=self._format_masker_detail(res, san))
        elif self.config.accuracy_limit_enabled:
            if res.accuracy_limited and res.accuracy_move_percent is not None:
                self.detail_label.configure(
                    text=self._t(
                        "acc_limit_status_limited",
                        pct=self.config.accuracy_limit_percent,
                        san=san,
                        cp=res.accuracy_cp_loss,
                        acc=f"{res.accuracy_move_percent:.0f}",
                        best=res.best_move_san or "--",
                    )
                )
            elif res.accuracy_reason in (
                "only_best_preserves_win",
                "defensive_position_best",
                "kept_best_preserving_advantage",
            ):
                self.detail_label.configure(
                    text=self._t(
                        "acc_limit_status_optimal",
                        pct=self.config.accuracy_limit_percent,
                        san=san,
                    )
                )

        self._refresh_board_view()
        self._refresh_masking_ui()
        self._sync_mini_hud()

    def _update_sync_badge(self, matched: int) -> None:
        self._last_sync_matched = matched
        if matched >= 64:
            self.sync_badge_label.configure(
                text=self._t("sync_ok", m=matched), fg=COLORS["accent"]
            )
        elif matched >= 62:
            self.sync_badge_label.configure(
                text=self._t("sync_ok", m=matched), fg=COLORS["amber"]
            )
        else:
            self.sync_badge_label.configure(
                text=self._t("sync_bad", m=matched), fg=COLORS["danger"]
            )
        self._sync_mini_hud()

    def _handle_tracker_event(self, event: TrackerEvent) -> None:
        self._update_sync_badge(event.sync_matched)
        if not self._capture_running.is_set():
            return

        if event.kind == "synced":
            if self.tracker.is_player_turn():
                self._request_engine_analysis()
            else:
                self._set_status("status_waiting_opponent", event.message)
        elif event.kind == "pending_confirm":
            self.detail_label.configure(text=event.message)
        elif event.kind == "needs_verification":
            self._set_status("status_needs_check", event.message)
        elif event.kind == "move_confirmed":
            num_confirmed = len(event.confirmed_moves) if event.confirmed_moves else 1
            self._record_confirmed_moves_for_review(num_confirmed)

            self._clear_hint_display()
            self._refresh_board_view()
            self._update_history_view()
            self._refresh_accuracy_display()
            self._refresh_masking_ui()
            if self.tracker.is_game_over():
                if self._engine_ready:
                    self.engine_worker.request_analysis(
                        fen=self.tracker.get_fen(),
                        movetime_ms=min(250, self.config.movetime_ms),
                        eval_only=True,
                    )
                self._set_status("status_paused", self._t("msg_game_over"))
                self._set_capture_running(False)
                self._open_review_window()
                return

            if self.tracker.is_player_turn():
                self._request_engine_analysis()
            else:
                if self._engine_ready:
                    self.engine_worker.request_analysis(
                        fen=self.tracker.get_fen(),
                        movetime_ms=min(300, self.config.movetime_ms),
                        eval_only=True,
                    )
                moves_label = ", ".join(san for _, san in event.confirmed_moves) or (
                    event.move_san or ""
                )
                self._set_status(
                    "status_waiting_opponent",
                    self._t("msg_confirmed_wait", moves=moves_label),
                )
                self._sync_mini_hud()

    def _sync_with_screen_now(self) -> None:
        region = self.config.board_region
        if not region.is_valid():
            messagebox.showinfo(
                self._t("dlg_region_title"),
                self._t("msg_select_region_first"),
                parent=self._active_parent(),
            )
            return

        self.detail_label.configure(text=self._t("msg_syncing"))

        def _worker() -> None:
            capturer = ScreenCapturer()
            try:
                frame = capturer.grab_board(region)
                res = self.tracker.sync_with_live_frame(frame)
                self._ui_queue.put(("sync_result", res))
            except Exception as exc:
                self._ui_queue.put(("capture_error", f"Sync error: {exc}"))
            finally:
                capturer.close_thread_instance()

        threading.Thread(target=_worker, name="LiveBoardSync", daemon=True).start()

    def _handle_sync_result(self, res: SyncResult) -> None:
        self._update_sync_badge(res.sync_matched)
        self._refresh_board_view()
        self._update_history_view()

        if res.ok:
            if res.applied_moves:
                self._record_confirmed_moves_for_review(len(res.applied_moves))
            if res.recovered:
                self._clear_hint_display()
                self._refresh_board_view()
            self._refresh_accuracy_display()
            self._refresh_masking_ui()
            self.detail_label.configure(text=res.message)
            if self._engine_ready and not self.tracker.is_game_over():
                if self.tracker.is_player_turn():
                    self._request_engine_analysis()
                else:
                    self._clear_hint_display()
                    self.engine_worker.request_analysis(
                        fen=self.tracker.get_fen(),
                        movetime_ms=min(300, self.config.movetime_ms),
                        eval_only=True,
                    )
                    self._set_status("status_waiting_opponent", res.message)
            self._sync_mini_hud()
            return

        self._set_status("status_needs_check", res.message)
        open_pgn = messagebox.askyesno(
            self._t("dlg_desync_title"),
            self._t("dlg_desync_ask", msg=res.message),
            parent=self._active_parent(),
        )
        if open_pgn:
            self._open_manual_input_dialog()

    def _handle_capture_error(self, message: str) -> None:
        self._set_capture_running(False)
        self._set_status("status_paused", message)
        messagebox.showwarning(
            self._t("dlg_capture_error"), message, parent=self._active_parent()
        )

    def _active_parent(self) -> tk.Misc:
        if self._mini_win is not None and self._mini_win.winfo_exists():
            return self._mini_win
        return self.root

    @staticmethod
    def _status_dot_color(status_key: str) -> str:
        if status_key == "status_your_turn":
            return COLORS["accent"]
        if status_key == "status_analysing":
            return COLORS["amber"]
        if status_key == "status_waiting_opponent":
            return "#5BA4CF"
        if status_key == "status_needs_check":
            return COLORS["danger"]
        return COLORS["text_muted"]

    def _set_status(self, status_key: str, detail: str = "") -> None:
        self._status_key = status_key if status_key in STATUS_KEYS else "status_paused"
        self.status_label.configure(text=self._t(self._status_key))
        if detail:
            self.detail_label.configure(text=detail)
        self.status_dot.itemconfigure(
            self._status_dot_oval, fill=self._status_dot_color(self._status_key)
        )
        self._sync_mini_hud()

    def _clear_hint_display(self) -> None:
        self._last_analysis = None
        self.best_move_san_label.configure(text="--")
        self.best_move_uci_label.configure(text="")

    def _get_opponent_last_move_info(self) -> tuple[str | None, str | None]:
        """Возвращает (FEN до последнего хода соперника, UCI последнего хода соперника)."""
        board = self.tracker.get_board_copy()
        if not board.move_stack:
            return None, None
        temp = board.copy(stack=True)
        last_mv = temp.pop()
        return temp.fen(), last_mv.uci()

    def _build_game_score_context(self) -> GameScoreContext:
        """Собирает текущую статистику точности обеих сторон за партию из GameReviewTracker."""
        is_white = self.config.player_color == "white"
        player_accs = self.review_tracker.get_side_move_accuracies(is_white)
        opp_summary = self.review_tracker.get_side_summary(not is_white)
        return GameScoreContext(
            player_move_accuracies=player_accs,
            opponent_avg_accuracy=opp_summary.accuracy,
            opponent_estimated_elo=opp_summary.estimated_elo,
        )

    def _request_engine_analysis(self, manual: bool = False) -> None:
        if not self._engine_ready:
            self._set_status("status_needs_check", self._t("msg_engine_not_ready"))
            return
        self._manual_analysis_requested = manual
        self._set_status("status_analysing", self._t("msg_calculating"))

        acc_cfg = AccuracyLimitConfig(
            enabled=bool(self.config.accuracy_limit_enabled),
            accuracy_percent=int(self.config.accuracy_limit_percent),
        )
        masker_cfg = self._build_masker_settings()
        opp_stats, plr_stats = self._build_opponent_and_player_stats()
        opp_prev_fen, opp_last_uci = self._get_opponent_last_move_info()
        game_ctx = self._build_game_score_context()

        self.engine_worker.request_analysis(
            fen=self.tracker.get_fen(),
            movetime_ms=self.config.movetime_ms,
            accuracy_config=acc_cfg,
            opponent_prev_fen=opp_prev_fen,
            opponent_last_move_uci=opp_last_uci,
            game_context=game_ctx,
            masker_settings=masker_cfg,
            opponent_stats=opp_stats,
            player_stats=plr_stats,
        )

    def _refresh_board_view(self) -> None:
        board = self.tracker.get_board_copy()
        last_move = self.tracker.get_last_move()
        hint_from = None
        hint_to = None
        if self._last_analysis is not None and self._last_analysis.fen == board.fen():
            hint_from = (
                self._last_analysis.recommended_from_square
                if self._last_analysis.recommended_from_square is not None
                else self._last_analysis.from_square
            )
            hint_to = (
                self._last_analysis.recommended_to_square
                if self._last_analysis.recommended_to_square is not None
                else self._last_analysis.to_square
            )

        self.board_canvas.set_state(
            board=board,
            orientation_color=self.config.player_color,
            last_move=last_move,
            hint_from=hint_from,
            hint_to=hint_to,
        )
        if (
            self._mini_board_canvas is not None
            and self._mini_win is not None
            and self._mini_win.winfo_exists()
            and self._mini_board_visible
        ):
            self._mini_board_canvas.set_state(
                board=board,
                orientation_color=self.config.player_color,
                last_move=last_move,
                hint_from=hint_from,
                hint_to=hint_to,
            )

        turn_str = self._t("turn_white") if board.turn == chess.WHITE else self._t("turn_black")
        check_str = self._t("check_tag") if board.is_check() else ""
        move_str = self._t("move_num", n=board.fullmove_number)
        self.turn_label.configure(text=f"{turn_str}{check_str}  |  {move_str}")

    def _update_history_view(self) -> None:
        sans = self.tracker.get_san_history()
        lines: list[str] = []
        for idx in range(0, len(sans), 2):
            move_num = idx // 2 + 1
            w_move = sans[idx]
            b_move = sans[idx + 1] if idx + 1 < len(sans) else ""
            lines.append(f"{move_num:>2}. {w_move:<8} {b_move}")

        text = "\n".join(lines) if lines else self._t("no_moves_yet")
        self.history_text.configure(state=tk.NORMAL)
        self.history_text.delete("1.0", tk.END)
        self.history_text.insert(tk.END, text)
        self.history_text.see(tk.END)
        self.history_text.configure(state=tk.DISABLED)

    def _refresh_start_button_appearance(self) -> None:
        running = self._capture_running.is_set()
        bg = COLORS["amber"] if running else COLORS["accent"]
        hover = COLORS["amber_hover"] if running else COLORS["accent_hover"]
        fg = "#18150D" if running else "#FFFFFF"
        self.start_btn.configure(
            text=self._t("btn_pause") if running else self._t("btn_start"),
            bg=bg,
            activebackground=hover,
            fg=fg,
        )
        self.start_btn.bind("<Enter>", lambda _e, h=hover: self.start_btn.configure(bg=h))
        self.start_btn.bind("<Leave>", lambda _e, b=bg: self.start_btn.configure(bg=b))

    def _set_capture_running(self, running: bool) -> None:
        if running:
            if not self.config.board_region.is_valid():
                messagebox.showinfo(
                    self._t("dlg_region_title"),
                    self._t("msg_select_region_first"),
                    parent=self._active_parent(),
                )
                return
            if self.tracker.is_game_over():
                self._new_game()
            self.tracker.invalidate_reference()
            self._capture_running.set()
            self._refresh_start_button_appearance()
            if self.tracker.is_player_turn():
                self._request_engine_analysis()
            else:
                self._set_status("status_waiting_opponent", self._t("msg_tracking_started"))
        else:
            self._capture_running.clear()
            self._refresh_start_button_appearance()
            self._set_status("status_paused", self._t("msg_tracking_paused"))
        self._sync_mini_hud()

    def _toggle_capture(self) -> None:
        self._set_capture_running(not self._capture_running.is_set())

    def _set_player_color(self, color: str) -> None:
        if color not in ("white", "black"):
            return
        self.config.player_color = color
        self.tracker.update_settings(player_color=color)
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self._update_color_buttons()
        self._refresh_board_view()
        self._refresh_accuracy_display()
        self._sync_mini_hud()
        if self._last_analysis is not None:
            self.eval_bar.set_eval(
                self._last_analysis.score_cp,
                self._last_analysis.mate,
                color,
            )

    def _update_color_buttons(self) -> None:
        is_white = self.config.player_color == "white"
        self.white_btn.configure(
            bg=COLORS["accent"] if is_white else COLORS["btn"],
            fg="#FFFFFF" if is_white else COLORS["text_muted"],
        )
        self.white_btn.bind(
            "<Leave>",
            lambda _e, w=is_white: self.white_btn.configure(
                bg=COLORS["accent"] if w else COLORS["btn"]
            ),
        )
        self.black_btn.configure(
            bg=COLORS["accent"] if not is_white else COLORS["btn"],
            fg="#FFFFFF" if not is_white else COLORS["text_muted"],
        )
        self.black_btn.bind(
            "<Leave>",
            lambda _e, w=is_white: self.black_btn.configure(
                bg=COLORS["accent"] if not w else COLORS["btn"]
            ),
        )

    def _start_region_selection(self) -> None:
        was_running = self._capture_running.is_set()
        if was_running:
            self._set_capture_running(False)

        in_mini = self._mini_win is not None and self._mini_win.winfo_exists()
        if in_mini and self._mini_win is not None:
            self._mini_win.withdraw()
        else:
            self.root.iconify()
        masker_was_open = self._masker_win is not None and self._masker_win.winfo_exists()
        if masker_was_open and self._masker_win is not None:
            self._masker_win.withdraw()

        def _restore_window() -> None:
            if in_mini and self._mini_win is not None and self._mini_win.winfo_exists():
                self._mini_win.deiconify()
                self._mini_win.lift()
            else:
                self.root.deiconify()
                self.root.lift()
            if masker_was_open and self._masker_win is not None and self._masker_win.winfo_exists():
                self._masker_win.deiconify()
                self._masker_win.lift()

        def _open_overlay() -> None:
            def _on_selected(region: BoardRegion) -> None:
                self._overlay = None
                _restore_window()
                self.config.board_region = region
                save_config(self.config, DEFAULT_CONFIG_PATH)
                short = region.format_short(self._t("region_none"))
                self.region_info_label.configure(text=short)
                self.tracker.invalidate_reference()
                self.detail_label.configure(
                    text=self._t("msg_region_selected", region=short)
                )
                if was_running:
                    self._set_capture_running(True)

            def _on_cancel() -> None:
                self._overlay = None
                _restore_window()

            self._overlay = RegionSelectorOverlay(
                self.root,
                on_selected=_on_selected,
                on_cancel=_on_cancel,
                hint_text=self._t("overlay_hint"),
            )

        self.root.after(220, _open_overlay)

    def _open_region_coords_dialog(self) -> None:
        dlg = tk.Toplevel(self.root)
        dlg.title(self._t("dlg_coords_title"))
        dlg.configure(bg=COLORS["panel"], padx=16, pady=14)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)

        r = self.config.board_region
        vars_map = {
            "left": tk.StringVar(value=str(r.left)),
            "top": tk.StringVar(value=str(r.top)),
            "width": tk.StringVar(value=str(r.width)),
            "height": tk.StringVar(value=str(r.height)),
        }

        labels = [
            ("Left (X):", "left"),
            ("Top (Y):", "top"),
            ("Width:", "width"),
            ("Height:", "height"),
        ]
        for idx, (lbl, key) in enumerate(labels):
            tk.Label(
                dlg,
                text=lbl,
                bg=COLORS["panel"],
                fg=COLORS["text"],
                font=("Segoe UI", 9),
            ).grid(row=idx, column=0, sticky="w", padx=(0, 10), pady=4)
            entry = self._make_entry(dlg, vars_map[key], width=14)
            entry.grid(row=idx, column=1, sticky="ew", pady=4)
            if idx == 0:
                entry.focus_set()

        def _save(_event: tk.Event | None = None) -> None:
            try:
                region = BoardRegion(
                    left=int(vars_map["left"].get().strip()),
                    top=int(vars_map["top"].get().strip()),
                    width=int(vars_map["width"].get().strip()),
                    height=int(vars_map["height"].get().strip()),
                )
            except ValueError:
                messagebox.showerror(
                    self._t("dlg_error"), self._t("dlg_bad_coords"), parent=dlg
                )
                return
            if not region.is_valid():
                messagebox.showerror(
                    self._t("dlg_error"), self._t("dlg_small_region"), parent=dlg
                )
                return

            self.config.board_region = region
            save_config(self.config, DEFAULT_CONFIG_PATH)
            short = region.format_short(self._t("region_none"))
            self.region_info_label.configure(text=short)
            self.tracker.invalidate_reference()
            self.detail_label.configure(text=self._t("msg_region_updated", region=short))
            dlg.destroy()

        btn_row = tk.Frame(dlg, bg=COLORS["panel"], pady=8)
        btn_row.grid(row=len(labels), column=0, columnspan=2, sticky="e")
        self._make_button(btn_row, self._t("dlg_cancel"), dlg.destroy, padx=12).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._make_button(
            btn_row,
            self._t("dlg_save"),
            _save,
            bg=COLORS["accent"],
            hover_bg=COLORS["accent_hover"],
            fg="#FFFFFF",
            padx=12,
        ).pack(side=tk.LEFT)

        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        dlg.bind("<Return>", _save)

    def _open_manual_input_dialog(self) -> None:
        parent = self._active_parent()
        dlg = tk.Toplevel(parent)
        dlg.title(self._t("dlg_manual_title"))
        dlg.configure(bg=COLORS["panel"], padx=16, pady=14)
        dlg.transient(parent)
        dlg.grab_set()
        dlg.resizable(False, False)

        tk.Label(
            dlg,
            text=self._t("dlg_manual_prompt"),
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 9),
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 8))

        text_box = tk.Text(
            dlg,
            width=58,
            height=6,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            insertbackground=COLORS["text"],
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
            highlightcolor=COLORS["amber"],
            font=("Consolas", 9),
            wrap=tk.WORD,
            padx=6,
            pady=6,
        )
        text_box.pack(fill=tk.BOTH, pady=(0, 6))
        text_box.focus_set()

        tk.Label(
            dlg,
            text=self._t("dlg_current_fen", fen=self.tracker.get_fen()),
            bg=COLORS["panel"],
            fg=COLORS["text_muted"],
            font=("Consolas", 8),
        ).pack(anchor="w", pady=(0, 8))

        def _submit(_event: tk.Event | None = None) -> None:
            raw = text_box.get("1.0", tk.END).strip()
            if not raw:
                return
            try:
                is_single_line = "\n" not in raw
                is_fen = is_single_line and raw.count("/") == 7 and len(raw.split()) >= 4
                is_single_move = is_single_line and len(raw.split()) == 1 and "." not in raw

                if is_fen:
                    self.tracker.set_fen(raw)
                    msg = self._t("msg_fen_synced")
                elif is_single_move:
                    uci, san = self.tracker.apply_manual_move(raw)
                    msg = self._t("msg_manual_applied", san=san, uci=uci)
                else:
                    count = self.tracker.load_pgn_or_move_list(raw)
                    msg = self._t("msg_pgn_loaded", count=count)
            except ValueError as exc:
                messagebox.showerror(self._t("dlg_bad_input"), str(exc), parent=dlg)
                return

            self._last_analysis = None
            self._refresh_board_view()
            self._update_history_view()
            self.detail_label.configure(text=msg)
            dlg.destroy()

            if self._engine_ready and not self.tracker.is_game_over():
                if self.tracker.is_player_turn():
                    self._request_engine_analysis()
                else:
                    self._clear_hint_display()
                    self._set_status("status_waiting_opponent", msg)

        btn_row = tk.Frame(dlg, bg=COLORS["panel"])
        btn_row.pack(anchor="e")
        self._make_button(btn_row, self._t("dlg_cancel"), dlg.destroy, padx=12).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._make_button(
            btn_row,
            self._t("dlg_apply_sync"),
            _submit,
            bg=COLORS["accent"],
            hover_bg=COLORS["accent_hover"],
            fg="#FFFFFF",
            padx=12,
        ).pack(side=tk.LEFT)

        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        dlg.bind("<Control-Return>", _submit)

    def _undo_move(self) -> None:
        if not self.tracker.undo_move():
            self.detail_label.configure(text=self._t("msg_no_undo"))
            return

        self.review_tracker.pop_last()
        self._last_analysis = None
        self.best_move_san_label.configure(text="--")
        self.best_move_uci_label.configure(text="")
        self._refresh_board_view()
        self._update_history_view()
        self._refresh_accuracy_display()
        self._refresh_masking_ui()
        self.detail_label.configure(text=self._t("msg_undo_done"))

        if self._engine_ready and self.tracker.is_player_turn():
            self._request_engine_analysis()

    def _new_game(self) -> None:
        self.tracker.reset_game()
        self._last_analysis = None
        self.review_tracker.reset()
        self.chess_com_masker.reset_game()
        self.engine_worker.reset_masker_game()
        self._refresh_accuracy_display()
        self._refresh_masking_ui()
        self.best_move_san_label.configure(text="--")
        self.best_move_uci_label.configure(text="")
        self.eval_label.configure(text="0.00")
        self.depth_label.configure(text="")
        self.pv_label.configure(text=self._t("pv_waiting"))
        self.eval_bar.set_eval(0, None, self.config.player_color)
        self._refresh_board_view()
        self._update_history_view()
        self._sync_mini_hud()
        self.detail_label.configure(text=self._t("msg_new_game"))

        if self._capture_running.is_set():
            if self.tracker.is_player_turn():
                self._request_engine_analysis()
            else:
                self._set_status("status_waiting_opponent", self._t("msg_wait_white_first"))

    def _resync_reference_frame(self) -> None:
        self.tracker.invalidate_reference()
        self.detail_label.configure(text=self._t("msg_ref_reset"))

    def _trigger_analysis_now(self) -> None:
        self._request_engine_analysis(manual=True)

    def _browse_stockfish(self) -> None:
        initial_dir = (
            str(Path(self.config.stockfish_path).parent)
            if self.config.stockfish_path
            else "."
        )
        selected = filedialog.askopenfilename(
            parent=self._active_parent(),
            title=self._t("dlg_select_sf_title"),
            initialdir=initial_dir,
            filetypes=[("Executable", "*.exe"), ("All files", "*.*")],
        )
        if not selected:
            return
        self.sf_path_var.set(selected)
        self.config.stockfish_path = selected
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self.engine_worker.reconfigure(
            self.config.stockfish_path,
            self.config.threads,
            self.config.hash_mb,
        )

    def _apply_settings(self) -> None:
        try:
            new_cfg = AppConfig(
                stockfish_path=self.sf_path_var.get().strip(),
                threads=int(self.threads_var.get().strip()),
                hash_mb=int(self.hash_var.get().strip()),
                movetime_ms=int(self.movetime_var.get().strip()),
                board_region=self.config.board_region,
                player_color=self.config.player_color,
                poll_interval_ms=int(self.poll_var.get().strip()),
                frame_diff_threshold=float(self.threshold_var.get().strip().replace(",", ".")),
                confirm_frames=int(self.confirm_var.get().strip()),
                language=self.lang,
                mini_x=self.config.mini_x,
                mini_y=self.config.mini_y,
                mini_board_visible=self._mini_board_visible,
                accuracy_limit_enabled=bool(self.config.accuracy_limit_enabled),
                accuracy_limit_percent=int(self.config.accuracy_limit_percent),
                masker_enabled=bool(self.config.masker_enabled),
                masker_accuracy_gap=int(self.config.masker_accuracy_gap),
                masker_max_brilliant=int(self.config.masker_max_brilliant),
                masker_overlay_visible=bool(self.config.masker_overlay_visible),
                masker_overlay_x=self.config.masker_overlay_x,
                masker_overlay_y=self.config.masker_overlay_y,
                opponent_username=self.config.opponent_username,
                opponent_manual_accuracy=self.config.opponent_manual_accuracy,
                opponent_manual_rating=self.config.opponent_manual_rating,
                opponent_manual_best_moves=self.config.opponent_manual_best_moves,
            ).normalized()
        except ValueError:
            messagebox.showerror(
                self._t("dlg_bad_settings_title"),
                self._t("dlg_bad_settings"),
                parent=self.root,
            )
            return

        engine_changed = (
            new_cfg.stockfish_path != self.config.stockfish_path
            or new_cfg.threads != self.config.threads
            or new_cfg.hash_mb != self.config.hash_mb
        )

        self.config = new_cfg
        save_config(self.config, DEFAULT_CONFIG_PATH)
        self.tracker.update_settings(
            player_color=self.config.player_color,
            frame_diff_threshold=self.config.frame_diff_threshold,
            confirm_frames=self.config.confirm_frames,
        )

        self.threads_var.set(str(self.config.threads))
        self.hash_var.set(str(self.config.hash_mb))
        self.movetime_var.set(str(self.config.movetime_ms))
        self.poll_var.set(str(self.config.poll_interval_ms))
        self.threshold_var.set(f"{self.config.frame_diff_threshold:.1f}")
        self.confirm_var.set(str(self.config.confirm_frames))

        if engine_changed:
            self.engine_worker.reconfigure(
                self.config.stockfish_path,
                self.config.threads,
                self.config.hash_mb,
            )

        self.detail_label.configure(text=self._t("msg_settings_saved"))

    def _apply_low_pc_preset(self) -> None:
        self.threads_var.set("1")
        self.hash_var.set("32")
        self.movetime_var.set("350")
        self.poll_var.set("400")
        self._apply_settings()
        self.detail_label.configure(text=self._t("msg_low_pc_applied"))

    def _open_review_window(self) -> None:
        if self._review_win is not None and self._review_win.winfo_exists():
            self._refresh_review_window()
            self._review_win.deiconify()
            self._review_win.lift()
            return

        win = tk.Toplevel(self.root)
        win.title(self._t("review_title"))
        win.configure(bg=COLORS["bg"])
        win.geometry("760x620")
        win.minsize(640, 500)
        win.bind("<Escape>", lambda _e: win.destroy())

        outer = tk.Frame(win, bg=COLORS["bg"], padx=14, pady=12)
        outer.pack(fill=tk.BOTH, expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        header_lbl = tk.Label(
            outer,
            text="",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        )
        header_lbl.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        cards_row = tk.Frame(outer, bg=COLORS["bg"])
        cards_row.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        cards_row.columnconfigure(0, weight=1)
        cards_row.columnconfigure(1, weight=1)

        cat_colors = {
            "best": "#4E9A51",
            "excellent": "#5CB88A",
            "good": "#6CA6CD",
            "inaccuracy": "#E5A93C",
            "mistake": "#E67E22",
            "blunder": "#D9534F",
        }

        side_widgets: dict[str, dict[str, tk.Label]] = {}
        for col_idx, side_key in enumerate(("white", "black")):
            card = tk.Frame(
                cards_row,
                bg=COLORS["panel"],
                highlightthickness=1,
                highlightbackground=COLORS["border"],
                padx=12,
                pady=10,
            )
            pad = (0, 6) if col_idx == 0 else (6, 0)
            card.grid(row=0, column=col_idx, sticky="nsew", padx=pad)
            card.columnconfigure(1, weight=1)

            title_lbl = tk.Label(
                card,
                text="",
                bg=COLORS["panel"],
                fg=COLORS["text"],
                font=("Segoe UI", 10, "bold"),
                anchor="w",
            )
            title_lbl.grid(row=0, column=0, columnspan=2, sticky="ew")

            acc_lbl = tk.Label(
                card,
                text="--",
                bg=COLORS["panel"],
                fg=COLORS["amber"],
                font=("Consolas", 24, "bold"),
                anchor="w",
                pady=4,
            )
            acc_lbl.grid(row=1, column=0, columnspan=2, sticky="ew")

            meta_lbl = tk.Label(
                card,
                text="",
                bg=COLORS["panel"],
                fg=COLORS["text_muted"],
                font=("Consolas", 9),
                anchor="w",
                justify=tk.LEFT,
            )
            meta_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))

            sw: dict[str, tk.Label] = {
                "title": title_lbl,
                "acc": acc_lbl,
                "meta": meta_lbl,
            }

            for r_idx, cat in enumerate(MOVE_CATEGORIES, start=3):
                c_name = tk.Label(
                    card,
                    text="",
                    bg=COLORS["panel"],
                    fg=cat_colors[cat],
                    font=("Segoe UI", 9, "bold"),
                    anchor="w",
                )
                c_name.grid(row=r_idx, column=0, sticky="w", pady=1)

                c_val = tk.Label(
                    card,
                    text="0",
                    bg=COLORS["panel"],
                    fg=COLORS["text"],
                    font=("Consolas", 9, "bold"),
                    anchor="e",
                )
                c_val.grid(row=r_idx, column=1, sticky="e", pady=1)
                sw[f"cat_lbl_{cat}"] = c_name
                sw[f"cat_val_{cat}"] = c_val

            side_widgets[side_key] = sw

        # Move-by-move review table
        table_wrap = tk.Frame(
            outer,
            bg=COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        table_wrap.grid(row=2, column=0, sticky="nsew")
        table_wrap.columnconfigure(0, weight=1)
        table_wrap.rowconfigure(0, weight=1)

        cols = ("num", "side", "move", "cat", "acc", "eval", "best")
        tree = ttk.Treeview(
            table_wrap,
            columns=cols,
            show="headings",
            style="Review.Treeview",
        )
        widths = {"num": 44, "side": 74, "move": 78, "cat": 115, "acc": 68, "eval": 120, "best": 84}
        for col in cols:
            tree.column(col, width=widths[col], anchor="center")
        tree.grid(row=0, column=0, sticky="nsew")

        scroll = ttk.Scrollbar(table_wrap, orient=tk.VERTICAL, command=tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=scroll.set)

        self._review_win = win
        self._review_widgets = {
            "header": header_lbl,
            "sides": side_widgets,
            "tree": tree,
        }
        self._refresh_review_window()

    def _refresh_review_window(self) -> None:
        if self._review_win is None or not self._review_win.winfo_exists():
            return

        self._review_win.title(self._t("review_title"))
        board = self.tracker.get_board_copy()
        if board.is_game_over():
            outcome = board.outcome()
            res_str = outcome.result() if outcome else "*"
            header_text = f"{self._t('msg_game_over')}  ({res_str})"
        else:
            header_text = self._t("review_in_progress")

        header_lbl: tk.Label = self._review_widgets["header"]  # type: ignore[assignment]
        header_lbl.configure(text=header_text)

        side_widgets: dict[str, dict[str, tk.Label]] = self._review_widgets["sides"]  # type: ignore[assignment]
        for side_key, is_white in (("white", True), ("black", False)):
            sw = side_widgets[side_key]
            summary = self.review_tracker.get_side_summary(is_white)
            is_user = (self.config.player_color == "white") == is_white
            role_tag = self._t("review_you") if is_user else self._t("review_opponent")
            color_name = self._t("white") if is_white else self._t("black")
            sw["title"].configure(text=f"{color_name} ({role_tag})")

            if summary.accuracy is not None:
                acc_color = (
                    COLORS["accent"]
                    if summary.accuracy >= 85.0
                    else (COLORS["amber"] if summary.accuracy >= 65.0 else COLORS["danger"])
                )
                sw["acc"].configure(text=f"{summary.accuracy:.1f}%", fg=acc_color)
            else:
                sw["acc"].configure(text="--", fg=COLORS["text_muted"])

            acpl_str = f"{summary.acpl:.0f}" if summary.acpl is not None else "--"
            elo_str = f"~{summary.estimated_elo}" if summary.estimated_elo is not None else "--"
            sw["meta"].configure(
                text=(
                    f"{self._t('review_acpl')} {acpl_str}\n"
                    f"{self._t('review_elo')} {elo_str}  |  {self._t('review_moves')} {summary.total_moves}"
                )
            )

            for cat in MOVE_CATEGORIES:
                sw[f"cat_lbl_{cat}"].configure(text=self._t(f"cat_{cat}"))
                sw[f"cat_val_{cat}"].configure(text=str(summary.counts.get(cat, 0)))

        tree: ttk.Treeview = self._review_widgets["tree"]  # type: ignore[assignment]
        col_keys = {
            "num": "review_col_num",
            "side": "review_col_side",
            "move": "review_col_move",
            "cat": "review_col_cat",
            "acc": "review_col_acc",
            "eval": "review_col_eval",
            "best": "review_col_best",
        }
        for col, key in col_keys.items():
            tree.heading(col, text=self._t(key))

        tree.delete(*tree.get_children())
        for entry in self.review_tracker.get_entries():
            side_lbl = self._t("white") if entry.is_white else self._t("black")
            if entry.evaluated:
                cat_lbl = self._t(f"cat_{entry.category}")
                acc_lbl = f"{entry.accuracy:.0f}%"
                eval_lbl = f"{entry.eval_before_text} -> {entry.eval_after_text}"
            else:
                cat_lbl = "..."
                acc_lbl = "..."
                eval_lbl = entry.eval_before_text
            best_lbl = entry.best_san or "-"
            tree.insert(
                "",
                tk.END,
                values=(
                    entry.move_number,
                    side_lbl,
                    entry.move_san,
                    cat_lbl,
                    acc_lbl,
                    eval_lbl,
                    best_lbl,
                ),
            )
        children = tree.get_children()
        if children:
            tree.see(children[-1])

    def _on_close(self) -> None:
        if self._masker_win is not None and self._masker_win.winfo_exists():
            try:
                self._masker_win.destroy()
            except tk.TclError:
                pass
            self._masker_win = None
        if self._review_win is not None and self._review_win.winfo_exists():
            try:
                self._review_win.destroy()
            except tk.TclError:
                pass
            self._review_win = None
        if self._mini_win is not None and self._mini_win.winfo_exists():
            self.config.mini_x = self._mini_win.winfo_x()
            self.config.mini_y = self._mini_win.winfo_y()
            try:
                self._mini_win.destroy()
            except tk.TclError:
                pass
            self._mini_win = None

        self._capture_running.clear()
        self._capture_stop.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.5)
        self.engine_worker.stop()
        try:
            save_config(self.config, DEFAULT_CONFIG_PATH)
        except OSError:
            logger.exception("Failed to save config on exit")
        self.root.destroy()
