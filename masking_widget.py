from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox
from typing import Callable

from chess_com_masker import (
    ACCURACY_GAP_CHOICES,
    ChessComOpponentProfile,
    SideGameStats,
    fetch_chess_com_opponent_stats,
)
from i18n import tr


# Единая тёмная палитра (совпадает с COLORS в ui_app.py без циклического импорта).
_WIDGET_COLORS = {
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
    "cyan": "#4EC9B0",
    "danger": "#D9534F",
    "btn": "#28303A",
    "btn_hover": "#333D4A",
    "sync_btn": "#2B4257",
    "sync_btn_hover": "#365470",
}


def _make_btn(
    parent: tk.Misc,
    text: str,
    command: Callable[[], None],
    bg: str = _WIDGET_COLORS["btn"],
    hover_bg: str = _WIDGET_COLORS["btn_hover"],
    fg: str = _WIDGET_COLORS["text"],
    font: tuple[object, ...] = ("Segoe UI", 8, "bold"),
    padx: int = 6,
    pady: int = 3,
    border_color: str = _WIDGET_COLORS["border"],
) -> tk.Button:
    """Создаёт компактную кнопку в стиле приложения с hover-эффектом."""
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
        highlightbackground=border_color,
        highlightcolor=_WIDGET_COLORS["amber"],
    )
    btn.bind("<Enter>", lambda _e, b=btn, h=hover_bg: b.configure(bg=h))
    btn.bind("<Leave>", lambda _e, b=btn, c=bg: b.configure(bg=c))
    return btn


class MaskingControlsPanel(tk.Frame):
    """Компактная панель управления адаптивной маскировкой под Chess.com.

    Содержит:
    - Главный тумблер: [РЕЖИМ МАСКИРОВКИ: ВКЛ/ВЫКЛ].
    - Стрелочку «Подробнее» (▸ / ▾), раскрывающую список:
      * Выбор разрыва точности: [ +2% | +5% | +10% ].
      * Индикатор текущего статуса: "Rating: 105 (Цель: 110)".
      * Счетчик Brilliant: "0/1".
      * Счетчик Best: "Best: 0 (Соп: 0)".
      * Кнопку настройки/загрузки статистики соперника.
    """

    def __init__(
        self,
        parent: tk.Misc,
        lang: str,
        enabled: bool,
        accuracy_gap: int,
        on_toggle: Callable[[], None],
        on_gap_change: Callable[[int], None],
        on_open_opponent_dialog: Callable[[], None],
        compact_header: bool = False,
        on_close: Callable[[], None] | None = None,
        bg: str = _WIDGET_COLORS["panel"],
    ) -> None:
        super().__init__(parent, bg=bg)
        self._lang = lang
        self._enabled = bool(enabled)
        self._accuracy_gap = int(accuracy_gap)
        self._expanded = False
        self._on_toggle = on_toggle
        self._on_gap_change = on_gap_change
        self._on_open_opponent_dialog = on_open_opponent_dialog
        self._compact_header = compact_header
        self._on_close = on_close

        self._gap_buttons: dict[int, tk.Button] = {}
        self._build()
        self.refresh_visuals()

    def _t(self, key: str, **kwargs: object) -> str:
        return tr(self._lang, key, **kwargs)

    def _build(self) -> None:
        # Верхняя строка: главный тумблер + стрелочка «Подробнее» (+ опциональная кнопка закрытия).
        self._top_row = tk.Frame(self, bg=self.cget("bg"))
        self._top_row.pack(fill=tk.X)

        if self._compact_header:
            toggle_font = ("Segoe UI", 8, "bold")
            toggle_padx = 6
            toggle_text_key_on = "masker_toggle_short_on"
            toggle_text_key_off = "masker_toggle_short_off"
        else:
            toggle_font = ("Segoe UI", 8, "bold")
            toggle_padx = 8
            toggle_text_key_on = "masker_toggle_on"
            toggle_text_key_off = "masker_toggle_off"

        self._toggle_keys = (toggle_text_key_on, toggle_text_key_off)
        self.toggle_btn = _make_btn(
            self._top_row,
            self._t(toggle_text_key_off),
            self._on_toggle,
            font=toggle_font,
            padx=toggle_padx,
            pady=4,
        )
        self.toggle_btn.pack(side=tk.LEFT, fill=tk.X, expand=True)

        if self._on_close is not None:
            self._close_btn = tk.Button(
                self._top_row,
                text="×",
                command=self._on_close,
                bg=self.cget("bg"),
                fg=_WIDGET_COLORS["text_muted"],
                activebackground=_WIDGET_COLORS["danger"],
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                bd=0,
                font=("Segoe UI", 9, "bold"),
                padx=5,
                pady=2,
                cursor="hand2",
            )
            self._close_btn.pack(side=tk.RIGHT, padx=(3, 0))
        else:
            self._close_btn = None

        self.details_btn = _make_btn(
            self._top_row,
            self._t("masker_details_expand"),
            self.toggle_expanded,
            bg=_WIDGET_COLORS["panel_alt"],
            hover_bg=_WIDGET_COLORS["btn_hover"],
            fg=_WIDGET_COLORS["text_muted"],
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=4,
        )
        self.details_btn.pack(side=tk.RIGHT, padx=(4, 0))

        # Раскрывающийся блок «Подробнее» (скрыт по умолчанию для компактности).
        self.details_frame = tk.Frame(
            self,
            bg=_WIDGET_COLORS["panel_alt"],
            highlightthickness=1,
            highlightbackground=_WIDGET_COLORS["border"],
            padx=8,
            pady=6,
        )

        # 1. Выбор разрыва точности: «Насколько быть лучше противника?» [+2% | +5% | +10%]
        self.gap_prompt_lbl = tk.Label(
            self.details_frame,
            text=self._t("masker_gap_prompt"),
            bg=_WIDGET_COLORS["panel_alt"],
            fg=_WIDGET_COLORS["text_muted"],
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.gap_prompt_lbl.pack(fill=tk.X, pady=(0, 4))

        gap_row = tk.Frame(self.details_frame, bg=_WIDGET_COLORS["panel_alt"])
        gap_row.pack(fill=tk.X, pady=(0, 6))
        for col in range(len(ACCURACY_GAP_CHOICES)):
            gap_row.columnconfigure(col, weight=1)

        for idx, gap_val in enumerate(ACCURACY_GAP_CHOICES):
            btn = _make_btn(
                gap_row,
                f"+{gap_val}%",
                lambda g=gap_val: self._on_gap_change(g),
                font=("Consolas", 9, "bold"),
                padx=6,
                pady=3,
            )
            pad = (0, 3) if idx == 0 else ((3, 0) if idx == len(ACCURACY_GAP_CHOICES) - 1 else (2, 2))
            btn.grid(row=0, column=idx, sticky="ew", padx=pad)
            self._gap_buttons[gap_val] = btn

        # 2. Индикатор текущего статуса Game Rating и счётчика Brilliant (0/1) + Best.
        stats_box = tk.Frame(
            self.details_frame,
            bg=_WIDGET_COLORS["panel"],
            highlightthickness=1,
            highlightbackground=_WIDGET_COLORS["border"],
            padx=7,
            pady=5,
        )
        stats_box.pack(fill=tk.X, pady=(0, 6))

        self.rating_status_lbl = tk.Label(
            stats_box,
            text=self._t("masker_status_rating", cur=1000, target=1010),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text"],
            font=("Consolas", 9, "bold"),
            anchor="w",
        )
        self.rating_status_lbl.pack(fill=tk.X)

        counters_row = tk.Frame(stats_box, bg=_WIDGET_COLORS["panel"])
        counters_row.pack(fill=tk.X, pady=(3, 0))

        self.brilliant_lbl = tk.Label(
            counters_row,
            text=self._t("masker_status_brilliant", used=0, max=1),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["cyan"],
            font=("Consolas", 8, "bold"),
            anchor="w",
        )
        self.brilliant_lbl.pack(side=tk.LEFT)

        self.best_lbl = tk.Label(
            counters_row,
            text=self._t("masker_status_best", you=0, opp=0),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text_muted"],
            font=("Consolas", 8, "bold"),
            anchor="e",
        )
        self.best_lbl.pack(side=tk.RIGHT)

        # 3. Кнопка настройки/загрузки статистики соперника (API / ручной ввод).
        self.opp_btn = _make_btn(
            self.details_frame,
            self._t("masker_opp_btn_auto"),
            self._on_open_opponent_dialog,
            bg=_WIDGET_COLORS["sync_btn"],
            hover_bg=_WIDGET_COLORS["sync_btn_hover"],
            fg="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=3,
        )
        self.opp_btn.pack(fill=tk.X)

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        if self._expanded:
            self.details_frame.pack(fill=tk.X, pady=(5, 0))
            self.details_btn.configure(text=self._t("masker_details_collapse"))
        else:
            self.details_frame.pack_forget()
            self.details_btn.configure(text=self._t("masker_details_expand"))
        # Сообщаем родительскому окну, чтобы оно обновило свою геометрию.
        self.event_generate("<<MaskingExpandedChanged>>")

    def toggle_expanded(self) -> None:
        self.set_expanded(not self._expanded)

    def set_lang(self, lang: str) -> None:
        self._lang = lang
        self.gap_prompt_lbl.configure(text=self._t("masker_gap_prompt"))
        self.details_btn.configure(
            text=self._t("masker_details_collapse" if self._expanded else "masker_details_expand")
        )
        self.refresh_visuals()

    def update_state(
        self,
        enabled: bool,
        accuracy_gap: int,
        current_rating: int,
        target_rating: int,
        brilliant_used: int,
        brilliant_max: int,
        player_best: int,
        opponent_best: int,
        opponent_badge: str | None = None,
    ) -> None:
        """Обновляет все индикаторы мини-окна актуальными значениями партии."""
        self._enabled = bool(enabled)
        self._accuracy_gap = int(accuracy_gap)

        on_bg = _WIDGET_COLORS["accent"]
        on_hover = _WIDGET_COLORS["accent_hover"]
        off_bg = _WIDGET_COLORS["btn"]
        off_hover = _WIDGET_COLORS["btn_hover"]

        if self._enabled:
            t_bg, t_hover, t_fg = on_bg, on_hover, "#FFFFFF"
            t_text = self._t(self._toggle_keys[0])
        else:
            t_bg, t_hover, t_fg = off_bg, off_hover, _WIDGET_COLORS["text_muted"]
            t_text = self._t(self._toggle_keys[1])

        self.toggle_btn.configure(
            text=t_text,
            bg=t_bg,
            activebackground=t_hover,
            fg=t_fg,
            activeforeground=t_fg,
        )
        self.toggle_btn.bind("<Enter>", lambda _e, b=self.toggle_btn, h=t_hover: b.configure(bg=h))
        self.toggle_btn.bind("<Leave>", lambda _e, b=self.toggle_btn, c=t_bg: b.configure(bg=c))

        # Подсветка активной кнопки разрыва точности (+2% / +5% / +10%).
        for gap_val, btn in self._gap_buttons.items():
            selected = gap_val == self._accuracy_gap
            if selected and self._enabled:
                g_bg = _WIDGET_COLORS["amber"]
                g_hover = _WIDGET_COLORS["amber_hover"]
                g_fg = "#18150D"
            elif selected:
                g_bg = "#3D4856"
                g_hover = "#4A5768"
                g_fg = _WIDGET_COLORS["text"]
            else:
                g_bg = _WIDGET_COLORS["btn"]
                g_hover = _WIDGET_COLORS["btn_hover"]
                g_fg = _WIDGET_COLORS["text_muted"]

            btn.configure(
                text=f"+{gap_val}%",
                bg=g_bg,
                activebackground=g_hover,
                fg=g_fg,
                activeforeground=g_fg,
            )
            btn.bind("<Enter>", lambda _e, b=btn, h=g_hover: b.configure(bg=h))
            btn.bind("<Leave>", lambda _e, b=btn, c=g_bg: b.configure(bg=c))

        # Индикатор Game Rating и счётчик Brilliant / Best.
        self.rating_status_lbl.configure(
            text=self._t(
                "masker_status_rating",
                cur=int(current_rating),
                target=int(target_rating),
            ),
            fg=_WIDGET_COLORS["accent"] if self._enabled else _WIDGET_COLORS["text_muted"],
        )
        b_color = (
            _WIDGET_COLORS["amber"]
            if brilliant_used >= brilliant_max
            else _WIDGET_COLORS["cyan"]
        )
        self.brilliant_lbl.configure(
            text=self._t(
                "masker_status_brilliant",
                used=int(brilliant_used),
                max=int(brilliant_max),
            ),
            fg=b_color,
        )
        self.best_lbl.configure(
            text=self._t(
                "masker_status_best",
                you=int(player_best),
                opp=int(opponent_best),
            )
        )

        if opponent_badge:
            self.opp_btn.configure(text=self._t("masker_opp_btn_set", label=opponent_badge))
        else:
            self.opp_btn.configure(text=self._t("masker_opp_btn_auto"))

    def refresh_visuals(self) -> None:
        """Перерисовывает базовое состояние кнопок до первого обновления статистики."""
        self.update_state(
            enabled=self._enabled,
            accuracy_gap=self._accuracy_gap,
            current_rating=1000,
            target_rating=1010,
            brilliant_used=0,
            brilliant_max=1,
            player_best=0,
            opponent_best=0,
        )


class MaskingMiniWindow(tk.Toplevel):
    """Компактное плавающее мини-окно маскировки поверх шахматной доски.

    Всегда поверх окон (always-on-top), перетаскивается мышью, сворачивается в одну
    компактную строку и раскрывается по стрелочке «Подробнее».
    """

    def __init__(
        self,
        master: tk.Misc,
        lang: str,
        enabled: bool,
        accuracy_gap: int,
        on_toggle: Callable[[], None],
        on_gap_change: Callable[[int], None],
        on_open_opponent_dialog: Callable[[], None],
        on_close: Callable[[], None],
        on_moved: Callable[[int, int], None],
        initial_x: int | None = None,
        initial_y: int | None = None,
    ) -> None:
        super().__init__(master)
        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.configure(bg=_WIDGET_COLORS["border"])

        self._on_moved = on_moved
        self._drag_offset_x = 0
        self._drag_offset_y = 0
        self._initial_x = initial_x
        self._initial_y = initial_y

        # Внутренний контейнер мини-окна с тонкой рамкой.
        self._container = tk.Frame(
            self,
            bg=_WIDGET_COLORS["panel"],
            padx=6,
            pady=5,
        )
        self._container.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

        # Перетаскиваемый компактный заголовок-полоска.
        self._drag_bar = tk.Frame(self._container, bg=_WIDGET_COLORS["panel"], cursor="fleur")
        self._drag_bar.pack(fill=tk.X)

        self._drag_grip = tk.Label(
            self._drag_bar,
            text="⋮⋮",
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text_muted"],
            font=("Consolas", 9, "bold"),
            cursor="fleur",
            padx=2,
        )
        self._drag_grip.pack(side=tk.LEFT, padx=(0, 3))

        self.panel = MaskingControlsPanel(
            self._drag_bar,
            lang=lang,
            enabled=enabled,
            accuracy_gap=accuracy_gap,
            on_toggle=on_toggle,
            on_gap_change=on_gap_change,
            on_open_opponent_dialog=on_open_opponent_dialog,
            compact_header=False,
            on_close=on_close,
            bg=_WIDGET_COLORS["panel"],
        )
        self.panel.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Привязываем перетаскивание к полоске и маркеру (не мешая кликам по кнопкам).
        for w in (self._drag_bar, self._drag_grip):
            w.bind("<ButtonPress-1>", self._on_drag_start)
            w.bind("<B1-Motion>", self._on_drag_motion)
            w.bind("<ButtonRelease-1>", self._on_drag_end)

        self.panel.bind("<<MaskingExpandedChanged>>", lambda _e: self._resize_to_fit())

        self.update_idletasks()
        if initial_x is not None and initial_y is not None:
            self.geometry(f"+{int(initial_x)}+{int(initial_y)}")
        self._resize_to_fit()

    def _resize_to_fit(self) -> None:
        """Аккуратно подгоняет размер мини-окна под свёрнутое или раскрытое состояние."""
        self.update_idletasks()
        req_w = max(256, self._container.winfo_reqwidth() + 2)
        req_h = max(36, self._container.winfo_reqheight() + 2)
        x = self.winfo_x()
        y = self.winfo_y()
        if self._initial_x is not None and self._initial_y is not None:
            x, y = int(self._initial_x), int(self._initial_y)
            self._initial_x = None
            self._initial_y = None
        self.geometry(f"{req_w}x{req_h}+{x}+{y}")

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_offset_x = event.x_root - self.winfo_x()
        self._drag_offset_y = event.y_root - self.winfo_y()

    def _on_drag_motion(self, event: tk.Event) -> None:
        nx = event.x_root - self._drag_offset_x
        ny = event.y_root - self._drag_offset_y
        self.geometry(f"+{nx}+{ny}")

    def _on_drag_end(self, _event: tk.Event) -> None:
        self._on_moved(self.winfo_x(), self.winfo_y())

    def position_over_board(self, board_widget: tk.Misc) -> None:
        """Размещает мини-окно поверх правого верхнего угла шахматной доски."""
        if not self.winfo_exists() or not board_widget.winfo_exists():
            return
        self.update_idletasks()
        bx = board_widget.winfo_rootx()
        by = board_widget.winfo_rooty()
        bw = max(240, board_widget.winfo_width())
        ww = max(256, self.winfo_reqwidth())
        pos_x = max(8, bx + bw - ww - 10)
        pos_y = max(8, by + 10)
        req_w = max(256, self._container.winfo_reqwidth() + 2)
        req_h = max(36, self._container.winfo_reqheight() + 2)
        self.geometry(f"{req_w}x{req_h}+{pos_x}+{pos_y}")

    def update_state(
        self,
        enabled: bool,
        accuracy_gap: int,
        current_rating: int,
        target_rating: int,
        brilliant_used: int,
        brilliant_max: int,
        player_best: int,
        opponent_best: int,
        opponent_badge: str | None = None,
    ) -> None:
        self.panel.update_state(
            enabled=enabled,
            accuracy_gap=accuracy_gap,
            current_rating=current_rating,
            target_rating=target_rating,
            brilliant_used=brilliant_used,
            brilliant_max=brilliant_max,
            player_best=player_best,
            opponent_best=opponent_best,
            opponent_badge=opponent_badge,
        )
        self._resize_to_fit()

    def set_lang(self, lang: str) -> None:
        self.panel.set_lang(lang)
        self._resize_to_fit()


class OpponentStatsDialog(tk.Toplevel):
    """Диалог получения статистики противника с Chess.com PubAPI или ручного ввода."""

    def __init__(
        self,
        parent: tk.Misc,
        lang: str,
        current_username: str,
        current_manual_acc: float | None,
        current_manual_rating: int | None,
        current_manual_best: int | None,
        live_opp_stats: SideGameStats,
        on_apply: Callable[[str, float | None, int | None, int | None], None],
    ) -> None:
        super().__init__(parent)
        self._lang = lang
        self._on_apply = on_apply
        self._fetch_in_progress = False

        self.title(self._t("masker_dlg_title"))
        self.configure(bg=_WIDGET_COLORS["panel"], padx=14, pady=12)
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)

        self._username_var = tk.StringVar(value=current_username)
        self._acc_var = tk.StringVar(
            value="" if current_manual_acc is None else f"{current_manual_acc:.1f}"
        )
        self._rating_var = tk.StringVar(
            value="" if current_manual_rating is None else str(current_manual_rating)
        )
        self._best_var = tk.StringVar(
            value="" if current_manual_best is None else str(current_manual_best)
        )
        self._status_var = tk.StringVar(value="")

        # Секция 1: Авто-загрузка через официальный Chess.com PubAPI.
        tk.Label(
            self,
            text=self._t("masker_dlg_api_section"),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["amber"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        tk.Label(
            self,
            text=self._t("masker_dlg_username"),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text"],
            font=("Segoe UI", 9),
        ).grid(row=1, column=0, sticky="w", padx=(0, 8), pady=3)

        api_row = tk.Frame(self, bg=_WIDGET_COLORS["panel"])
        api_row.grid(row=1, column=1, sticky="ew", pady=3)
        api_row.columnconfigure(0, weight=1)

        self._username_entry = self._make_entry(api_row, self._username_var, width=16)
        self._username_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self._username_entry.focus_set()

        self._fetch_btn = _make_btn(
            api_row,
            self._t("masker_dlg_fetch"),
            self._start_api_fetch,
            bg=_WIDGET_COLORS["sync_btn"],
            hover_bg=_WIDGET_COLORS["sync_btn_hover"],
            fg="#FFFFFF",
            padx=8,
            pady=3,
        )
        self._fetch_btn.grid(row=0, column=1)

        self._status_lbl = tk.Label(
            self,
            textvariable=self._status_var,
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["cyan"],
            font=("Segoe UI", 8),
            anchor="w",
            justify=tk.LEFT,
            wraplength=360,
        )
        self._status_lbl.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 8))

        # Секция 2: Ручной ввод ориентиров противника.
        tk.Label(
            self,
            text=self._t("masker_dlg_manual_section"),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        manual_fields = [
            ("masker_dlg_acc", self._acc_var),
            ("masker_dlg_rating", self._rating_var),
            ("masker_dlg_best", self._best_var),
        ]
        for r_offset, (lbl_key, var) in enumerate(manual_fields, start=4):
            tk.Label(
                self,
                text=self._t(lbl_key),
                bg=_WIDGET_COLORS["panel"],
                fg=_WIDGET_COLORS["text_muted"],
                font=("Segoe UI", 9),
            ).grid(row=r_offset, column=0, sticky="w", padx=(0, 8), pady=3)
            self._make_entry(self, var, width=18).grid(
                row=r_offset, column=1, sticky="ew", pady=3
            )

        tk.Label(
            self,
            text=self._t("masker_dlg_hint"),
            bg=_WIDGET_COLORS["panel"],
            fg=_WIDGET_COLORS["text_muted"],
            font=("Segoe UI", 8),
            anchor="w",
        ).grid(row=7, column=0, columnspan=2, sticky="ew", pady=(4, 8))

        # Кнопки действий.
        btn_row = tk.Frame(self, bg=_WIDGET_COLORS["panel"])
        btn_row.grid(row=8, column=0, columnspan=2, sticky="e", pady=(4, 0))

        _make_btn(
            btn_row,
            self._t("masker_dlg_reset"),
            self._reset_to_auto,
            bg=_WIDGET_COLORS["btn"],
            hover_bg=_WIDGET_COLORS["btn_hover"],
            fg=_WIDGET_COLORS["text_muted"],
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, padx=(0, 6))

        _make_btn(
            btn_row,
            self._t("masker_dlg_apply"),
            self._submit,
            bg=_WIDGET_COLORS["accent"],
            hover_bg=_WIDGET_COLORS["accent_hover"],
            fg="#FFFFFF",
            padx=12,
            pady=4,
        ).pack(side=tk.LEFT)

        _make_btn(
            btn_row,
            tr(self._lang, "dlg_cancel"),
            self.destroy,
            bg=_WIDGET_COLORS["btn"],
            hover_bg=_WIDGET_COLORS["btn_hover"],
            fg=_WIDGET_COLORS["text"],
            padx=10,
            pady=4,
        ).pack(side=tk.LEFT, padx=(6, 0))

        _ = live_opp_stats
        self.bind("<Escape>", lambda _e: self.destroy())

    def _t(self, key: str, **kwargs: object) -> str:
        return tr(self._lang, key, **kwargs)

    @staticmethod
    def _make_entry(parent: tk.Misc, variable: tk.StringVar, width: int = 14) -> tk.Entry:
        return tk.Entry(
            parent,
            textvariable=variable,
            width=width,
            bg=_WIDGET_COLORS["panel_alt"],
            fg=_WIDGET_COLORS["text"],
            insertbackground=_WIDGET_COLORS["text"],
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=_WIDGET_COLORS["border"],
            highlightcolor=_WIDGET_COLORS["amber"],
            font=("Consolas", 9),
        )

    def _start_api_fetch(self) -> None:
        if self._fetch_in_progress:
            return
        username = self._username_var.get().strip()
        if not username:
            self._status_var.set(self._t("masker_dlg_username"))
            return

        self._fetch_in_progress = True
        self._fetch_btn.configure(state=tk.DISABLED)
        self._status_var.set(self._t("masker_dlg_fetching"))

        def _worker() -> None:
            profile: ChessComOpponentProfile = fetch_chess_com_opponent_stats(username)
            if not self.winfo_exists():
                return
            try:
                self.after(0, lambda: self._handle_api_result(profile))
            except tk.TclError:
                pass

        threading.Thread(target=_worker, name="ChessComPubApiLookup", daemon=True).start()

    def _handle_api_result(self, profile: ChessComOpponentProfile) -> None:
        self._fetch_in_progress = False
        if not self.winfo_exists():
            return
        self._fetch_btn.configure(state=tk.NORMAL)
        self._status_var.set(profile.status_message)
        if profile.username:
            self._username_var.set(profile.username)
        if profile.avg_accuracy is not None:
            self._acc_var.set(f"{profile.avg_accuracy:.1f}")
        rating_val = profile.avg_game_rating or profile.rating
        if rating_val is not None:
            self._rating_var.set(str(rating_val))
        if profile.avg_best_moves is not None:
            self._best_var.set(str(profile.avg_best_moves))

    def _reset_to_auto(self) -> None:
        self._username_var.set("")
        self._acc_var.set("")
        self._rating_var.set("")
        self._best_var.set("")
        self._submit()

    def _submit(self) -> None:
        username = self._username_var.get().strip()
        acc_str = self._acc_var.get().strip().replace(",", ".")
        rat_str = self._rating_var.get().strip()
        best_str = self._best_var.get().strip()

        manual_acc: float | None = None
        manual_rating: int | None = None
        manual_best: int | None = None

        try:
            if acc_str:
                manual_acc = max(0.0, min(100.0, float(acc_str)))
            if rat_str:
                manual_rating = max(100, min(3200, int(round(float(rat_str)))))
            if best_str:
                manual_best = max(0, min(200, int(round(float(best_str)))))
        except ValueError:
            messagebox.showerror(
                self._t("dlg_bad_input"),
                self._t("masker_dlg_bad_values"),
                parent=self,
            )
            return

        self._on_apply(username, manual_acc, manual_rating, manual_best)
        self.destroy()
