from __future__ import annotations

import json
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from i18n import normalize_lang


def get_app_dir() -> Path:
    """Return directory next to the .exe when packaged with PyInstaller, or source folder."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


PROJECT_DIR = get_app_dir()
DEFAULT_CONFIG_PATH = PROJECT_DIR / "config.json"


@dataclass
class BoardRegion:
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0

    def is_valid(self) -> bool:
        return self.width >= 64 and self.height >= 64

    def to_mss_monitor(self) -> dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def format_short(self, empty_label: str = "Не выбрана") -> str:
        if not self.is_valid():
            return empty_label
        return f"x={self.left}, y={self.top}, {self.width}x{self.height}"


@dataclass
class AppConfig:
    stockfish_path: str = ""
    threads: int = 2
    hash_mb: int = 128
    movetime_ms: int = 600
    board_region: BoardRegion = field(default_factory=BoardRegion)
    player_color: str = "white"
    poll_interval_ms: int = 250
    frame_diff_threshold: float = 12.0
    confirm_frames: int = 2
    language: str = "ru"
    mini_x: int | None = None
    mini_y: int | None = None
    mini_board_visible: bool = True
    # Опциональная функция ослабления точности бота (выключена по умолчанию)
    accuracy_limit_enabled: bool = False
    accuracy_limit_percent: int = 80

    def normalized(self) -> AppConfig:
        color = self.player_color.lower().strip()
        if color not in ("white", "black"):
            color = "white"

        return AppConfig(
            stockfish_path=str(self.stockfish_path or "").strip(),
            threads=max(1, min(64, int(self.threads))),
            hash_mb=max(16, min(4096, int(self.hash_mb))),
            movetime_ms=max(50, min(30000, int(self.movetime_ms))),
            board_region=BoardRegion(
                left=int(self.board_region.left),
                top=int(self.board_region.top),
                width=max(0, int(self.board_region.width)),
                height=max(0, int(self.board_region.height)),
            ),
            player_color=color,
            poll_interval_ms=max(80, min(5000, int(self.poll_interval_ms))),
            frame_diff_threshold=max(2.0, min(80.0, float(self.frame_diff_threshold))),
            confirm_frames=max(1, min(10, int(self.confirm_frames))),
            language=normalize_lang(self.language),
            mini_x=int(self.mini_x) if self.mini_x is not None else None,
            mini_y=int(self.mini_y) if self.mini_y is not None else None,
            mini_board_visible=bool(self.mini_board_visible),
            accuracy_limit_enabled=bool(self.accuracy_limit_enabled),
            accuracy_limit_percent=max(0, min(100, int(self.accuracy_limit_percent))),
        )


def find_stockfish_executable(configured_path: str = "") -> str | None:
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path))

    candidates.extend(
        [
            PROJECT_DIR / "stockfish.exe",
            PROJECT_DIR / "stockfish" / "stockfish.exe",
            PROJECT_DIR / "engine" / "stockfish.exe",
        ]
    )

    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate.resolve())
        except OSError:
            continue

    for search_dir in (PROJECT_DIR, PROJECT_DIR / "stockfish", PROJECT_DIR / "engine"):
        if search_dir.is_dir():
            for exe in sorted(search_dir.glob("stockfish*.exe")):
                if exe.is_file():
                    return str(exe.resolve())

    on_path = shutil.which("stockfish") or shutil.which("stockfish.exe")
    if on_path:
        return on_path

    return None


def _parse_region(raw: Any) -> BoardRegion:
    if not isinstance(raw, dict):
        return BoardRegion()
    try:
        return BoardRegion(
            left=int(raw.get("left", 0)),
            top=int(raw.get("top", 0)),
            width=int(raw.get("width", 0)),
            height=int(raw.get("height", 0)),
        )
    except (TypeError, ValueError):
        return BoardRegion()


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    if not path.exists():
        cfg = AppConfig()
        detected = find_stockfish_executable()
        if detected:
            cfg.stockfish_path = detected
        save_config(cfg, path)
        return cfg

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig()
    except (OSError, json.JSONDecodeError):
        return AppConfig()

    defaults = AppConfig()
    try:
        mini_x_raw = raw.get("mini_x")
        mini_y_raw = raw.get("mini_y")
        cfg = AppConfig(
            stockfish_path=str(raw.get("stockfish_path", defaults.stockfish_path)),
            threads=int(raw.get("threads", defaults.threads)),
            hash_mb=int(raw.get("hash_mb", defaults.hash_mb)),
            movetime_ms=int(raw.get("movetime_ms", defaults.movetime_ms)),
            board_region=_parse_region(raw.get("board_region")),
            player_color=str(raw.get("player_color", defaults.player_color)),
            poll_interval_ms=int(raw.get("poll_interval_ms", defaults.poll_interval_ms)),
            frame_diff_threshold=float(
                raw.get("frame_diff_threshold", defaults.frame_diff_threshold)
            ),
            confirm_frames=int(raw.get("confirm_frames", defaults.confirm_frames)),
            language=str(raw.get("language", defaults.language)),
            mini_x=int(mini_x_raw) if mini_x_raw is not None else None,
            mini_y=int(mini_y_raw) if mini_y_raw is not None else None,
            mini_board_visible=bool(raw.get("mini_board_visible", defaults.mini_board_visible)),
            accuracy_limit_enabled=bool(
                raw.get("accuracy_limit_enabled", defaults.accuracy_limit_enabled)
            ),
            accuracy_limit_percent=int(
                raw.get("accuracy_limit_percent", defaults.accuracy_limit_percent)
            ),
        ).normalized()
    except (TypeError, ValueError):
        cfg = defaults

    if not cfg.stockfish_path or not Path(cfg.stockfish_path).is_file():
        detected = find_stockfish_executable(cfg.stockfish_path)
        if detected:
            cfg.stockfish_path = detected

    return cfg


def save_config(config: AppConfig, path: Path = DEFAULT_CONFIG_PATH) -> None:
    normalized = config.normalized()
    data = asdict(normalized)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_path.replace(path)
