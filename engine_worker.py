from __future__ import annotations

import logging
import math
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import chess
import chess.engine


logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    fen: str
    best_move_uci: str | None = None
    best_move_san: str | None = None
    from_square: int | None = None
    to_square: int | None = None
    score_text: str = "0.00"
    score_cp: int | None = 0
    mate: int | None = None
    pv_san: list[str] = field(default_factory=list)
    depth: int | None = None
    eval_only: bool = False
    error: str | None = None


@dataclass
class EngineState:
    ready: bool
    path: str
    message: str


@dataclass
class _AnalysisRequest:
    fen: str
    movetime_ms: int
    eval_only: bool = False


class EngineWorker:
    """Runs Stockfish UCI in a dedicated background thread so the UI never blocks."""

    def __init__(
        self,
        stockfish_path: str,
        threads: int,
        hash_mb: int,
        on_result: Callable[[AnalysisResult], None],
        on_state_change: Callable[[EngineState], None],
    ) -> None:
        self._stockfish_path = stockfish_path
        self._threads = threads
        self._hash_mb = hash_mb
        self._on_result = on_result
        self._on_state_change = on_state_change

        self._cmd_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine: chess.engine.SimpleEngine | None = None
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="StockfishEngineWorker",
            daemon=True,
        )
        self._thread.start()
        self._cmd_queue.put(("init", None))

    def stop(self) -> None:
        self._stop_event.set()
        self._cmd_queue.put(("stop", None))
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None

    def reconfigure(self, stockfish_path: str, threads: int, hash_mb: int) -> None:
        self._cmd_queue.put(("reconfigure", (stockfish_path, threads, hash_mb)))

    def request_analysis(
        self, fen: str, movetime_ms: int, eval_only: bool = False
    ) -> None:
        self._cmd_queue.put(
            ("analyse", _AnalysisRequest(fen=fen, movetime_ms=movetime_ms, eval_only=eval_only))
        )

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    cmd, payload = self._cmd_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if cmd == "stop":
                    break
                if cmd == "init":
                    self._open_engine()
                elif cmd == "reconfigure":
                    path, threads, hash_mb = payload  # type: ignore[misc]
                    self._stockfish_path = str(path)
                    self._threads = int(threads)
                    self._hash_mb = int(hash_mb)
                    self._close_engine()
                    self._open_engine()
                elif cmd == "analyse":
                    req = self._drain_to_latest_analysis(payload)  # type: ignore[arg-type]
                    if req is not None:
                        self._run_analysis(req)
        finally:
            self._close_engine()

    def _drain_to_latest_analysis(
        self, initial: _AnalysisRequest
    ) -> _AnalysisRequest | None:
        latest: _AnalysisRequest | None = initial
        deferred: list[tuple[str, object]] = []
        while True:
            try:
                cmd, payload = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if cmd == "analyse":
                latest = payload  # type: ignore[assignment]
            elif cmd == "stop":
                self._stop_event.set()
                return None
            else:
                deferred.append((cmd, payload))
        for item in deferred:
            self._cmd_queue.put(item)
        return latest

    def _open_engine(self) -> None:
        self._ready = False
        path_str = self._stockfish_path.strip()
        if not path_str or not Path(path_str).is_file():
            self._on_state_change(
                EngineState(
                    ready=False,
                    path=path_str,
                    message="Файл stockfish.exe не найден. Выберите его через кнопку в интерфейсе.",
                )
            )
            return

        popen_kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            engine = chess.engine.SimpleEngine.popen_uci(path_str, **popen_kwargs)
            self._configure_engine_options(engine)
            self._engine = engine
            self._ready = True
            self._on_state_change(
                EngineState(
                    ready=True,
                    path=path_str,
                    message="Stockfish готов к анализу.",
                )
            )
        except Exception as exc:
            logger.exception("Failed to launch Stockfish from %s", path_str)
            self._close_engine()
            self._on_state_change(
                EngineState(
                    ready=False,
                    path=path_str,
                    message=f"Не удалось запустить Stockfish: {exc}",
                )
            )

    def _configure_engine_options(self, engine: chess.engine.SimpleEngine) -> None:
        supported = engine.options
        options: dict[str, object] = {}
        if "Threads" in supported:
            options["Threads"] = max(1, int(self._threads))
        if "Hash" in supported:
            options["Hash"] = max(16, int(self._hash_mb))
        if options:
            try:
                engine.configure(options)
            except chess.engine.EngineError as exc:
                logger.warning("Engine option configure warning: %s", exc)

    def _close_engine(self) -> None:
        self._ready = False
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                try:
                    self._engine.close()
                except Exception:
                    pass
            self._engine = None

    def _run_analysis(self, req: _AnalysisRequest) -> None:
        if self._engine is None or not self._ready:
            self._on_result(
                AnalysisResult(
                    fen=req.fen,
                    error="Stockfish не подключён. Выберите stockfish.exe.",
                )
            )
            return

        try:
            board = chess.Board(req.fen)
        except ValueError as exc:
            self._on_result(AnalysisResult(fen=req.fen, error=f"Некорректный FEN: {exc}"))
            return

        if board.is_game_over():
            outcome = board.outcome()
            label = "Партия окончена"
            if outcome is not None:
                if outcome.winner is chess.WHITE:
                    label = "Мат (1-0)"
                elif outcome.winner is chess.BLACK:
                    label = "Мат (0-1)"
                else:
                    label = "Ничья (1/2-1/2)"
            self._on_result(AnalysisResult(fen=req.fen, score_text=label))
            return

        limit = chess.engine.Limit(time=max(0.05, req.movetime_ms / 1000.0))
        try:
            info = self._engine.analyse(board, limit)
            pv = info.get("pv", [])
            best_move: chess.Move | None = pv[0] if pv else None

            if best_move is None:
                play_res = self._engine.play(board, limit)
                best_move = play_res.move

            best_uci: str | None = None
            best_san: str | None = None
            from_sq: int | None = None
            to_sq: int | None = None
            if best_move is not None and best_move in board.legal_moves:
                best_uci = best_move.uci()
                best_san = board.san(best_move)
                from_sq = best_move.from_square
                to_sq = best_move.to_square

            pv_san: list[str] = []
            temp_board = board.copy(stack=False)
            for mv in pv[:6]:
                if mv in temp_board.legal_moves:
                    pv_san.append(temp_board.san(mv))
                    temp_board.push(mv)
                else:
                    break

            score_text, score_cp, mate = _format_score(info.get("score"))
            depth = info.get("depth")

            self._on_result(
                AnalysisResult(
                    fen=req.fen,
                    best_move_uci=best_uci,
                    best_move_san=best_san,
                    from_square=from_sq,
                    to_square=to_sq,
                    score_text=score_text,
                    score_cp=score_cp,
                    mate=mate,
                    pv_san=pv_san,
                    depth=int(depth) if depth is not None else None,
                    eval_only=req.eval_only,
                )
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
            logger.exception("Stockfish analysis error")
            self._close_engine()
            self._on_state_change(
                EngineState(
                    ready=False,
                    path=self._stockfish_path,
                    message=f"Процесс Stockfish остановился: {exc}",
                )
            )
            self._on_result(
                AnalysisResult(fen=req.fen, error=f"Ошибка Stockfish: {exc}")
            )


def _format_score(
    pov_score: chess.engine.PovScore | None,
) -> tuple[str, int | None, int | None]:
    if pov_score is None:
        return "0.00", 0, None

    white_score = pov_score.white()
    if white_score.is_mate():
        mate = white_score.mate()
        if mate is None:
            return "M?", None, None
        prefix = "M" if mate > 0 else "-M"
        return f"{prefix}{abs(mate)}", None, mate

    cp = white_score.score(mate_score=10000)
    if cp is None:
        return "0.00", 0, None
    pawns = cp / 100.0
    sign = "+" if pawns > 0 else ""
    return f"{sign}{pawns:.2f}", int(cp), None


def eval_to_win_percent(
    score_cp: int | None,
    mate: int | None,
    for_white: bool,
) -> float:
    """Convert White-perspective Stockfish score to expected Win% (0..100) for the given side."""
    if mate is not None:
        white_wins = mate > 0
        # Slight mate-distance gradient so delaying mate (e.g. M1 -> M4) still registers a small drop.
        mate_dist = max(1, min(20, abs(mate)))
        if white_wins == for_white:
            return 100.0 - 0.35 * (mate_dist - 1)
        return 0.0 + 0.35 * (mate_dist - 1)
    if score_cp is None:
        return 50.0
    side_cp = score_cp if for_white else -score_cp
    clamped = max(-2500, min(2500, side_cp))
    # Gentler slope (~0.0024) prevents premature 99%+ saturation in +4..+10 winning positions.
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.0024 * clamped)) - 1.0)


def move_accuracy_percent(
    win_before: float,
    win_after: float,
    cp_loss: int = 0,
    is_engine_best: bool = False,
) -> float:
    """Compute single-move accuracy (0..100) aligned with CAPS2/Lichess scale."""
    if is_engine_best:
        return 100.0
    win_drop = max(0.0, win_before - win_after)
    # Blend win% drop with a small cp_loss component so sloppy moves in +8 positions aren't 100%.
    effective_drop = max(win_drop, min(12.0, cp_loss * 0.035))
    if effective_drop <= 0.15:
        return 98.5
    raw = 103.1668 * math.exp(-0.052 * effective_drop) - 3.1669
    return max(0.0, min(100.0, raw))


def game_accuracy_percent(move_accuracies: list[float]) -> float | None:
    """Aggregate per-move accuracies using a CAPS-like bounded arithmetic/harmonic blend."""
    if not move_accuracies:
        return None
    arith = sum(move_accuracies) / len(move_accuracies)
    harm = len(move_accuracies) / sum(1.0 / max(22.0, a) for a in move_accuracies)
    return max(0.0, min(100.0, 0.72 * arith + 0.28 * harm))
