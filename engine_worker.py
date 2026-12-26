from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import chess
import chess.engine

from accuracy_limiter import (
    AccuracyLimitConfig,
    AccuracyLimiter,
    GameScoreContext,
    MoveCandidate,
    OpponentMoveQuality,
    build_opponent_move_quality,
    eval_to_win_percent,
    game_accuracy_percent,
    move_accuracy_percent,
)
from chess_com_masker import (
    ChessComMasker,
    ChessComMaskerSettings,
    SideGameStats,
    estimate_position_complexity,
)


logger = logging.getLogger(__name__)

# Реэкспорт функций оценки точности для обратной совместимости с существующими импортами.
__all__ = [
    "AnalysisResult",
    "EngineState",
    "EngineWorker",
    "eval_to_win_percent",
    "game_accuracy_percent",
    "move_accuracy_percent",
]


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
    # Поля выбранного хода (с учётом опционального ослабления точности)
    recommended_move_uci: str | None = None
    recommended_move_san: str | None = None
    recommended_from_square: int | None = None
    recommended_to_square: int | None = None
    recommended_pv_san: list[str] = field(default_factory=list)
    accuracy_limited: bool = False
    accuracy_reason: str | None = None
    accuracy_selected_rank: int | None = None
    accuracy_cp_loss: int = 0
    accuracy_move_percent: float | None = None
    accuracy_projected_game_percent: float | None = None
    # Оценка предыдущей позиции (перед ходом соперника) для точного добора в GameReviewTracker
    opponent_prev_fen: str | None = None
    opponent_prev_score_cp: int | None = None
    opponent_prev_mate: int | None = None
    opponent_prev_score_text: str | None = None
    opponent_prev_best_uci: str | None = None
    opponent_prev_best_san: str | None = None
    # Поля модуля адаптивной маскировки под Chess.com
    masker_applied: bool = False
    masker_reason: str | None = None
    masker_classification: str | None = None
    masker_original_classification: str | None = None
    masker_target_accuracy: float | None = None
    masker_target_rating: int | None = None
    masker_current_rating: int | None = None
    masker_projected_rating: int | None = None
    masker_projected_accuracy: float | None = None
    position_complexity: float | None = None
    second_best_side_cp: int | None = None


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
    accuracy_config: AccuracyLimitConfig | None = None
    opponent_prev_fen: str | None = None
    opponent_last_move_uci: str | None = None
    game_context: GameScoreContext | None = None
    masker_settings: ChessComMaskerSettings | None = None
    opponent_stats: SideGameStats | None = None
    player_stats: SideGameStats | None = None


class EngineWorker:
    """Runs Stockfish UCI in a dedicated background thread so the UI never blocks."""

    def __init__(
        self,
        stockfish_path: str,
        threads: int,
        hash_mb: int,
        on_result: Callable[[AnalysisResult], None],
        on_state_change: Callable[[EngineState], None],
        accuracy_limiter: AccuracyLimiter | None = None,
        chess_com_masker: ChessComMasker | None = None,
    ) -> None:
        self._stockfish_path = stockfish_path
        self._threads = threads
        self._hash_mb = hash_mb
        self._on_result = on_result
        self._on_state_change = on_state_change
        self._accuracy_limiter = accuracy_limiter or AccuracyLimiter()
        self._chess_com_masker = chess_com_masker or ChessComMasker()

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

    def reset_masker_game(self) -> None:
        """Сбрасывает состояние модуля маскировки Chess.com при старте новой партии."""
        self._chess_com_masker.reset_game()

    def request_analysis(
        self,
        fen: str,
        movetime_ms: int,
        eval_only: bool = False,
        accuracy_config: AccuracyLimitConfig | None = None,
        opponent_prev_fen: str | None = None,
        opponent_last_move_uci: str | None = None,
        game_context: GameScoreContext | None = None,
        masker_settings: ChessComMaskerSettings | None = None,
        opponent_stats: SideGameStats | None = None,
        player_stats: SideGameStats | None = None,
    ) -> None:
        self._cmd_queue.put(
            (
                "analyse",
                _AnalysisRequest(
                    fen=fen,
                    movetime_ms=movetime_ms,
                    eval_only=eval_only,
                    accuracy_config=accuracy_config,
                    opponent_prev_fen=opponent_prev_fen,
                    opponent_last_move_uci=opponent_last_move_uci,
                    game_context=game_context,
                    masker_settings=masker_settings,
                    opponent_stats=opponent_stats,
                    player_stats=player_stats,
                ),
            )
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

        # Приоритет 1: Режим адаптивной маскировки под Chess.com (MultiPV + ChessComMasker).
        masker_cfg = req.masker_settings
        use_masker = (
            masker_cfg is not None
            and masker_cfg.enabled
            and not req.eval_only
        )
        if use_masker and masker_cfg is not None:
            self._run_masked_analysis(board, req, masker_cfg)
            return

        # Приоритет 2: Если включён существующий режим ослабления точности (и это не фоновая оценка),
        # запускаем MultiPV-анализ топ-N ходов и передаём выбор в AccuracyLimiter (без изменений).
        acc_cfg = req.accuracy_config
        use_limiter = (
            acc_cfg is not None
            and acc_cfg.enabled
            and not req.eval_only
        )
        if use_limiter and acc_cfg is not None:
            self._run_limited_analysis(board, req, acc_cfg)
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
            complexity: float | None = None
            score_text, score_cp, mate = _format_score(info.get("score"))
            if best_move is not None and best_move in board.legal_moves:
                best_uci = best_move.uci()
                best_san = board.san(best_move)
                from_sq = best_move.from_square
                to_sq = best_move.to_square
                turn_is_white = board.turn == chess.WHITE
                dummy = MoveCandidate(
                    move_uci=best_uci,
                    move_san=best_san or "",
                    from_square=from_sq,
                    to_square=to_sq,
                    rank=1,
                    score_cp=score_cp,
                    mate=mate,
                    side_cp=_score_to_side_cp(score_cp, mate, turn_is_white),
                    side_mate=_score_to_side_mate(mate, turn_is_white),
                )
                complexity = estimate_position_complexity(board, [dummy])

            pv_san = _extract_pv_san(board, pv, max_plies=6)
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
                    recommended_move_uci=best_uci,
                    recommended_move_san=best_san,
                    recommended_from_square=from_sq,
                    recommended_to_square=to_sq,
                    recommended_pv_san=pv_san,
                    accuracy_limited=False,
                    position_complexity=complexity,
                )
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
            self._handle_engine_failure(exc)

    def _run_masked_analysis(
        self,
        board: chess.Board,
        req: _AnalysisRequest,
        masker_cfg: ChessComMaskerSettings,
    ) -> None:
        """Выполняет MultiPV-анализ Stockfish и фильтрует ход через ChessComMasker."""
        if self._engine is None:
            return

        top_n = masker_cfg.resolve_top_n()
        search_sec = max(0.35, req.movetime_ms / 1000.0)
        limit = chess.engine.Limit(time=search_sec)

        try:
            raw_infos = self._engine.analyse(board, limit, multipv=top_n)
            infos = raw_infos if isinstance(raw_infos, list) else [raw_infos]

            candidates = _infos_to_candidates(board, infos)
            if not candidates:
                play_res = self._engine.play(board, limit)
                if play_res.move is not None and play_res.move in board.legal_moves:
                    score_text, score_cp, mate = _format_score(play_res.info.get("score"))
                    candidates = [
                        MoveCandidate(
                            move_uci=play_res.move.uci(),
                            move_san=board.san(play_res.move),
                            from_square=play_res.move.from_square,
                            to_square=play_res.move.to_square,
                            rank=1,
                            score_cp=score_cp,
                            mate=mate,
                            score_text=score_text,
                            pv_san=[board.san(play_res.move)],
                            depth=play_res.info.get("depth"),
                            side_cp=_score_to_side_cp(score_cp, mate, board.turn == chess.WHITE),
                            side_mate=_score_to_side_mate(mate, board.turn == chess.WHITE),
                        )
                    ]

            if not candidates:
                self._on_result(AnalysisResult(fen=req.fen, error="Не удалось получить ходы."))
                return

            engine_best = candidates[0]
            complexity = estimate_position_complexity(board, candidates)
            second_cp = candidates[1].side_cp if len(candidates) >= 2 else None

            # Быстрая оценка хода соперника для точного обновления GameReviewTracker.
            opp_quality: OpponentMoveQuality | None = None
            if req.opponent_prev_fen and req.opponent_last_move_uci:
                opp_quality = self._evaluate_opponent_last_move(
                    opp_prev_fen=req.opponent_prev_fen,
                    opp_move_uci=req.opponent_last_move_uci,
                    current_best_white_cp=engine_best.score_cp,
                    current_best_white_mate=engine_best.mate,
                )

            opp_stats = req.opponent_stats or SideGameStats()
            plr_stats = req.player_stats or SideGameStats()

            decision = self._chess_com_masker.select_move(
                board=board,
                candidates=candidates,
                opponent_stats=opp_stats,
                player_stats=plr_stats,
                settings=masker_cfg,
            )

            sel = decision.selected
            pv_san = sel.pv_san or _extract_pv_san(board, [], max_plies=6)

            self._on_result(
                AnalysisResult(
                    fen=req.fen,
                    # Истинный лучший ход движка сохраняется для объективного GameReviewTracker.
                    best_move_uci=engine_best.move_uci,
                    best_move_san=engine_best.move_san,
                    from_square=engine_best.from_square,
                    to_square=engine_best.to_square,
                    score_text=engine_best.score_text,
                    score_cp=engine_best.score_cp,
                    mate=engine_best.mate,
                    pv_san=engine_best.pv_san,
                    depth=engine_best.depth,
                    eval_only=False,
                    # Выбранный маскированный ход — для визуализации стрелки и подсказки.
                    recommended_move_uci=sel.move_uci,
                    recommended_move_san=sel.move_san,
                    recommended_from_square=sel.from_square,
                    recommended_to_square=sel.to_square,
                    recommended_pv_san=pv_san,
                    accuracy_limited=decision.was_masked,
                    accuracy_reason=decision.reason,
                    accuracy_selected_rank=sel.rank,
                    accuracy_cp_loss=sel.cp_loss,
                    accuracy_move_percent=round(sel.move_accuracy, 1),
                    accuracy_projected_game_percent=decision.projected_game_accuracy,
                    opponent_prev_fen=opp_quality.prev_fen if opp_quality else None,
                    opponent_prev_score_cp=opp_quality.prev_score_cp if opp_quality else None,
                    opponent_prev_mate=opp_quality.prev_mate if opp_quality else None,
                    opponent_prev_score_text=opp_quality.prev_score_text if opp_quality else None,
                    opponent_prev_best_uci=opp_quality.prev_best_uci if opp_quality else None,
                    opponent_prev_best_san=opp_quality.prev_best_san if opp_quality else None,
                    masker_applied=decision.was_masked,
                    masker_reason=decision.reason,
                    masker_classification=decision.move_classification,
                    masker_original_classification=decision.original_classification,
                    masker_target_accuracy=decision.target_accuracy,
                    masker_target_rating=decision.target_game_rating,
                    masker_current_rating=decision.current_game_rating,
                    masker_projected_rating=decision.projected_game_rating,
                    masker_projected_accuracy=decision.projected_game_accuracy,
                    position_complexity=complexity,
                    second_best_side_cp=second_cp,
                )
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
            self._handle_engine_failure(exc)

    def _run_limited_analysis(
        self,
        board: chess.Board,
        req: _AnalysisRequest,
        acc_cfg: AccuracyLimitConfig,
    ) -> None:
        """Выполняет MultiPV-анализ, оценивает ход соперника и выбирает ход через AccuracyLimiter."""
        if self._engine is None:
            return

        top_n = acc_cfg.resolve_top_n()
        # Выделяем достаточно времени на MultiPV, чтобы все линии были тактически надёжными.
        search_sec = max(0.35, req.movetime_ms / 1000.0)
        limit = chess.engine.Limit(time=search_sec)

        try:
            raw_infos = self._engine.analyse(board, limit, multipv=top_n)
            infos = raw_infos if isinstance(raw_infos, list) else [raw_infos]

            candidates = _infos_to_candidates(board, infos)
            if not candidates:
                play_res = self._engine.play(board, limit)
                if play_res.move is not None and play_res.move in board.legal_moves:
                    score_text, score_cp, mate = _format_score(play_res.info.get("score"))
                    candidates = [
                        MoveCandidate(
                            move_uci=play_res.move.uci(),
                            move_san=board.san(play_res.move),
                            from_square=play_res.move.from_square,
                            to_square=play_res.move.to_square,
                            rank=1,
                            score_cp=score_cp,
                            mate=mate,
                            score_text=score_text,
                            pv_san=[board.san(play_res.move)],
                            depth=play_res.info.get("depth"),
                            side_cp=_score_to_side_cp(score_cp, mate, board.turn == chess.WHITE),
                            side_mate=_score_to_side_mate(mate, board.turn == chess.WHITE),
                        )
                    ]

            if not candidates:
                self._on_result(AnalysisResult(fen=req.fen, error="Не удалось получить ходы."))
                return

            engine_best = candidates[0]

            # Оцениваем предыдущую позицию перед ходом соперника (быстрый 120 мс анализ),
            # чтобы точно знать потерю сантипешек и точность последнего хода соперника.
            opp_quality: OpponentMoveQuality | None = None
            if req.opponent_prev_fen and req.opponent_last_move_uci:
                opp_quality = self._evaluate_opponent_last_move(
                    opp_prev_fen=req.opponent_prev_fen,
                    opp_move_uci=req.opponent_last_move_uci,
                    current_best_white_cp=engine_best.score_cp,
                    current_best_white_mate=engine_best.mate,
                )

            # Выбираем рекомендуемый ход через модуль ослабления точности.
            decision = self._accuracy_limiter.select_move(
                board=board,
                candidates=candidates,
                config=acc_cfg,
                opponent_last=opp_quality,
                game_context=req.game_context,
            )

            # Если в тихой позиции все топ-N ходы почти равны по оценке и не удалось выполнить
            # гарантию «слабее соперника + очки ниже соперника», расширяем поиск до топ-12.
            if (
                acc_cfg.normalized_percent() < 100
                and decision.reason in ("safe_fallback", "weaker_than_opp_max_safe_drop")
                and top_n < 12
                and engine_best.side_cp > -80
            ) and (
                opp_quality is not None
                or (
                    req.game_context is not None
                    and req.game_context.opponent_avg_accuracy is not None
                )
            ):
                wide_infos = self._engine.analyse(
                    board, chess.engine.Limit(time=min(0.35, search_sec)), multipv=12
                )
                wide_list = wide_infos if isinstance(wide_infos, list) else [wide_infos]
                wide_cands = _infos_to_candidates(board, wide_list)
                if len(wide_cands) > len(candidates):
                    decision = self._accuracy_limiter.select_move(
                        board=board,
                        candidates=wide_cands,
                        config=acc_cfg,
                        opponent_last=opp_quality,
                        game_context=req.game_context,
                    )

            sel = decision.selected
            pv_san = sel.pv_san or _extract_pv_san(board, [], max_plies=6)

            self._on_result(
                AnalysisResult(
                    fen=req.fen,
                    # Истинный лучший ход Stockfish — для корректной работы GameReviewTracker!
                    best_move_uci=engine_best.move_uci,
                    best_move_san=engine_best.move_san,
                    from_square=engine_best.from_square,
                    to_square=engine_best.to_square,
                    score_text=engine_best.score_text,
                    score_cp=engine_best.score_cp,
                    mate=engine_best.mate,
                    pv_san=engine_best.pv_san,
                    depth=engine_best.depth,
                    eval_only=False,
                    # Выбранный ход (может быть ослаблен) — для отображения в UI и Mini HUD
                    recommended_move_uci=sel.move_uci,
                    recommended_move_san=sel.move_san,
                    recommended_from_square=sel.from_square,
                    recommended_to_square=sel.to_square,
                    recommended_pv_san=pv_san,
                    accuracy_limited=decision.was_limited,
                    accuracy_reason=decision.reason,
                    accuracy_selected_rank=sel.rank,
                    accuracy_cp_loss=sel.cp_loss,
                    accuracy_move_percent=round(sel.move_accuracy, 1),
                    accuracy_projected_game_percent=(
                        round(decision.projected_player_game_accuracy, 1)
                        if decision.projected_player_game_accuracy is not None
                        else None
                    ),
                    opponent_prev_fen=opp_quality.prev_fen if opp_quality else None,
                    opponent_prev_score_cp=opp_quality.prev_score_cp if opp_quality else None,
                    opponent_prev_mate=opp_quality.prev_mate if opp_quality else None,
                    opponent_prev_score_text=opp_quality.prev_score_text if opp_quality else None,
                    opponent_prev_best_uci=opp_quality.prev_best_uci if opp_quality else None,
                    opponent_prev_best_san=opp_quality.prev_best_san if opp_quality else None,
                )
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
            self._handle_engine_failure(exc)

    def _evaluate_opponent_last_move(
        self,
        opp_prev_fen: str,
        opp_move_uci: str,
        current_best_white_cp: int | None,
        current_best_white_mate: int | None,
    ) -> OpponentMoveQuality | None:
        """Быстро оценивает позицию до хода соперника для измерения силы его хода."""
        if self._engine is None:
            return None
        try:
            prev_board = chess.Board(opp_prev_fen)
        except ValueError:
            return None
        if prev_board.is_game_over():
            return None

        try:
            opp_limit = chess.engine.Limit(time=0.12)
            opp_info = self._engine.analyse(prev_board, opp_limit)
            opp_pv = opp_info.get("pv", [])
            opp_best_move: chess.Move | None = opp_pv[0] if opp_pv else None
            opp_best_uci = opp_best_move.uci() if opp_best_move else None
            opp_best_san = prev_board.san(opp_best_move) if opp_best_move else None
            opp_score_text, opp_score_cp, opp_mate = _format_score(opp_info.get("score"))

            return build_opponent_move_quality(
                opponent_prev_board=prev_board,
                opponent_move_uci=opp_move_uci,
                prev_best_uci=opp_best_uci,
                prev_best_san=opp_best_san,
                prev_score_cp=opp_score_cp,
                prev_mate=opp_mate,
                prev_score_text=opp_score_text,
                current_best_white_cp=current_best_white_cp,
                current_best_white_mate=current_best_white_mate,
            )
        except (chess.engine.EngineTerminatedError, chess.engine.EngineError, OSError) as exc:
            logger.warning("Failed to evaluate opponent previous position: %s", exc)
            return None

    def _handle_engine_failure(self, exc: Exception) -> None:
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
            AnalysisResult(fen="", error=f"Ошибка Stockfish: {exc}")
        )


def _extract_pv_san(
    board: chess.Board,
    pv: list[chess.Move],
    max_plies: int = 6,
) -> list[str]:
    """Преобразует список ходов principal variation в формат SAN."""
    pv_san: list[str] = []
    temp_board = board.copy(stack=False)
    for mv in pv[:max_plies]:
        if mv in temp_board.legal_moves:
            pv_san.append(temp_board.san(mv))
            temp_board.push(mv)
        else:
            break
    return pv_san


def _score_to_side_cp(
    score_cp: int | None,
    mate: int | None,
    turn_is_white: bool,
) -> int:
    """Переводит оценку Stockfish в сантипешки с точки зрения стороны, делающей ход."""
    if mate is not None:
        return 1000 if mate > 0 else -1000
    cp = int(score_cp) if score_cp is not None else 0
    return cp if turn_is_white else -cp


def _score_to_side_mate(
    mate: int | None,
    turn_is_white: bool,
) -> int | None:
    """Возвращает знак мата относительно стороны, делающей ход (>0 матуем мы, <0 матуют нас)."""
    if mate is None:
        return None
    return mate if turn_is_white else -mate


def _infos_to_candidates(
    board: chess.Board,
    infos: list[dict[str, object]],
) -> list[MoveCandidate]:
    """Преобразует список MultiPV-ответов Stockfish в список MoveCandidate."""
    candidates: list[MoveCandidate] = []
    seen_uci: set[str] = set()
    turn_is_white = board.turn == chess.WHITE

    for info in infos:
        pv = info.get("pv", [])
        if not pv:
            continue
        move: chess.Move = pv[0]  # type: ignore[assignment]
        if move not in board.legal_moves:
            continue
        uci = move.uci()
        if uci in seen_uci:
            continue
        seen_uci.add(uci)

        score_text, score_cp, mate = _format_score(info.get("score"))  # type: ignore[arg-type]
        depth_raw = info.get("depth")
        candidates.append(
            MoveCandidate(
                move_uci=uci,
                move_san=board.san(move),
                from_square=move.from_square,
                to_square=move.to_square,
                rank=len(candidates) + 1,
                score_cp=score_cp,
                mate=mate,
                score_text=score_text,
                pv_san=_extract_pv_san(board, pv, max_plies=6),
                depth=int(depth_raw) if depth_raw is not None else None,
                side_cp=_score_to_side_cp(score_cp, mate, turn_is_white),
                side_mate=_score_to_side_mate(mate, turn_is_white),
            )
        )
    return candidates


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
