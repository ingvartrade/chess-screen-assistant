from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Literal

import chess
import numpy as np

from piece_recognizer import PieceRecognizer
from screen_capture import (
    compute_frame_diff,
    compute_square_diff_matrix,
    compute_square_occupancy_matrix,
    detect_occupied_squares,
)


logger = logging.getLogger(__name__)

EventKind = Literal[
    "synced",
    "no_change",
    "animating",
    "pending_confirm",
    "move_confirmed",
    "needs_verification",
]


@dataclass
class TrackerEvent:
    kind: EventKind
    move_uci: str | None = None
    move_san: str | None = None
    confirmed_moves: list[tuple[str, str]] = field(default_factory=list)
    confirm_count: int = 0
    confirm_required: int = 2
    sync_matched: int = 64
    message: str = ""


@dataclass
class SyncResult:
    ok: bool
    recovered: bool
    sync_matched: int
    applied_moves: list[tuple[str, str]] = field(default_factory=list)
    message: str = ""


class BoardTracker:
    """Tracks chess.Board state using visual diffs, 64-square occupancy verification, and 1/2-ply search."""

    def __init__(
        self,
        player_color: str = "white",
        frame_diff_threshold: float = 12.0,
        confirm_frames: int = 2,
    ) -> None:
        self._lock = threading.RLock()
        self._board = chess.Board()
        self._san_history: list[str] = []
        self._player_color = "black" if player_color.lower() == "black" else "white"
        self._frame_diff_threshold = float(frame_diff_threshold)
        self._confirm_frames = max(1, int(confirm_frames))

        self._reference_frame: np.ndarray | None = None
        self._last_frame: np.ndarray | None = None
        self._pending_seq: tuple[chess.Move, ...] | None = None
        self._pending_count: int = 0
        self._ambiguous_count: int = 0
        self._last_sync_matched: int = 64
        self._recognizer = PieceRecognizer()

    @property
    def player_color(self) -> str:
        with self._lock:
            return self._player_color

    def update_settings(
        self,
        player_color: str | None = None,
        frame_diff_threshold: float | None = None,
        confirm_frames: int | None = None,
    ) -> None:
        with self._lock:
            if player_color is not None:
                new_color = "black" if player_color.lower() == "black" else "white"
                if new_color != self._player_color:
                    self._player_color = new_color
                    self._reset_pending_unlocked()
            if frame_diff_threshold is not None:
                self._frame_diff_threshold = max(2.0, float(frame_diff_threshold))
            if confirm_frames is not None:
                self._confirm_frames = max(1, int(confirm_frames))

    def get_board_copy(self) -> chess.Board:
        with self._lock:
            return self._board.copy(stack=True)

    def get_fen(self) -> str:
        with self._lock:
            return self._board.fen()

    def get_san_history(self) -> list[str]:
        with self._lock:
            return list(self._san_history)

    def get_last_move(self) -> chess.Move | None:
        with self._lock:
            return self._board.peek() if self._board.move_stack else None

    def get_last_frame_copy(self) -> np.ndarray | None:
        with self._lock:
            return None if self._last_frame is None else self._last_frame.copy()

    def is_player_turn(self) -> bool:
        with self._lock:
            if self._player_color == "white":
                return self._board.turn == chess.WHITE
            return self._board.turn == chess.BLACK

    def is_game_over(self) -> bool:
        with self._lock:
            return self._board.is_game_over()

    def invalidate_reference(self) -> None:
        with self._lock:
            self._reference_frame = None
            self._last_frame = None
            self._reset_pending_unlocked()

    def sync_reference_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._reference_frame = frame_bgr.copy()
            self._last_frame = frame_bgr.copy()
            self._reset_pending_unlocked()

    def reset_game(self) -> None:
        with self._lock:
            self._board = chess.Board()
            self._san_history.clear()
            self._reference_frame = None
            self._last_frame = None
            self._last_sync_matched = 64
            self._reset_pending_unlocked()

    def set_fen(self, fen: str) -> None:
        cleaned = fen.strip()
        new_board = chess.Board(cleaned)
        with self._lock:
            self._board = new_board
            self._san_history.clear()
            self._reference_frame = None
            self._last_frame = None
            self._reset_pending_unlocked()

    def apply_manual_move(self, move_text: str) -> tuple[str, str]:
        """Parse and push a single UCI or SAN move. Returns (uci, san)."""
        token = move_text.strip()
        if not token:
            raise ValueError("Пустой ход.")

        with self._lock:
            move = self._parse_single_move(self._board, token)
            san = self._board.san(move)
            self._board.push(move)
            self._san_history.append(san)
            self._reference_frame = None
            self._last_frame = None
            self._reset_pending_unlocked()
            return move.uci(), san

    def load_pgn_or_move_list(self, raw_text: str) -> int:
        """Load a full PGN, numbered move list (from Chess.com/Lichess), or UCI sequence."""
        text = raw_text.strip()
        if not text:
            raise ValueError("Пустой список ходов.")

        # Extract optional [FEN "..."] header if present.
        fen_match = re.search(r'\[FEN\s+"([^"]+)"\]', text)
        board = chess.Board(fen_match.group(1)) if fen_match else chess.Board()

        # Strip PGN header lines, comments, NAGs, variations, and result markers.
        cleaned = re.sub(r"\[[^\]]*\]", " ", text)
        cleaned = re.sub(r"\{[^}]*\}", " ", cleaned)
        cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
        cleaned = re.sub(r"\$\d+", " ", cleaned)
        cleaned = re.sub(r"\d+\.(\.\.)?", " ", cleaned)

        tokens = [
            tok.strip()
            for tok in cleaned.split()
            if tok.strip() and tok.strip() not in ("1-0", "0-1", "1/2-1/2", "*")
        ]
        if not tokens:
            raise ValueError("Не найдено ни одного хода в тексте.")

        san_history: list[str] = []
        for idx, tok in enumerate(tokens, start=1):
            try:
                move = self._parse_single_move(board, tok)
            except ValueError as exc:
                raise ValueError(f"Ошибка на ходе #{idx} ('{tok}'): {exc}") from exc
            san_history.append(board.san(move))
            board.push(move)

        with self._lock:
            self._board = board
            self._san_history = san_history
            self._reference_frame = None
            self._last_frame = None
            self._reset_pending_unlocked()

        return len(san_history)

    def undo_move(self) -> bool:
        with self._lock:
            if not self._board.move_stack:
                return False
            self._board.pop()
            if self._san_history:
                self._san_history.pop()
            self._reference_frame = None
            self._last_frame = None
            self._reset_pending_unlocked()
            return True

    def sync_with_live_frame(self, frame_bgr: np.ndarray) -> SyncResult:
        """Sync chess.Board with live screen: auto-recover 1-2 moves or read all 64 squares directly."""
        occ_energy = compute_square_occupancy_matrix(frame_bgr)
        occupied_mask = detect_occupied_squares(occ_energy)

        with self._lock:
            player_color = self._player_color
            board_snap = self._board.copy(stack=True)
            cam_bb = self._mask_to_bitboard_unlocked(occupied_mask)
            mismatch_now = (self._board.occupied ^ cam_bb).bit_count()

        # Check full piece-level accuracy (catches captured/replaced pieces on same square, e.g. missing Queen).
        piece_mismatch = self._recognizer.count_piece_mismatches(
            frame_bgr, board_snap, player_color
        )
        effective_mismatch = (
            max(mismatch_now, piece_mismatch) if piece_mismatch is not None else mismatch_now
        )

        with self._lock:
            self._last_sync_matched = 64 - effective_mismatch

            # Auto-calibrate templates if we are on the starting position and occupancy matches 64/64.
            if (
                mismatch_now == 0
                and self._board.board_fen() == chess.STARTING_BOARD_FEN
                and not self._recognizer.is_calibrated
            ):
                self._recognizer.calibrate_from_board(frame_bgr, self._board, self._player_color)

            if effective_mismatch == 0:
                self._reference_frame = frame_bgr.copy()
                self._last_frame = frame_bgr.copy()
                self._reset_pending_unlocked()
                return SyncResult(
                    ok=True,
                    recovered=False,
                    sync_matched=64,
                    message="Доска полностью синхронизирована с экраном (64/64 клеток).",
                )

            # 1. Try 1-ply or 2-ply forward recovery from current board (verifying piece types if calibrated).
            if mismatch_now > 0:
                seq = self._find_exact_occupancy_sequence_unlocked(
                    self._board, cam_bb, max_depth=2
                )
                if seq is not None:
                    trial_after = self._board.copy(stack=False)
                    for mv in seq:
                        trial_after.push(mv)
                    pm = self._recognizer.count_piece_mismatches(
                        frame_bgr, trial_after, self._player_color
                    )
                    if pm is None or pm == 0:
                        applied = self._push_sequence_unlocked(seq, frame_bgr)
                        self._last_sync_matched = 64
                        moves_str = " ".join(san for _, san in applied)
                        return SyncResult(
                            ok=True,
                            recovered=True,
                            sync_matched=64,
                            applied_moves=applied,
                            message=f"Автосинхронизация догнала ходы: {moves_str} (64/64).",
                        )

            # 2. Try undoing 1 potentially hallucinated move and finding exact 1-ply or 2-ply match.
            if self._board.move_stack:
                trial = self._board.copy(stack=True)
                trial.pop()
                pm_undo = self._recognizer.count_piece_mismatches(
                    frame_bgr, trial, self._player_color
                )
                if (trial.occupied ^ cam_bb).bit_count() == 0 and (pm_undo is None or pm_undo == 0):
                    self._board.pop()
                    if self._san_history:
                        self._san_history.pop()
                    self._reference_frame = frame_bgr.copy()
                    self._last_frame = frame_bgr.copy()
                    self._reset_pending_unlocked()
                    self._last_sync_matched = 64
                    return SyncResult(
                        ok=True,
                        recovered=True,
                        sync_matched=64,
                        message="Автосинхронизация откатила лишний ход (64/64).",
                    )

                alt_seq = self._find_exact_occupancy_sequence_unlocked(
                    trial, cam_bb, max_depth=2
                )
                if alt_seq is not None:
                    trial_alt = trial.copy(stack=False)
                    for mv in alt_seq:
                        trial_alt.push(mv)
                    pm_alt = self._recognizer.count_piece_mismatches(
                        frame_bgr, trial_alt, self._player_color
                    )
                    if pm_alt is None or pm_alt == 0:
                        self._board.pop()
                        if self._san_history:
                            self._san_history.pop()
                        applied = self._push_sequence_unlocked(alt_seq, frame_bgr)
                        self._last_sync_matched = 64
                        moves_str = " ".join(san for _, san in applied)
                        return SyncResult(
                            ok=True,
                            recovered=True,
                            sync_matched=64,
                            applied_moves=applied,
                            message=f"Автосинхронизация исправила последний ход на: {moves_str} (64/64).",
                        )

        # 3. Full visual 64-square board scan: directly read every piece currently on the screen!
        turn_color = chess.WHITE if player_color == "white" else chess.BLACK
        scanned_board, piece_count, scan_msg = self._recognizer.recognize_board(
            frame_bgr, player_color, turn_color
        )
        if scanned_board is not None:
            with self._lock:
                self._board = scanned_board
                self._san_history.clear()
                self._reference_frame = frame_bgr.copy()
                self._last_frame = frame_bgr.copy()
                self._reset_pending_unlocked()
                self._last_sync_matched = 64
            logger.info("Full visual board rescan succeeded: %d pieces | FEN=%s", piece_count, scanned_board.fen())
            return SyncResult(
                ok=True,
                recovered=True,
                sync_matched=64,
                message=f"Полное считывание доски с экрана: {piece_count} фигур (64/64).",
            )

        return SyncResult(
            ok=False,
            recovered=False,
            sync_matched=64 - effective_mismatch,
            message=(
                f"Рассинхронизация: не совпадает {effective_mismatch} клеток из 64. {scan_msg}"
            ),
        )

    def process_frame(self, frame_bgr: np.ndarray) -> TrackerEvent:
        """Analyze a newly captured board frame without holding the lock during CV work."""
        # Run OpenCV computations outside the lock so the UI thread never blocks.
        occ_energy = compute_square_occupancy_matrix(frame_bgr)
        occupied_mask = detect_occupied_squares(occ_energy)

        with self._lock:
            ref_frame = None if self._reference_frame is None else self._reference_frame
            last_frame = None if self._last_frame is None else self._last_frame
            board_snap = self._board.copy(stack=True)
            player_color = self._player_color
            threshold = self._frame_diff_threshold
            confirm_req = self._confirm_frames

        cam_bb = self._mask_to_bitboard(occupied_mask, player_color)
        mismatch_now = (board_snap.occupied ^ cam_bb).bit_count()
        sync_matched = 64 - mismatch_now

        if ref_frame is None:
            if (
                mismatch_now == 0
                and board_snap.board_fen() == chess.STARTING_BOARD_FEN
            ):
                self._recognizer.calibrate_from_board(frame_bgr, board_snap, player_color)
            elif mismatch_now > 0 and not board_snap.is_game_over():
                # Auto-catchup if 1-2 moves were already played before Start (e.g. opponent's 1st move).
                catchup_seq = self._find_exact_occupancy_sequence_unlocked(
                    board_snap.copy(stack=False), cam_bb, max_depth=2
                )
                if catchup_seq is not None:
                    with self._lock:
                        if self._board.fen() == board_snap.fen():
                            applied = self._push_sequence_unlocked(catchup_seq, frame_bgr)
                            self._last_sync_matched = 64
                            last_uci, last_san = applied[-1]
                            moves_str = ", ".join(f"{san} ({uci})" for uci, san in applied)
                            logger.info("Auto-catchup on start: %s | sync=64/64", moves_str)
                            return TrackerEvent(
                                kind="move_confirmed",
                                move_uci=last_uci,
                                move_san=last_san,
                                confirmed_moves=applied,
                                confirm_count=confirm_req,
                                confirm_required=confirm_req,
                                sync_matched=64,
                                message=f"Автодогон при старте: {moves_str}",
                            )
            with self._lock:
                self._reference_frame = frame_bgr.copy()
                self._last_frame = frame_bgr.copy()
                self._last_sync_matched = sync_matched
                self._reset_pending_unlocked()
            return TrackerEvent(
                kind="synced",
                sync_matched=sync_matched,
                message=f"Эталонный кадр синхронизирован ({sync_matched}/64 клеток).",
            )

        # Require every square to be still between consecutive frames (catches mid-drag / piece slides).
        if last_frame is not None:
            inter_sq_diff = compute_square_diff_matrix(last_frame, frame_bgr)
            max_inter_sq = float(np.max(inter_sq_diff))
            if max_inter_sq > max(9.0, threshold * 0.65):
                with self._lock:
                    self._last_frame = frame_bgr.copy()
                    self._last_sync_matched = sync_matched
                    self._pending_seq = None
                    self._pending_count = 0
                return TrackerEvent(
                    kind="animating",
                    sync_matched=sync_matched,
                    message="Идёт движение на доске...",
                )

        if board_snap.is_game_over():
            with self._lock:
                self._last_frame = frame_bgr.copy()
                self._last_sync_matched = sync_matched
            return TrackerEvent(
                kind="no_change",
                sync_matched=sync_matched,
                message="Партия завершена.",
            )

        diff_matrix = compute_square_diff_matrix(ref_frame, frame_bgr)
        max_square_diff = float(np.max(diff_matrix))

        if max_square_diff < threshold and mismatch_now == 0:
            with self._lock:
                self._last_frame = frame_bgr.copy()
                self._last_sync_matched = sync_matched
                self._pending_seq = None
                self._pending_count = 0
                self._ambiguous_count = 0
            return TrackerEvent(kind="no_change", sync_matched=sync_matched)

        best_seq, confidence = self._match_moves_stateless(
            board_snap, diff_matrix, cam_bb, player_color, threshold
        )

        with self._lock:
            self._last_frame = frame_bgr.copy()
            self._last_sync_matched = sync_matched

            # Discard result if board was modified manually while CV was running.
            if self._board.fen() != board_snap.fen():
                return TrackerEvent(kind="no_change", sync_matched=sync_matched)

            if not best_seq:
                self._pending_seq = None
                self._pending_count = 0
                if mismatch_now > 0 or max_square_diff >= threshold:
                    self._ambiguous_count += 1
                    if self._ambiguous_count >= confirm_req + 2:
                        # Attempt automatic live self-recovery (1-2 missed moves) before asking user.
                        if mismatch_now > 0 and not self._board.is_game_over():
                            auto_seq = self._find_exact_occupancy_sequence_unlocked(
                                self._board.copy(stack=False), cam_bb, max_depth=2
                            )
                            if auto_seq is not None:
                                applied = self._push_sequence_unlocked(auto_seq, frame_bgr)
                                self._last_sync_matched = 64
                                last_uci, last_san = applied[-1]
                                moves_str = ", ".join(f"{san} ({uci})" for uci, san in applied)
                                logger.info("Live auto-recovered: %s | sync=64/64", moves_str)
                                return TrackerEvent(
                                    kind="move_confirmed",
                                    move_uci=last_uci,
                                    move_san=last_san,
                                    confirmed_moves=applied,
                                    confirm_count=confirm_req,
                                    confirm_required=confirm_req,
                                    sync_matched=64,
                                    message=f"Автовосстановление хода: {moves_str}",
                                )
                        return TrackerEvent(
                            kind="needs_verification",
                            sync_matched=sync_matched,
                            message=(
                                f"Рассинхронизация ({sync_matched}/64 клеток). "
                                "Нажмите «Синхр. с экраном» или вставьте список ходов (PGN)."
                            ),
                        )
                return TrackerEvent(kind="no_change", sync_matched=sync_matched)

            self._ambiguous_count = 0
            if self._pending_seq == best_seq:
                self._pending_count += 1
            else:
                self._pending_seq = best_seq
                self._pending_count = 1

            seq_label = " ".join(m.uci() for m in best_seq)
            if self._pending_count < confirm_req:
                return TrackerEvent(
                    kind="pending_confirm",
                    move_uci=best_seq[-1].uci(),
                    confirm_count=self._pending_count,
                    confirm_required=confirm_req,
                    sync_matched=sync_matched,
                    message=(
                        f"Подтверждение хода {seq_label} "
                        f"({self._pending_count}/{confirm_req})..."
                    ),
                )

            applied = self._push_sequence_unlocked(best_seq, frame_bgr)
            new_mismatch = (self._board.occupied ^ cam_bb).bit_count()
            self._last_sync_matched = 64 - new_mismatch
            last_uci, last_san = applied[-1]
            moves_str = ", ".join(f"{san} ({uci})" for uci, san in applied)
            logger.info(
                "Confirmed %s | conf=%.1f | sync=%d/64",
                moves_str,
                confidence,
                self._last_sync_matched,
            )
            return TrackerEvent(
                kind="move_confirmed",
                move_uci=last_uci,
                move_san=last_san,
                confirmed_moves=applied,
                confirm_count=confirm_req,
                confirm_required=confirm_req,
                sync_matched=self._last_sync_matched,
                message=f"Зафиксирован ход: {moves_str}",
            )

    def _push_sequence_unlocked(
        self, seq: tuple[chess.Move, ...], frame_bgr: np.ndarray
    ) -> list[tuple[str, str]]:
        applied: list[tuple[str, str]] = []
        for mv in seq:
            san = self._board.san(mv)
            self._board.push(mv)
            self._san_history.append(san)
            applied.append((mv.uci(), san))
        self._reference_frame = frame_bgr.copy()
        self._last_frame = frame_bgr.copy()
        self._reset_pending_unlocked()
        return applied

    def _reset_pending_unlocked(self) -> None:
        self._pending_seq = None
        self._pending_count = 0
        self._ambiguous_count = 0

    @staticmethod
    def _parse_single_move(board: chess.Board, token: str) -> chess.Move:
        cleaned = token.strip().rstrip("!?+#")
        try:
            candidate = chess.Move.from_uci(cleaned.lower())
            if candidate in board.legal_moves:
                return candidate
        except ValueError:
            pass
        try:
            return board.parse_san(token.strip())
        except ValueError as exc:
            raise ValueError(f"Некорректный или нелегальный ход: '{token}'.") from exc

    @staticmethod
    def _square_to_grid_rc_for_color(square: chess.Square, player_color: str) -> tuple[int, int]:
        file_idx = chess.square_file(square)
        rank_idx = chess.square_rank(square)
        if player_color == "white":
            return 7 - rank_idx, file_idx
        return rank_idx, 7 - file_idx

    def _square_to_grid_rc(self, square: chess.Square) -> tuple[int, int]:
        return self._square_to_grid_rc_for_color(square, self._player_color)

    @classmethod
    def _mask_to_bitboard(cls, occupied_mask: np.ndarray, player_color: str) -> int:
        bb = 0
        for sq in range(64):
            r, c = cls._square_to_grid_rc_for_color(sq, player_color)
            if bool(occupied_mask[r, c]):
                bb |= 1 << sq
        return bb

    def _mask_to_bitboard_unlocked(self, occupied_mask: np.ndarray) -> int:
        return self._mask_to_bitboard(occupied_mask, self._player_color)

    def _expected_changed_squares(
        self, board: chess.Board, move: chess.Move
    ) -> set[chess.Square]:
        squares = {move.from_square, move.to_square}
        if board.is_castling(move):
            rank = chess.square_rank(move.from_square)
            if chess.square_file(move.to_square) > chess.square_file(move.from_square):
                squares.add(chess.square(7, rank))
                squares.add(chess.square(5, rank))
            else:
                squares.add(chess.square(0, rank))
                squares.add(chess.square(3, rank))
        elif board.is_en_passant(move):
            ep_captured = chess.square(
                chess.square_file(move.to_square),
                chess.square_rank(move.from_square),
            )
            squares.add(ep_captured)
        return squares

    @staticmethod
    def _allowed_clearing_squares(board: chess.Board) -> set[chess.Square]:
        """Squares whose UI highlight (last move / check) is expected to disappear on the next move."""
        allowed: set[chess.Square] = set()
        if board.move_stack:
            prev = board.peek()
            allowed.add(prev.from_square)
            allowed.add(prev.to_square)
            from_file = chess.square_file(prev.from_square)
            to_file = chess.square_file(prev.to_square)
            if abs(to_file - from_file) == 2:
                rank = chess.square_rank(prev.from_square)
                if to_file > from_file:
                    allowed.update({chess.square(7, rank), chess.square(5, rank)})
                else:
                    allowed.update({chess.square(0, rank), chess.square(3, rank)})
        if board.is_check():
            king_sq = board.king(board.turn)
            if king_sq is not None:
                allowed.add(king_sq)
        return allowed

    def _match_moves_stateless(
        self,
        board: chess.Board,
        diff_matrix: np.ndarray,
        cam_bb: int,
        player_color: str,
        threshold: float,
    ) -> tuple[tuple[chess.Move, ...] | None, float]:
        sq_diffs = np.zeros(64, dtype=np.float32)
        for sq in range(64):
            r, c = self._square_to_grid_rc_for_color(sq, player_color)
            sq_diffs[sq] = diff_matrix[r, c]

        allowed_clearing = self._allowed_clearing_squares(board)
        active_threshold = threshold * 0.65
        active_squares = {sq for sq in range(64) if sq_diffs[sq] >= active_threshold}

        if len(active_squares) > 16:
            return None, 0.0

        # 1. Try 1-ply legal moves with bitboard occupancy verification.
        best_1ply, score_1ply, mismatch_1ply = self._search_one_ply(
            board, sq_diffs, active_squares, allowed_clearing, cam_bb, threshold
        )
        if best_1ply is not None and mismatch_1ply <= 1:
            return (best_1ply,), score_1ply

        # 2. Fallback: 2-ply search for fast bot replies (2 half-moves between captures).
        best_2ply, score_2ply, mismatch_2ply = self._search_two_ply(
            board, sq_diffs, active_squares, allowed_clearing, cam_bb, threshold
        )
        if best_2ply is not None and mismatch_2ply <= 1:
            return best_2ply, score_2ply

        # 3. Allow <=2 mismatches only when 1-ply diff is very strong.
        if best_1ply is not None and mismatch_1ply <= 2 and score_1ply >= threshold:
            return (best_1ply,), score_1ply

        return None, 0.0

    def _search_one_ply(
        self,
        board: chess.Board,
        sq_diffs: np.ndarray,
        active_squares: set[int],
        allowed_clearing: set[int],
        cam_bb: int,
        threshold: float,
    ) -> tuple[chess.Move | None, float, int]:
        best_move: chess.Move | None = None
        best_score = -1e9
        second_score = -1e9
        best_mismatch = 64

        seen: set[tuple[int, int, int | None]] = set()
        for move in board.legal_moves:
            if move.promotion is not None and move.promotion != chess.QUEEN:
                continue
            key = (move.from_square, move.to_square, move.promotion)
            if key in seen:
                continue
            seen.add(key)

            expected = self._expected_changed_squares(board, move)
            exp_vals = [float(sq_diffs[sq]) for sq in expected]
            min_exp = min(exp_vals)
            mean_exp = float(np.mean(exp_vals))

            if min_exp < threshold * 0.40:
                continue

            board.push(move)
            mismatch = (board.occupied ^ cam_bb).bit_count()
            board.pop()

            endpoint_penalty = 0.0
            if (cam_bb >> move.from_square) & 1:
                endpoint_penalty += 40.0
            if not ((cam_bb >> move.to_square) & 1):
                endpoint_penalty += 40.0

            ignored = expected | allowed_clearing
            other_vals = [float(sq_diffs[sq]) for sq in range(64) if sq not in ignored]
            other_vals.sort(reverse=True)
            top_noise = float(np.mean(other_vals[:3])) if other_vals else 0.0

            extra_active = len(active_squares - ignored)
            missing_active = len(expected - active_squares)

            score = (
                mean_exp
                + 0.35 * min_exp
                - 1.25 * top_noise
                - 3.5 * extra_active
                - 4.5 * missing_active
                - 24.0 * mismatch
                - endpoint_penalty
            )

            if score > best_score:
                second_score = best_score
                best_score = score
                best_move = move
                best_mismatch = mismatch
            elif score > second_score:
                second_score = score

        if best_move is None:
            return None, 0.0, 64
        if best_score < threshold * 0.40:
            return None, 0.0, 64
        if second_score > -1e8 and (best_score - second_score) < 1.0:
            return None, 0.0, 64

        return best_move, best_score, best_mismatch

    def _search_two_ply(
        self,
        board: chess.Board,
        sq_diffs: np.ndarray,
        active_squares: set[int],
        allowed_clearing: set[int],
        cam_bb: int,
        threshold: float,
    ) -> tuple[tuple[chess.Move, chess.Move] | None, float, int]:
        """Detect two consecutive half-moves (e.g. player move + instant bot reply)."""
        if len(active_squares) < 2:
            return None, 0.0, 64

        best_pair: tuple[chess.Move, chess.Move] | None = None
        best_score = -1e9
        second_score = -1e9
        best_mismatch = 64

        candidate_m1: list[chess.Move] = []
        for m1 in board.legal_moves:
            if m1.promotion is not None and m1.promotion != chess.QUEEN:
                continue
            if (
                sq_diffs[m1.from_square] >= threshold * 0.45
                or sq_diffs[m1.to_square] >= threshold * 0.45
            ):
                candidate_m1.append(m1)

        for m1 in candidate_m1:
            exp1 = self._expected_changed_squares(board, m1)
            board.push(m1)
            for m2 in board.legal_moves:
                if m2.promotion is not None and m2.promotion != chess.QUEEN:
                    continue
                if (
                    sq_diffs[m2.from_square] < threshold * 0.40
                    and sq_diffs[m2.to_square] < threshold * 0.40
                ):
                    continue

                exp2 = self._expected_changed_squares(board, m2)
                board.push(m2)
                mismatch = (board.occupied ^ cam_bb).bit_count()
                board.pop()

                if mismatch > 1:
                    continue

                expected = exp1 | exp2
                exp_vals = [float(sq_diffs[sq]) for sq in expected]
                mean_exp = float(np.mean(exp_vals))
                ignored = expected | allowed_clearing
                extra_active = len(active_squares - ignored)
                score = mean_exp - 26.0 * mismatch - 4.0 * extra_active

                if score > best_score:
                    second_score = best_score
                    best_score = score
                    best_pair = (m1, m2)
                    best_mismatch = mismatch
                elif score > second_score:
                    second_score = score
            board.pop()

        if best_pair is None or best_score < threshold * 0.45:
            return None, 0.0, 64
        if second_score > -1e8 and (best_score - second_score) < 1.0:
            return None, 0.0, 64
        return best_pair, best_score, best_mismatch

    def _find_exact_occupancy_sequence_unlocked(
        self,
        start_board: chess.Board,
        cam_bb: int,
        max_depth: int = 2,
    ) -> tuple[chess.Move, ...] | None:
        """Find a unique legal 1-ply or 2-ply sequence matching the live 64-square occupancy."""
        matches_1: list[tuple[chess.Move, ...]] = []
        for m1 in start_board.legal_moves:
            if m1.promotion is not None and m1.promotion != chess.QUEEN:
                continue
            start_board.push(m1)
            if (start_board.occupied ^ cam_bb).bit_count() == 0:
                matches_1.append((m1,))
            start_board.pop()

        if len(matches_1) == 1:
            return matches_1[0]

        if max_depth < 2:
            return None

        diff_bb = start_board.occupied ^ cam_bb
        matches_2: list[tuple[chess.Move, ...]] = []
        for m1 in start_board.legal_moves:
            if m1.promotion is not None and m1.promotion != chess.QUEEN:
                continue
            if not (diff_bb & ((1 << m1.from_square) | (1 << m1.to_square))):
                continue
            start_board.push(m1)
            for m2 in start_board.legal_moves:
                if m2.promotion is not None and m2.promotion != chess.QUEEN:
                    continue
                start_board.push(m2)
                if (start_board.occupied ^ cam_bb).bit_count() == 0:
                    matches_2.append((m1, m2))
                start_board.pop()
                if len(matches_2) > 2:
                    break
            start_board.pop()
            if len(matches_2) > 2:
                break

        if len(matches_2) == 1:
            return matches_2[0]
        return None
