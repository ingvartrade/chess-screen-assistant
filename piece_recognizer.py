from __future__ import annotations

import logging
from pathlib import Path

import chess
import cv2
import numpy as np

from config import PROJECT_DIR
from screen_capture import (
    BOARD_NORM_SIZE,
    CELL_SIZE,
    compute_square_occupancy_matrix,
    detect_occupied_squares,
    normalize_board_frame,
)


logger = logging.getLogger(__name__)

DEFAULT_TEMPLATES_PATH = PROJECT_DIR / "piece_templates.npz"
ALL_PIECE_SYMBOLS = ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")


class PieceRecognizer:
    """Self-calibrating 12-piece visual recognizer using background-invariant Sobel shapes + interior brightness."""

    def __init__(self, templates_path: Path = DEFAULT_TEMPLATES_PATH) -> None:
        self._path = templates_path
        self._shapes: dict[str, np.ndarray] = {}
        self._color_thresh: float = 156.0
        self._load_if_exists()

    @property
    def is_calibrated(self) -> bool:
        return len(self._shapes) == 12

    def _load_if_exists(self) -> None:
        if not self._path.is_file():
            return
        try:
            data = np.load(self._path)
            loaded: dict[str, np.ndarray] = {}
            for sym in ALL_PIECE_SYMBOLS:
                key = f"shape_{sym}"
                if key in data:
                    loaded[sym] = np.asarray(data[key], dtype=np.float32)
            if len(loaded) == 12 and "color_thresh" in data:
                self._shapes = loaded
                self._color_thresh = float(data["color_thresh"])
                logger.info("Loaded calibrated piece templates from %s", self._path)
        except Exception as exc:
            logger.warning("Failed to load piece templates: %s", exc)

    def _save(self) -> None:
        if not self.is_calibrated:
            return
        payload: dict[str, np.ndarray] = {
            "color_thresh": np.asarray(self._color_thresh, dtype=np.float32)
        }
        for sym, vec in self._shapes.items():
            payload[f"shape_{sym}"] = vec.astype(np.float32)
        try:
            np.savez(self._path, **payload)
            logger.info("Saved calibrated piece templates to %s", self._path)
        except OSError as exc:
            logger.warning("Failed to save piece templates: %s", exc)

    @staticmethod
    def _square_to_rc(sq: chess.Square, player_color: str) -> tuple[int, int]:
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        if player_color == "white":
            return 7 - rank_idx, file_idx
        return rank_idx, 7 - file_idx

    @staticmethod
    def _extract_square_features(
        frame_bgr: np.ndarray,
    ) -> tuple[np.ndarray, dict[tuple[int, int], tuple[np.ndarray, float]]]:
        norm = normalize_board_frame(frame_bgr, BOARD_NORM_SIZE)
        gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)

        occ_energy = compute_square_occupancy_matrix(norm)
        occupied_mask = detect_occupied_squares(occ_energy)

        margin = 5
        feats: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
        for r in range(8):
            y_base = r * CELL_SIZE
            for c in range(8):
                x_base = c * CELL_SIZE
                cell_g = gray[y_base : y_base + CELL_SIZE, x_base : x_base + CELL_SIZE]
                mp = mag[
                    y_base + margin : y_base + CELL_SIZE - margin,
                    x_base + margin : x_base + CELL_SIZE - margin,
                ].flatten()
                shape_vec = mp / (float(np.linalg.norm(mp)) + 1e-6)

                # Estimate this square's own background brightness from corners away from coordinates.
                corners = np.concatenate(
                    [
                        cell_g[2:6, 34:38].flatten(),
                        cell_g[34:38, 2:6].flatten(),
                        cell_g[2:6, 18:22].flatten(),
                    ]
                )
                bg = float(np.median(corners))
                inner = cell_g[8:34, 8:34]
                fg = inner[np.abs(inner - bg) > 16.0]
                if fg.size >= 12:
                    fg_p80 = float(np.percentile(fg, 80))
                else:
                    fg_p80 = float(np.percentile(inner, 80))
                feats[(r, c)] = (shape_vec, fg_p80)

        return occupied_mask, feats

    def calibrate_from_board(
        self,
        frame_bgr: np.ndarray,
        board: chess.Board,
        player_color: str,
    ) -> bool:
        """Learn all 12 piece templates from a known position (e.g. starting position)."""
        occupied_mask, feats = self._extract_square_features(frame_bgr)
        grouped: dict[str, list[np.ndarray]] = {}
        w_vals: list[float] = []
        b_vals: list[float] = []

        for sq in range(64):
            piece = board.piece_at(sq)
            if piece is None:
                continue
            r, c = self._square_to_rc(sq, player_color)
            if not bool(occupied_mask[r, c]):
                return False
            shape_vec, fg_p80 = feats[(r, c)]
            grouped.setdefault(piece.symbol(), []).append(shape_vec)
            if piece.color == chess.WHITE:
                w_vals.append(fg_p80)
            else:
                b_vals.append(fg_p80)

        if len(grouped) < 12 or not w_vals or not b_vals:
            return False

        # Ensure white and black brightness are cleanly separated before saving calibration.
        if min(w_vals) <= max(b_vals):
            return False

        new_shapes: dict[str, np.ndarray] = {}
        for sym, vecs in grouped.items():
            avg = np.mean(vecs, axis=0)
            avg = avg / (float(np.linalg.norm(avg)) + 1e-6)
            new_shapes[sym] = avg.astype(np.float32)

        self._shapes = new_shapes
        raw_thresh = 0.5 * (float(min(w_vals)) + float(max(b_vals)))
        # Keep threshold safely bounded so slightly dimmer white pieces aren't misclassified as black.
        self._color_thresh = max(125.0, min(172.0, raw_thresh))
        self._save()
        return True

    def recognize_board(
        self,
        frame_bgr: np.ndarray,
        player_color: str,
        turn_color: chess.Color,
    ) -> tuple[chess.Board | None, int, str]:
        """Read all 64 squares directly from screen and reconstruct the exact chess.Board."""
        if not self.is_calibrated:
            return (
                None,
                0,
                "Шаблоны фигур ещё не откалиброваны. Начните хотя бы одну партию со стартовой позиции.",
            )

        occupied_mask, feats = self._extract_square_features(frame_bgr)
        board = chess.Board(None)
        board.clear()

        piece_count = 0
        for sq in range(64):
            r, c = self._square_to_rc(sq, player_color)
            if not bool(occupied_mask[r, c]):
                continue
            shape_vec, fg_p80 = feats[(r, c)]
            is_white = fg_p80 >= self._color_thresh
            best_sym = self._classify_piece(shape_vec, is_white)
            if best_sym is not None:
                # Pawns cannot legally stand on rank 1 or 8; pick best non-pawn if that happens.
                rank = chess.square_rank(sq)
                if best_sym.upper() == "P" and rank in (0, 7):
                    best_sym = self._classify_piece(shape_vec, is_white, exclude_pawn=True)
                if best_sym is not None:
                    board.set_piece_at(sq, chess.Piece.from_symbol(best_sym))
                    piece_count += 1

        # Validate kings exist on both sides.
        if len(board.pieces(chess.KING, chess.WHITE)) != 1 or len(
            board.pieces(chess.KING, chess.BLACK)
        ) != 1:
            return (
                None,
                piece_count,
                "Не удалось однозначно распознать обоих королей на экране. Проверьте область доски.",
            )

        board.turn = turn_color
        board.castling_rights = self._infer_castling_rights(board)
        return board, piece_count, f"С экрана распознано {piece_count} фигур."

    def count_piece_mismatches(
        self,
        frame_bgr: np.ndarray,
        board: chess.Board,
        player_color: str,
    ) -> int | None:
        """Count squares where recognized piece (type or color or empty) differs from board."""
        if not self.is_calibrated:
            return None

        occupied_mask, feats = self._extract_square_features(frame_bgr)
        mismatches = 0
        for sq in range(64):
            r, c = self._square_to_rc(sq, player_color)
            expected = board.piece_at(sq)
            is_occ = bool(occupied_mask[r, c])
            if not is_occ:
                if expected is not None:
                    mismatches += 1
                continue

            if expected is None:
                mismatches += 1
                continue

            shape_vec, fg_p80 = feats[(r, c)]
            is_white = fg_p80 >= self._color_thresh
            pred_sym = self._classify_piece(shape_vec, is_white)
            if pred_sym != expected.symbol():
                mismatches += 1

        return mismatches

    def _classify_piece(
        self,
        shape_vec: np.ndarray,
        is_white: bool,
        exclude_pawn: bool = False,
    ) -> str | None:
        best_sym: str | None = None
        best_score = -1e9
        for sym, tmpl in self._shapes.items():
            if sym.isupper() != is_white:
                continue
            if exclude_pawn and sym.upper() == "P":
                continue
            score = float(np.dot(shape_vec, tmpl))
            if score > best_score:
                best_score = score
                best_sym = sym
        return best_sym

    @staticmethod
    def _infer_castling_rights(board: chess.Board) -> chess.Bitboard:
        rights = chess.BB_EMPTY
        if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
            if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights |= chess.BB_H1
            if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
                rights |= chess.BB_A1
        if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
            if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights |= chess.BB_H8
            if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
                rights |= chess.BB_A8
        return rights
