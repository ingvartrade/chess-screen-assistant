from __future__ import annotations

from dataclasses import dataclass, field

import chess

from accuracy_limiter import (
    estimate_rating_from_accuracy,
    eval_to_win_percent,
    game_accuracy_percent,
    move_accuracy_percent,
)


MOVE_CATEGORIES = (
    "best",
    "excellent",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
)


@dataclass
class CachedEval:
    score_cp: int | None
    mate: int | None
    score_text: str
    best_uci: str | None = None
    best_san: str | None = None


@dataclass
class MoveReviewEntry:
    ply: int
    move_number: int
    is_white: bool
    move_san: str
    move_uci: str
    fen_before: str
    fen_after: str
    best_uci: str | None = None
    best_san: str | None = None
    eval_before_text: str = "0.00"
    eval_after_text: str = "0.00"
    win_drop: float = 0.0
    cp_loss: int = 0
    accuracy: float = 100.0
    category: str = "best"
    evaluated: bool = False


@dataclass
class SideReviewSummary:
    accuracy: float | None = None
    acpl: float | None = None
    estimated_elo: int | None = None
    total_moves: int = 0
    counts: dict[str, int] = field(
        default_factory=lambda: {cat: 0 for cat in MOVE_CATEGORIES}
    )


def classify_move(win_drop: float, cp_loss: int, is_engine_best: bool) -> str:
    if is_engine_best:
        return "best"
    effective_drop = max(win_drop, min(12.0, cp_loss * 0.035))
    if effective_drop <= 0.35 and cp_loss <= 10:
        return "best"
    if effective_drop <= 2.8:
        return "excellent"
    if effective_drop <= 6.0:
        return "good"
    if effective_drop <= 11.0:
        return "inaccuracy"
    if effective_drop <= 18.0:
        return "mistake"
    return "blunder"


class GameReviewTracker:
    """Tracks per-move and per-side review metrics (accuracy, ACPL, classifications) for both players."""

    def __init__(self) -> None:
        self._evals: dict[str, CachedEval] = {}
        self._entries: list[MoveReviewEntry] = []
        self._seed_starting_eval()

    def _seed_starting_eval(self) -> None:
        self._evals[chess.STARTING_FEN] = CachedEval(
            score_cp=25,
            mate=None,
            score_text="+0.25",
            best_uci="e2e4",
            best_san="e4",
        )

    def reset(self) -> None:
        self._evals.clear()
        self._entries.clear()
        self._seed_starting_eval()

    def pop_last(self) -> None:
        if self._entries:
            self._entries.pop()

    def record_eval(
        self,
        fen: str,
        score_cp: int | None,
        mate: int | None,
        score_text: str,
        best_uci: str | None = None,
        best_san: str | None = None,
    ) -> bool:
        """Cache evaluation for a FEN and backfill any pending move entries referencing it."""
        prev = self._evals.get(fen)
        self._evals[fen] = CachedEval(
            score_cp=score_cp,
            mate=mate,
            score_text=score_text,
            best_uci=best_uci if best_uci is not None else (prev.best_uci if prev else None),
            best_san=best_san if best_san is not None else (prev.best_san if prev else None),
        )
        updated = False
        for entry in self._entries:
            if not entry.evaluated and (entry.fen_before == fen or entry.fen_after == fen):
                if self._try_evaluate_entry(entry):
                    updated = True
        return updated

    def record_move(
        self,
        fen_before: str,
        fen_after: str,
        move_uci: str,
        move_san: str,
        is_white: bool,
        ply: int,
    ) -> MoveReviewEntry:
        entry = MoveReviewEntry(
            ply=ply,
            move_number=(ply + 1) // 2,
            is_white=is_white,
            move_san=move_san,
            move_uci=move_uci,
            fen_before=fen_before,
            fen_after=fen_after,
        )
        self._try_evaluate_entry(entry)
        self._entries.append(entry)
        return entry

    def _try_evaluate_entry(self, entry: MoveReviewEntry) -> bool:
        ev_before = self._evals.get(entry.fen_before)
        ev_after = self._evals.get(entry.fen_after)

        if ev_before is not None:
            entry.best_uci = ev_before.best_uci
            entry.best_san = ev_before.best_san
            entry.eval_before_text = ev_before.score_text

        is_best = (
            ev_before is not None
            and ev_before.best_uci is not None
            and entry.move_uci == ev_before.best_uci
        )

        # If player played exact engine #1 move, accuracy is 100% immediately even before post-eval arrives.
        if is_best and ev_before is not None:
            entry.eval_after_text = ev_after.score_text if ev_after else ev_before.score_text
            entry.win_drop = 0.0
            entry.cp_loss = 0
            entry.accuracy = 100.0
            entry.category = "best"
            entry.evaluated = True
            return True

        if ev_before is None or ev_after is None:
            return False

        win_before = eval_to_win_percent(
            ev_before.score_cp, ev_before.mate, for_white=entry.is_white
        )
        win_after = eval_to_win_percent(
            ev_after.score_cp, ev_after.mate, for_white=entry.is_white
        )
        win_drop = max(0.0, win_before - win_after)

        cp_before = self._effective_cp(ev_before, entry.is_white)
        cp_after = self._effective_cp(ev_after, entry.is_white)
        cp_loss = max(0, min(1000, cp_before - cp_after))

        entry.eval_after_text = ev_after.score_text
        entry.win_drop = win_drop
        entry.cp_loss = cp_loss
        entry.accuracy = move_accuracy_percent(
            win_before, win_after, cp_loss=cp_loss, is_engine_best=False
        )
        entry.category = classify_move(win_drop, cp_loss, is_engine_best=False)
        entry.evaluated = True
        return True

    @staticmethod
    def _effective_cp(ev: CachedEval, is_white: bool) -> int:
        if ev.mate is not None:
            white_cp = 1000 if ev.mate > 0 else -1000
        elif ev.score_cp is not None:
            white_cp = max(-1000, min(1000, ev.score_cp))
        else:
            white_cp = 0
        return white_cp if is_white else -white_cp

    def get_entries(self) -> list[MoveReviewEntry]:
        return list(self._entries)

    def has_eval(self, fen: str) -> bool:
        """Проверяет, сохранена ли уже оценка Stockfish для указанной позиции FEN."""
        return fen in self._evals

    def get_side_move_accuracies(self, is_white: bool) -> list[float]:
        """Возвращает список точностей всех уже оценённых ходов выбранной стороны."""
        return [
            entry.accuracy
            for entry in self._entries
            if entry.is_white == is_white and entry.evaluated
        ]

    def get_side_summary(self, is_white: bool) -> SideReviewSummary:
        side_entries = [e for e in self._entries if e.is_white == is_white and e.evaluated]
        summary = SideReviewSummary(total_moves=len(side_entries))
        if not side_entries:
            return summary

        accs = [e.accuracy for e in side_entries]
        summary.accuracy = game_accuracy_percent(accs)
        summary.acpl = sum(e.cp_loss for e in side_entries) / len(side_entries)
        summary.estimated_elo = estimate_rating_from_accuracy(summary.accuracy)
        for e in side_entries:
            if e.category in summary.counts:
                summary.counts[e.category] += 1
        return summary
