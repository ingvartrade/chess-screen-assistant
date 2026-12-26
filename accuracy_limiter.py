from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field

import chess


logger = logging.getLogger(__name__)

# Ключевые центральные поля для лёгкой оценки долгосрочного стратегического качества хода.
_CENTER_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
_EXTENDED_CENTER_SQUARES = (
    chess.C3,
    chess.D3,
    chess.E3,
    chess.F3,
    chess.C4,
    chess.F4,
    chess.C5,
    chess.F5,
    chess.C6,
    chess.D6,
    chess.E6,
    chess.F6,
)
_PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


@dataclass
class AccuracyLimitConfig:
    """Настройки функции опционального ослабления точности бота."""

    enabled: bool = False
    accuracy_percent: int = 80
    top_n_candidates: int | None = None
    random_seed: int | None = None

    def normalized_percent(self) -> int:
        """Возвращает точность, ограниченную диапазоном 0..100."""
        return max(0, min(100, int(self.accuracy_percent)))

    def resolve_top_n(self) -> int:
        """Определяет количество топ-N ходов для анализа Stockfish MultiPV."""
        if self.top_n_candidates is not None:
            return max(2, min(16, int(self.top_n_candidates)))
        pct = self.normalized_percent()
        if pct >= 90:
            return 6
        if pct >= 70:
            return 10
        if pct >= 40:
            return 10
        return 12


@dataclass
class MoveCandidate:
    """Один кандидат хода из списка топ-N вариантов Stockfish MultiPV."""

    move_uci: str
    move_san: str
    from_square: int
    to_square: int
    rank: int  # 1 = лучший ход Stockfish, 2 = второй по силе и т.д.
    score_cp: int | None = 0  # Оценка с точки зрения Белых (как в Stockfish)
    mate: int | None = None  # Мат с точки зрения Белых (+N мат белым, -N мат чёрным)
    score_text: str = "0.00"
    pv_san: list[str] = field(default_factory=list)
    depth: int | None = None

    # Оценка позиции после хода с точки зрения стороны, делающей ход:
    side_cp: int = 0
    side_mate: int | None = None

    # Вычисляемые метрики относительно лучшего хода (rank == 1):
    cp_loss: int = 0
    win_drop: float = 0.0
    effective_drop: float = 0.0
    move_accuracy: float = 100.0
    is_forced_mate_for_us: bool = False
    is_mated_against_us: bool = False


@dataclass
class OpponentMoveQuality:
    """Оценка качества последнего хода соперника для сравнения с выбором бота."""

    move_uci: str | None = None
    cp_loss: int = 0
    win_drop: float = 0.0
    accuracy: float = 100.0
    is_best_move: bool = False
    prev_fen: str | None = None
    prev_best_uci: str | None = None
    prev_best_san: str | None = None
    prev_score_cp: int | None = None
    prev_mate: int | None = None
    prev_score_text: str = "0.00"


@dataclass
class GameScoreContext:
    """Текущая статистика точности/очков сторон за партию (из GameReviewTracker)."""

    player_move_accuracies: list[float] = field(default_factory=list)
    opponent_avg_accuracy: float | None = None
    opponent_estimated_elo: int | None = None


@dataclass
class AccuracyLimitDecision:
    """Результат работы модуля ослабления точности."""

    selected: MoveCandidate
    engine_best: MoveCandidate
    was_limited: bool
    reason: str
    projected_player_game_accuracy: float | None = None
    projected_player_elo: int | None = None
    opponent_last_quality: OpponentMoveQuality | None = None
    used_probability_roll: bool = False
    candidates_evaluated: int = 0


def compute_move_candidates_metrics(
    candidates: list[MoveCandidate],
    player_is_white: bool,
) -> list[MoveCandidate]:
    """Заполняет метрики потерь (cp_loss, win_drop, move_accuracy) относительно лучшего хода."""
    if not candidates:
        return candidates

    best = candidates[0]
    best_win = eval_to_win_percent(best.score_cp, best.mate, for_white=player_is_white)
    best_cp_equiv = _effective_side_cp(best.score_cp, best.mate, player_is_white)

    for idx, cand in enumerate(candidates):
        is_best = idx == 0
        cand_win = eval_to_win_percent(cand.score_cp, cand.mate, for_white=player_is_white)
        cand_cp_equiv = _effective_side_cp(cand.score_cp, cand.mate, player_is_white)

        cand.win_drop = max(0.0, best_win - cand_win)
        cand.cp_loss = 0 if is_best else max(0, min(1000, best_cp_equiv - cand_cp_equiv))
        cand.effective_drop = max(cand.win_drop, min(12.0, cand.cp_loss * 0.035))
        cand.move_accuracy = move_accuracy_percent(
            win_before=best_win,
            win_after=cand_win,
            cp_loss=cand.cp_loss,
            is_engine_best=is_best,
        )
        cand.is_forced_mate_for_us = (
            cand.side_mate is not None and cand.side_mate > 0
        )
        cand.is_mated_against_us = (
            cand.side_mate is not None and cand.side_mate < 0
        )

    return candidates


def build_opponent_move_quality(
    opponent_prev_board: chess.Board,
    opponent_move_uci: str,
    prev_best_uci: str | None,
    prev_best_san: str | None,
    prev_score_cp: int | None,
    prev_mate: int | None,
    prev_score_text: str,
    current_best_white_cp: int | None,
    current_best_white_mate: int | None,
) -> OpponentMoveQuality:
    """Вычисляет качество последнего хода соперника по оценке до и после его хода.

    В шахматах оценка позиции после хода соперника с точки зрения соперника
    равна оценке текущей позиции с точки зрения нас (нулевая сумма).
    """
    opp_is_white = opponent_prev_board.turn == chess.WHITE
    is_best = prev_best_uci is not None and opponent_move_uci == prev_best_uci

    if is_best:
        return OpponentMoveQuality(
            move_uci=opponent_move_uci,
            cp_loss=0,
            win_drop=0.0,
            accuracy=100.0,
            is_best_move=True,
            prev_fen=opponent_prev_board.fen(),
            prev_best_uci=prev_best_uci,
            prev_best_san=prev_best_san,
            prev_score_cp=prev_score_cp,
            prev_mate=prev_mate,
            prev_score_text=prev_score_text,
        )

    # Оценка лучшего хода соперника (с его стороны) и фактически сыгранного хода (-наша лучшая).
    opp_best_win = eval_to_win_percent(prev_score_cp, prev_mate, for_white=opp_is_white)
    opp_actual_win = eval_to_win_percent(
        current_best_white_cp, current_best_white_mate, for_white=opp_is_white
    )
    win_drop = max(0.0, opp_best_win - opp_actual_win)

    opp_best_cp = _effective_side_cp(prev_score_cp, prev_mate, opp_is_white)
    opp_actual_cp = _effective_side_cp(
        current_best_white_cp, current_best_white_mate, opp_is_white
    )
    cp_loss = max(0, min(1000, opp_best_cp - opp_actual_cp))
    accuracy = move_accuracy_percent(
        win_before=opp_best_win,
        win_after=opp_actual_win,
        cp_loss=cp_loss,
        is_engine_best=False,
    )

    return OpponentMoveQuality(
        move_uci=opponent_move_uci,
        cp_loss=cp_loss,
        win_drop=win_drop,
        accuracy=accuracy,
        is_best_move=False,
        prev_fen=opponent_prev_board.fen(),
        prev_best_uci=prev_best_uci,
        prev_best_san=prev_best_san,
        prev_score_cp=prev_score_cp,
        prev_mate=prev_mate,
        prev_score_text=prev_score_text,
    )


class AccuracyLimiter:
    """Модуль намеренного ослабления точности ходов с гарантией сохранения победного перевеса.

    Логика работы:
    1. Анализирует топ-N ходов Stockfish (MultiPV) и оценивает потерю точности каждого хода.
    2. Отфильтровывает ходы, которые портят стратегическое преимущество или упускают победу.
    3. Гарантирует (когда это совместимо с победой), что выбранный ход оценочно слабее
       последнего хода соперника.
    4. Контролирует очки точности за партию (по формуле GameReviewTracker), чтобы средняя
       точность игрока оставалась строго ниже точности соперника.
    5. Использует ползунок точности (0..100%) для вероятностного и целевого выбора хода.
    """

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

    def select_move(
        self,
        board: chess.Board,
        candidates: list[MoveCandidate],
        config: AccuracyLimitConfig,
        opponent_last: OpponentMoveQuality | None = None,
        game_context: GameScoreContext | None = None,
    ) -> AccuracyLimitDecision:
        """Выбирает ход из списка кандидатов согласно настройкам ослабления точности."""
        if not candidates:
            raise ValueError("Список кандидатов ходов не может быть пустым.")

        player_is_white = board.turn == chess.WHITE
        compute_move_candidates_metrics(candidates, player_is_white=player_is_white)

        best = candidates[0]
        n_cands = len(candidates)

        # Если функция выключена — возвращаем лучший ход Stockfish без изменений.
        if not config.enabled:
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="disabled",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        # Если в позиции есть только один легальный ход — альтернатив нет.
        if n_cands == 1:
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="only_one_candidate",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        slider = config.normalized_percent()
        # При ползунке 100% пользователь запрашивает максимальную точность — играем лучший ход.
        if slider >= 100:
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="slider_100",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        weakness = (100 - slider) / 100.0
        # Если средняя точность игрока уже выше соперника, включаем режим догоняющего снижения
        # (score_recovery): в выигрышных позициях допускаем чуть более глубокий безопасный ход,
        # чтобы быстрее вернуть очки за партию ниже соперника без риска упустить победу.
        need_score_recovery = (
            game_context is not None
            and game_context.opponent_avg_accuracy is not None
            and bool(game_context.player_move_accuracies)
            and (
                (game_accuracy_percent(game_context.player_move_accuracies) or 0.0)
                >= game_context.opponent_avg_accuracy
            )
        )

        # Если позиция уже ощутимо хуже, не усугубляем её — играем лучший защитный ход.
        if not best.is_forced_mate_for_us and best.side_cp <= -80:
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="defensive_position_best",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        # Шаг 1: Отбираем только безопасные ходы, сохраняющие стратегическое преимущество для победы.
        safe_candidates = self._filter_strategically_safe(
            candidates, weakness, score_recovery=need_score_recovery
        )
        non_best_safe = [c for c in safe_candidates if c.rank > 1]

        if not non_best_safe:
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="only_best_preserves_win",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        # Шаг 2: Отбираем ходы, которые оценочно строго слабее последнего хода соперника.
        weaker_than_opp = [
            c for c in non_best_safe if self._is_weaker_than_opponent(c, opponent_last)
        ]

        # Шаг 3: Проверяем гарантию «количество очков точности за партию меньше, чем у соперника».
        below_opp_score = [
            c for c in safe_candidates if self._satisfies_game_score_guarantee(c, game_context)
        ]
        strict_both = [
            c for c in weaker_than_opp if self._satisfies_game_score_guarantee(c, game_context)
        ]

        # Случай A: Есть ходы, удовлетворяющие ВСЕМ трём условиям одновременно:
        # 1) сохраняют победное преимущество, 2) слабее хода соперника, 3) очки за игру < соперника.
        if strict_both:
            chosen, used_roll, reason = self._pick_by_slider_target(
                board=board,
                pool=strict_both,
                slider=slider,
                allow_best=False,
            )
            proj_acc, proj_elo = self._project_game_score(chosen.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=chosen,
                engine_best=best,
                was_limited=(chosen.move_uci != best.move_uci),
                reason=reason,
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                used_probability_roll=used_roll,
                candidates_evaluated=n_cands,
            )

        # Случай B: Все гарантии по счёту уже соблюдены даже на лучшем ходе (например, мы уже
        # сильно отстаём по точности), а превзойти одиночный зевок соперника без потери победы нельзя.
        if below_opp_score:
            p_weaken = self._weaken_probability(slider)
            roll = self._get_rng(config).random()
            if roll < p_weaken:
                non_best_below = [c for c in below_opp_score if c.rank > 1]
                if non_best_below:
                    chosen, _, reason = self._pick_by_slider_target(
                        board=board,
                        pool=non_best_below,
                        slider=slider,
                        allow_best=False,
                    )
                    proj_acc, proj_elo = self._project_game_score(
                        chosen.move_accuracy, game_context
                    )
                    return AccuracyLimitDecision(
                        selected=chosen,
                        engine_best=best,
                        was_limited=(chosen.move_uci != best.move_uci),
                        reason="probabilistic_weaken_below_score",
                        projected_player_game_accuracy=proj_acc,
                        projected_player_elo=proj_elo,
                        opponent_last_quality=opponent_last,
                        used_probability_roll=True,
                        candidates_evaluated=n_cands,
                    )
            proj_acc, proj_elo = self._project_game_score(best.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=best,
                engine_best=best,
                was_limited=False,
                reason="kept_best_preserving_advantage",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                used_probability_roll=True,
                candidates_evaluated=n_cands,
            )

        # Случай C: Можно сделать ход слабее хода соперника без потери преимущества, но соперник
        # ранее сильно зевнул — выбираем максимально ослабленный безопасный ход, чтобы опустить
        # среднюю точность игрока ниже соперника как можно быстрее, не упуская победу.
        if weaker_than_opp:
            chosen = self._pick_most_weakened_safe(board, weaker_than_opp)
            proj_acc, proj_elo = self._project_game_score(chosen.move_accuracy, game_context)
            return AccuracyLimitDecision(
                selected=chosen,
                engine_best=best,
                was_limited=(chosen.move_uci != best.move_uci),
                reason="weaker_than_opp_max_safe_drop",
                projected_player_game_accuracy=proj_acc,
                projected_player_elo=proj_elo,
                opponent_last_quality=opponent_last,
                candidates_evaluated=n_cands,
            )

        # Случай D: Нет ни одного хода, одновременно слабого и безопасного — сохраняем победу,
        # выбирая самый умеренный безопасный ход.
        chosen = self._pick_most_weakened_safe(board, non_best_safe)
        proj_acc, proj_elo = self._project_game_score(chosen.move_accuracy, game_context)
        return AccuracyLimitDecision(
            selected=chosen,
            engine_best=best,
            was_limited=(chosen.move_uci != best.move_uci),
            reason="safe_fallback",
            projected_player_game_accuracy=proj_acc,
            projected_player_elo=proj_elo,
            opponent_last_quality=opponent_last,
            candidates_evaluated=n_cands,
        )

    def _filter_strategically_safe(
        self,
        candidates: list[MoveCandidate],
        weakness: float,
        score_recovery: bool = False,
    ) -> list[MoveCandidate]:
        """Отбирает ходы, сохраняющие долгосрочное стратегическое преимущество и гарантию победы."""
        best = candidates[0]

        # Если позиция явно проиграна, оставляем только лучший ход.
        if not best.is_forced_mate_for_us and best.side_cp <= -80:
            return [best]

        safe: list[MoveCandidate] = []
        for cand in candidates:
            if self._is_candidate_safe(cand, best, weakness, score_recovery=score_recovery):
                safe.append(cand)

        if not safe:
            safe = [best]
        return safe

    @staticmethod
    def _is_candidate_safe(
        cand: MoveCandidate,
        best: MoveCandidate,
        weakness: float,
        score_recovery: bool = False,
    ) -> bool:
        """Проверяет, сохраняет ли кандидат хода победное / стратегическое преимущество."""
        # Никогда не допускаем форсированный мат против нас (если только лучший ход сам не ведёт к мату).
        if cand.is_mated_against_us and not best.is_mated_against_us:
            return False

        # Если у нас есть форсированный мат — разрешаем ТОЛЬКО ходы, сохраняющие форсированный мат,
        # при этом ограничиваем затягивание мата (не затягиваем M8 в M15), чтобы уверенно ставить мат.
        if best.is_forced_mate_for_us:
            if not cand.is_forced_mate_for_us or cand.side_mate is None or best.side_mate is None:
                return False
            max_mate_delay = max(best.side_mate + 2, 5) if best.side_mate <= 4 else best.side_mate + 1
            return cand.side_mate <= max_mate_delay

        best_cp = best.side_cp
        cand_cp = cand.side_cp
        cp_drop = max(0, best_cp - cand_cp)

        # Зона 1: Подавляющее / уверенно выигрышное преимущество (>= +3.00).
        # Потолок порога безопасности (450 cp / 280 cp) не даёт требовать +10.00, когда позиция
        # остаётся полностью выигранной и при +3.00..+4.50 (например, с лишней ладьёй или ферзём).
        if best_cp >= 300:
            if score_recovery:
                safety_floor = min(280, max(160, int(best_cp * 0.45)))
            else:
                safety_floor = min(450, max(220, int(best_cp * 0.55)))
            return cand_cp >= safety_floor and cand.move_accuracy >= 25.0

        # Зона 2: Чёткое стратегическое преимущество (+1.20 .. +3.00).
        if best_cp >= 120:
            if score_recovery:
                safety_floor = max(70, int(best_cp * 0.45))
            else:
                safety_floor = max(90, int(best_cp * 0.55))
            return cand_cp >= safety_floor and cand.move_accuracy >= 30.0

        # Зона 3: Небольшое преимущество (+0.40 .. +1.20) — сохраняем строго плюсовую позицию.
        if best_cp >= 40:
            safety_floor = max(10, int(best_cp * 0.35))
            max_drop = 18 + int(weakness * 55)
            return cand_cp >= safety_floor and cp_drop <= max_drop

        # Зона 4: Равная / дебютная позиция (-0.20 .. +0.40) — не уходим в проигрыш (>= -0.15),
        # но позволяем выбирать среди равноценных дебютных/позиционных ходов (например, Bc4/Nc3/d4).
        if best_cp > -20:
            safety_floor = max(-15, best_cp - (22 + int(weakness * 40)))
            return cand_cp >= safety_floor and cp_drop <= 55

        # Зона 5: Сложная / чуть худшая позиция (-0.80 .. -0.20) — играем предельно аккуратно.
        return cp_drop <= 12

    @staticmethod
    def _is_weaker_than_opponent(
        cand: MoveCandidate,
        opponent_last: OpponentMoveQuality | None,
    ) -> bool:
        """Проверяет, что выбранный ход оценочно строго слабее последнего хода соперника."""
        if cand.rank == 1:
            return False

        # Если соперник ещё не ходил (1-й ход белых) — любой ход из топа допустим.
        if opponent_last is None:
            return True

        # Если у нас форсированный мат длиннее лучшего (например, M4 вместо M2),
        # потеря Win% положительная — сравниваем с потерей соперника.
        if opponent_last.is_best_move or opponent_last.cp_loss == 0:
            return (
                cand.move_accuracy < opponent_last.accuracy
                or cand.effective_drop > max(0.15, opponent_last.win_drop)
                or cand.cp_loss > 0
            )

        # Соперник сделал неточный ход: требуем строго большей потери cp и точности.
        return (
            cand.cp_loss > opponent_last.cp_loss
            and (
                cand.win_drop >= opponent_last.win_drop
                or cand.move_accuracy < opponent_last.accuracy
            )
        )

    def _satisfies_game_score_guarantee(
        self,
        cand: MoveCandidate,
        game_context: GameScoreContext | None,
    ) -> bool:
        """Проверяет, что средняя точность игрока за партию останется строго ниже соперника."""
        if game_context is None or game_context.opponent_avg_accuracy is None:
            return True

        proj_acc, _ = self._project_game_score(cand.move_accuracy, game_context)
        if proj_acc is None:
            return True

        # Небольшой запас 0.05%, чтобы даже с округлением до 0.1% в интерфейсе
        # очки точности игрока за партию всегда отображались строго ниже соперника.
        return proj_acc < (game_context.opponent_avg_accuracy - 0.05)

    @staticmethod
    def _project_game_score(
        candidate_move_acc: float,
        game_context: GameScoreContext | None,
    ) -> tuple[float | None, int | None]:
        """Прогнозирует итоговую точность (%) и очки силы (Elo) игрока после данного хода."""
        if game_context is None:
            return candidate_move_acc, estimate_rating_from_accuracy(candidate_move_acc)
        accs = list(game_context.player_move_accuracies) + [candidate_move_acc]
        proj_acc = game_accuracy_percent(accs)
        return proj_acc, estimate_rating_from_accuracy(proj_acc)

    @staticmethod
    def _weaken_probability(slider: int) -> float:
        """Вероятность выбора неоптимального хода в зависимости от положения ползунка (0..100%)."""
        if slider >= 100:
            return 0.0
        # При 0% -> 1.0 (100%), при 50% -> 0.60, при 90% -> 0.20, при 99% -> 0.10.
        return min(1.0, ((100 - slider) / 100.0) * 0.90 + 0.10)

    def _pick_by_slider_target(
        self,
        board: chess.Board,
        pool: list[MoveCandidate],
        slider: int,
        allow_best: bool,
    ) -> tuple[MoveCandidate, bool, str]:
        """Вероятностный выбор хода из допустимого пула с учётом ползунка точности и стратегии."""
        if len(pool) == 1:
            return pool[0], False, "single_qualifying_candidate"

        # Нормируем положение ползунка (0..100%) на диапазон точностей доступных безопасных ходов.
        # Это гарантирует строгую монотонность: 0% тяготеет к самому ослабленному ходу в пуле,
        # 50% — к середине пула, 90-99% — к самому сильному ходу в пуле.
        pool_min_acc = min(c.move_accuracy for c in pool)
        pool_max_acc = max(c.move_accuracy for c in pool)
        target_acc = pool_min_acc + (slider / 100.0) * (pool_max_acc - pool_min_acc)
        span = max(5.0, pool_max_acc - pool_min_acc)
        sharpness = 2.0 + 8.0 * ((100.0 - slider) / 100.0)

        scored: list[tuple[MoveCandidate, float]] = []
        for cand in pool:
            strat_bonus = max(0.0, min(2.0, self._strategic_quality_bonus(board, cand)))
            norm_dist = abs(cand.move_accuracy - target_acc) / span
            weight = math.exp(-sharpness * (norm_dist ** 2)) + strat_bonus * 0.01
            scored.append((cand, max(0.002, weight)))

        # С вероятностью, зависящей от ползунка, выбираем ослабленный ход из пула
        # (если allow_best=True и выпал сильный ролл, возвращаем лучший ход).
        p_weaken = self._weaken_probability(slider)
        rng = self._rng
        if allow_best and rng.random() >= p_weaken:
            best_in_pool = min(pool, key=lambda c: c.rank)
            return best_in_pool, True, "probability_kept_best"

        chosen = self._weighted_choice(scored, rng)
        return chosen, True, "slider_targeted_suboptimal"

    @staticmethod
    def _pick_most_weakened_safe(
        board: chess.Board,
        pool: list[MoveCandidate],
    ) -> MoveCandidate:
        """Выбирает наиболее ослабленный ход из безопасного пула с учётом стратегической прочности."""
        # Максимизируем потерю точности, но при равной потере предпочитаем стратегически прочный ход.
        return max(
            pool,
            key=lambda c: (
                round(c.effective_drop, 2),
                c.side_cp,
                AccuracyLimiter._strategic_quality_bonus(board, c),
            ),
        )

    @staticmethod
    def _strategic_quality_bonus(board: chess.Board, cand: MoveCandidate) -> float:
        """Лёгкая эвристика долгосрочного стратегического качества позиции после хода.

        Помогает при прочих равных выбирать ходы без «зевающих» фигур, с контролем центра
        и нормальной подвижностью, сохраняя устойчивое преимущество к эндшпилю.
        """
        try:
            move = chess.Move.from_uci(cand.move_uci)
            after = board.copy(stack=False)
            after.push(move)
        except Exception:
            return 0.0

        mover_color = board.turn
        opp_color = not mover_color
        score = 0.0

        # 1. Штраф за оставленные под боем и незащищённые собственные фигуры (кроме пешек).
        for sq in chess.SQUARES:
            piece = after.piece_at(sq)
            if piece is None or piece.color != mover_color or piece.piece_type == chess.PAWN:
                continue
            if after.is_attacked_by(opp_color, sq):
                if not after.is_attacked_by(mover_color, sq):
                    score -= _PIECE_VALUES.get(piece.piece_type, 100) / 100.0
                else:
                    # Фигура атакована, проверим нападение более дешёвой фигурой соперника.
                    attackers = after.attackers(opp_color, sq)
                    min_att_val = min(
                        (
                            _PIECE_VALUES.get(after.piece_at(a).piece_type, 900)
                            for a in attackers
                            if after.piece_at(a) is not None
                        ),
                        default=900,
                    )
                    my_val = _PIECE_VALUES.get(piece.piece_type, 100)
                    if min_att_val < my_val:
                        score -= (my_val - min_att_val) / 120.0

        # 2. Небольшой бонус за контроль центра и развитие.
        for sq in _CENTER_SQUARES:
            if after.is_attacked_by(mover_color, sq):
                score += 0.12
        for sq in _EXTENDED_CENTER_SQUARES:
            if after.is_attacked_by(mover_color, sq):
                score += 0.04

        # 3. Бонус за стеснение подвижности соперника (и отсутствие шаха нашему королю).
        opp_mobility = after.legal_moves.count()
        score += min(20, opp_mobility) * 0.03

        # 4. Проверка безопасности хода: если ход — зевок, не даём ему бонус.
        if after.is_checkmate():
            score += 5.0

        return score

    @staticmethod
    def _weighted_choice(
        items: list[tuple[MoveCandidate, float]],
        rng: random.Random,
    ) -> MoveCandidate:
        """Взвешенный случайный выбор кандидата хода."""
        total = sum(w for _, w in items)
        if total <= 0:
            return items[0][0]
        threshold = rng.random() * total
        cumulative = 0.0
        for cand, weight in items:
            cumulative += weight
            if cumulative >= threshold:
                return cand
        return items[-1][0]

    def _get_rng(self, config: AccuracyLimitConfig) -> random.Random:
        """Возвращает ГСЧ (с опциональным seed для повторяемых тестов)."""
        if config.random_seed is not None:
            return random.Random(config.random_seed)
        return self._rng


def eval_to_win_percent(
    score_cp: int | None,
    mate: int | None,
    for_white: bool,
) -> float:
    """Переводит оценку Stockfish (с точки зрения белых) в ожидаемый Win% (0..100) для стороны."""
    if mate is not None:
        white_wins = mate > 0
        # Плавный градиент по длине мата, чтобы затягивание мата (M1 -> M4) снижало точность.
        mate_dist = max(1, min(20, abs(mate)))
        if white_wins == for_white:
            return 100.0 - 0.35 * (mate_dist - 1)
        return 0.0 + 0.35 * (mate_dist - 1)
    if score_cp is None:
        return 50.0
    side_cp = score_cp if for_white else -score_cp
    clamped = max(-2500, min(2500, side_cp))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.0024 * clamped)) - 1.0)


def move_accuracy_percent(
    win_before: float,
    win_after: float,
    cp_loss: int = 0,
    is_engine_best: bool = False,
) -> float:
    """Вычисляет точность одного хода (0..100) по шкале, согласованной с CAPS2/Lichess."""
    if is_engine_best:
        return 100.0
    win_drop = max(0.0, win_before - win_after)
    effective_drop = max(win_drop, min(12.0, cp_loss * 0.035))
    if effective_drop <= 0.15:
        return 98.5
    raw = 103.1668 * math.exp(-0.052 * effective_drop) - 3.1669
    return max(0.0, min(100.0, raw))


def game_accuracy_percent(move_accuracies: list[float]) -> float | None:
    """Агрегирует точности отдельных ходов в итоговую точность за партию."""
    if not move_accuracies:
        return None
    arith = sum(move_accuracies) / len(move_accuracies)
    harm = len(move_accuracies) / sum(1.0 / max(22.0, a) for a in move_accuracies)
    return max(0.0, min(100.0, 0.72 * arith + 0.28 * harm))


def estimate_rating_from_accuracy(accuracy: float | None) -> int | None:
    """Оценивает силу игры в пунктах Elo по средней точности за партию."""
    if accuracy is None:
        return None
    acc = max(30.0, min(100.0, accuracy))
    elo = 400.0 + ((acc - 30.0) / 70.0) ** 1.35 * 2400.0
    return int(round(elo / 50.0) * 50)


def _effective_side_cp(
    score_cp: int | None,
    mate: int | None,
    for_white: bool,
) -> int:
    """Переводит оценку Stockfish в сантипешки с точки зрения выбранной стороны."""
    if mate is not None:
        mate_dist = max(1, min(20, abs(mate)))
        if mate > 0:
            # Чем ближе мат, тем выше оценка (от 900 до 1000 cp).
            white_cp = 1000 - (mate_dist - 1) * 5
        else:
            white_cp = -1000 + (mate_dist - 1) * 5
    elif score_cp is not None:
        white_cp = max(-1000, min(1000, int(score_cp)))
    else:
        white_cp = 0

    return white_cp if for_white else -white_cp
