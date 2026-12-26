from __future__ import annotations

import json
import logging
import math
import random
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import chess

from accuracy_limiter import (
    MoveCandidate,
    compute_move_candidates_metrics,
    eval_to_win_percent,
    game_accuracy_percent,
)


logger = logging.getLogger(__name__)

# Допустимые варианты настройки разрыва точности (+2%, +5%, +10%).
ACCURACY_GAP_CHOICES: tuple[int, ...] = (2, 5, 10)

# Диапазон случайной добавки к Game Rating противника (от +5 до +15).
DEFAULT_RATING_OFFSET_MIN = 5
DEFAULT_RATING_OFFSET_MAX = 15

# Максимальный допустимый лимит Brilliant-ходов за всю партию (строго 0 или 1).
MAX_BRILLIANT_HARD_CAP = 1

# Значения фигур в сантипешках для определения жертвы (Brilliant) и тактической напряжённости.
_PIECE_VALUES: dict[int, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Шахматные категории ходов Chess.com.
CHESS_COM_CLASSIFICATIONS = (
    "brilliant",
    "great",
    "best",
    "excellent",
    "good",
    "inaccuracy",
    "mistake",
    "blunder",
)


@dataclass
class ChessComMaskerSettings:
    """Настройки модуля адаптивной маскировки под алгоритмы Chess.com."""

    enabled: bool = False
    # Разрыв точности с противником: Target Accuracy = Opponent Accuracy + accuracy_gap.
    accuracy_gap: int = 5
    # Строгий лимит Brilliant-ходов за партию (0 или 1).
    max_brilliant_moves: int = 1
    # Границы случайного смещения Game Rating относительно противника (от 5 до 15).
    rating_offset_min: int = DEFAULT_RATING_OFFSET_MIN
    rating_offset_max: int = DEFAULT_RATING_OFFSET_MAX
    # Допустимый перевес по Best-ходам относительно противника (+1..+2).
    best_move_margin: int = 2
    # Разрешение системе периодически предлагать безопасную лёгкую неточность (Inaccuracy).
    allow_inaccuracies: bool = True
    # Базовая вероятность лёгкой неточности в спокойной позиции (для естественности статистики).
    inaccuracy_probability: float = 0.14
    # Глубина пула кандидатов (топ-N) для остужения Game Rating.
    top_n_cooling: int = 5
    # Общее число MultiPV кандидатов, запрашиваемых у Stockfish.
    top_n_candidates: int = 10
    # Опциональный seed ГСЧ для детерминированных тестов.
    random_seed: int | None = None

    def normalized_gap(self) -> int:
        """Возвращает допустимый вариант разрыва точности из (2, 5, 10)."""
        raw = int(self.accuracy_gap)
        if raw in ACCURACY_GAP_CHOICES:
            return raw
        return min(ACCURACY_GAP_CHOICES, key=lambda x: abs(x - raw))

    def normalized_brilliant_limit(self) -> int:
        """Возвращает строгий лимит Brilliant-ходов за партию (0 или 1)."""
        return max(0, min(MAX_BRILLIANT_HARD_CAP, int(self.max_brilliant_moves)))

    def normalized_rating_offset_bounds(self) -> tuple[int, int]:
        """Возвращает корректную пару (min_offset, max_offset) для добавки к Game Rating."""
        lo = max(0, min(100, int(self.rating_offset_min)))
        hi = max(lo, min(100, int(self.rating_offset_max)))
        return lo, hi

    def resolve_top_n(self) -> int:
        """Возвращает количество топ-ходов для анализа Stockfish MultiPV."""
        return max(5, min(12, int(self.top_n_candidates)))


@dataclass
class MoveContribution:
    """Вклад одного сыгранного хода в расчёт Chess.com Game Rating с учётом сложности позиции."""

    move_accuracy: float
    cp_loss: int
    win_drop: float = 0.0
    complexity: float = 1.0
    move_number: int = 1


@dataclass
class SideGameStats:
    """Текущая статистика стороны (игрока или противника) в формате метрик Chess.com."""

    accuracy: float | None = None
    game_rating: int | None = None
    elo: int | None = None
    best_moves: int = 0
    brilliant_moves: int = 0
    great_moves: int = 0
    inaccuracies: int = 0
    mistakes: int = 0
    blunders: int = 0
    total_moves: int = 0
    move_contributions: list[MoveContribution] = field(default_factory=list)
    username: str = ""
    # Источник данных: "live" (с доски), "api" (Chess.com PubAPI), "manual" (ручной ввод).
    source: str = "live"

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SideGameStats:
        """Создаёт SideGameStats из словаря (удобно для внешнего API и ручной передачи)."""
        def _opt_float(key: str) -> float | None:
            val = data.get(key)
            if val is None or val == "":
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None

        def _opt_int(key: str) -> int | None:
            val = data.get(key)
            if val is None or val == "":
                return None
            try:
                return int(round(float(val)))
            except (TypeError, ValueError):
                return None

        return cls(
            accuracy=_opt_float("accuracy"),
            game_rating=_opt_int("game_rating") or _opt_int("rating"),
            elo=_opt_int("elo") or _opt_int("rating"),
            best_moves=max(0, int(data.get("best_moves", 0) or 0)),
            brilliant_moves=max(0, int(data.get("brilliant_moves", 0) or 0)),
            great_moves=max(0, int(data.get("great_moves", 0) or 0)),
            inaccuracies=max(0, int(data.get("inaccuracies", 0) or 0)),
            mistakes=max(0, int(data.get("mistakes", 0) or 0)),
            blunders=max(0, int(data.get("blunders", 0) or 0)),
            total_moves=max(0, int(data.get("total_moves", 0) or 0)),
            username=str(data.get("username", "") or "").strip(),
            source=str(data.get("source", "manual") or "manual"),
        )


@dataclass
class MaskerDecision:
    """Результат выбора хода модулем адаптивной маскировки под Chess.com."""

    selected: MoveCandidate
    engine_best: MoveCandidate
    was_masked: bool
    reason: str
    # Классификация выбранного хода и исходного лучшего хода движка по шкале Chess.com.
    move_classification: str
    original_classification: str
    # Целевые и прогнозируемые показатели Chess.com.
    target_accuracy: float
    target_game_rating: int
    opponent_game_rating: int
    current_game_rating: int
    projected_game_rating: int
    projected_game_accuracy: float
    # Счётчики контроля Brilliant и Best.
    brilliant_count: int
    max_brilliant: int
    player_best_count: int
    opponent_best_count: int
    candidates_evaluated: int


@dataclass
class ChessComOpponentProfile:
    """Профиль статистики противника, загруженный из публичного API Chess.com."""

    username: str
    rating: int | None = None
    avg_accuracy: float | None = None
    avg_game_rating: int | None = None
    avg_best_moves: int | None = None
    games_sampled: int = 0
    time_class: str = "rapid"
    status_message: str = ""


# ---------------------------------------------------------------------------
# Расчёт сложности позиции, классификации ходов и Chess.com Game Rating
# ---------------------------------------------------------------------------


def _effective_side_cp(score_cp: int | None, mate: int | None, for_white: bool) -> int:
    """Переводит оценку Stockfish в сантипешки относительно выбранной стороны."""
    if mate is not None:
        mate_dist = max(1, min(20, abs(mate)))
        white_cp = (1000 - (mate_dist - 1) * 5) if mate > 0 else (-1000 + (mate_dist - 1) * 5)
    elif score_cp is not None:
        white_cp = max(-1000, min(1000, int(score_cp)))
    else:
        white_cp = 0
    return white_cp if for_white else -white_cp


def estimate_position_complexity(
    board: chess.Board,
    candidates: list[MoveCandidate],
) -> float:
    """Оценивает сложность позиции (множитель 0.55..1.45) по принципам Chess.com.

    Chess.com учитывает сложность позиции при расчёте Game Rating:
    - Единственный легальный ход или очевидное взятие дают низкую сложность (~0.55..0.70).
    - Равная/острая позиция с тактическим напряжением и единственным сильным продолжением
      имеет высокую сложность (~1.15..1.45).
    """
    legal_count = board.legal_moves.count()
    if legal_count <= 1 or not candidates:
        return 0.55

    best = candidates[0]
    complexity = 1.0

    # 1. Чем меньше разрыв между 1-м и 2-м ходом (равноценный выбор), тем ниже сложность;
    #    чем критичнее единственный правильный ход, тем выше сложность.
    if len(candidates) >= 2:
        gap_cp = max(0, best.side_cp - candidates[1].side_cp)
        if gap_cp >= 200:
            complexity += 0.30
        elif gap_cp >= 100:
            complexity += 0.18
        elif gap_cp <= 15:
            complexity -= 0.20
        elif gap_cp <= 35:
            complexity -= 0.10

    # 2. Оценка близости к равной/напряжённой борьбе: в ±250 cp цена ошибки максимальна.
    abs_cp = abs(best.side_cp)
    if best.side_mate is not None:
        if abs(best.side_mate) <= 2:
            complexity -= 0.15
        else:
            complexity += 0.05
    elif abs_cp <= 250:
        complexity += 0.10
    elif abs_cp >= 650:
        complexity -= 0.25
    elif abs_cp >= 400:
        complexity -= 0.12

    # 3. Тактическое напряжение: наличие шаха, взятий или фигур под боем.
    has_tension = board.is_check()
    if not has_tension:
        for sq, piece in board.piece_map().items():
            if piece.piece_type != chess.PAWN and board.is_attacked_by(not piece.color, sq):
                has_tension = True
                break
    if has_tension:
        complexity += 0.10

    # 4. На поздних ходах количество вариантов резко падает — слегка снижаем вес.
    if legal_count <= 6:
        complexity -= 0.12

    return max(0.55, min(1.45, complexity))


def _is_genuine_sacrifice(
    board: chess.Board,
    move: chess.Move,
    mover_color: chess.Color,
) -> bool:
    """Проверяет, является ли ход настоящей материальной жертвой (а не обычным разменом).

    Критерий Brilliant на Chess.com требует реальную жертву материала:
    - Ходит лёгкая/тяжёлая фигура (слон, конь, ладья, ферзь) на битое соперником поле.
    - При этом либо мы не забираем на этом поле равноценную/старшую фигуру (не размен),
      либо фигура остаётся под боем более дешёвой фигуры соперника или вообще без защиты.
    """
    moved_piece = board.piece_at(move.from_square)
    if moved_piece is None:
        return False
    moved_val = _PIECE_VALUES.get(moved_piece.piece_type, 0)
    # Пешечные ходы и ходы королём крайне редко классифицируются как Brilliant-жертва.
    if moved_val < 300:
        return False

    # Если это взятие на проходе или рокировка — не жертва.
    if board.is_castling(move):
        return False

    captured_piece = board.piece_at(move.to_square)
    captured_val = _PIECE_VALUES.get(captured_piece.piece_type, 0) if captured_piece else 0

    # Взятие равноценной или более дорогой фигуры — это размен, а не жертва.
    if captured_val >= moved_val:
        return False

    after = board.copy(stack=False)
    after.push(move)
    opp_color = not mover_color
    to_sq = move.to_square

    if not after.is_attacked_by(opp_color, to_sq):
        return False

    # Если поле защищено нашей фигурой, жертвой всё равно считается ситуация, когда
    # соперник может побить более дешёвой фигурой (например, пешкой или конём ладью/ферзя)
    # либо бьёт королём при взятии нашей фигуры без ответного взятия короля (например, Bxf7+).
    opp_attackers = after.attackers(opp_color, to_sq)
    min_opp_att_val = min(
        (_PIECE_VALUES.get(after.piece_at(sq).piece_type, 0) for sq in opp_attackers if after.piece_at(sq)),
        default=900,
    )
    is_defended = after.is_attacked_by(mover_color, to_sq)
    opp_king_mask = after.pieces_mask(chess.KING, opp_color)
    attacked_by_king = bool(int(opp_attackers) & opp_king_mask)

    if not is_defended:
        return True
    if min_opp_att_val < moved_val:
        return True
    if attacked_by_king and captured_val < moved_val:
        return True
    return False


def is_brilliant_candidate(
    board: chess.Board,
    candidate: MoveCandidate,
    candidates: list[MoveCandidate],
    player_is_white: bool,
) -> bool:
    """Определяет, соответствует ли ход категории Brilliant (!!) по логике Chess.com.

    Условия Brilliant:
    1. Ход является лучшим (rank == 1 и потеря <= 5 cp).
    2. Ход — настоящая материальная жертва (_is_genuine_sacrifice).
    3. Ход критически превосходит 2-й по силе вариант (разрыв >= 120 cp или единственный
       сохраняющий форсированный мат / перевес), то есть его непросто найти человеку.
    4. Позиция не является уже тривиально разгромной (+6.50 и выше до хода), если только
       это не матовая комбинация с жертвой.
    """
    if not candidates or candidate.rank != 1:
        return False
    if candidate.cp_loss > 5:
        return False
    if not _is_genuine_sacrifice(board, chess.Move.from_uci(candidate.move_uci), board.turn):
        return False

    # Проверяем явное превосходство над 2-м вариантом (иначе это просто один из хороших ходов).
    if len(candidates) >= 2:
        second = candidates[1]
        gap_cp = candidate.side_cp - second.side_cp
        keeps_unique_mate = candidate.is_forced_mate_for_us and not second.is_forced_mate_for_us
        if gap_cp < 120 and not keeps_unique_mate:
            return False
    else:
        # Если легальный ход всего один — он вынужденный, не Brilliant.
        return False

    # В уже полностью разгромной позиции (+7.00 и выше) без форсированного мата
    # Chess.com редко даёт Brilliant.
    if candidate.side_cp >= 700 and not candidate.is_forced_mate_for_us:
        return False

    # Оцениваем оценку позиции ДО хода: спасение равной/сложной позиции или развитие атаки
    # ценится выше, чем добивание в полностью решённом эндшпиле.
    if not candidate.is_forced_mate_for_us and candidate.side_cp >= 650:
        # Даже при разгромном перевесе яркая жертва возможна, если разрыв огромен (>= 180 cp).
        gap_cp = candidate.side_cp - candidates[1].side_cp if len(candidates) >= 2 else 0
        if gap_cp < 180:
            return False

    _ = player_is_white
    return True


def classify_chess_com_move(
    board: chess.Board,
    cand: MoveCandidate,
    candidates: list[MoveCandidate],
    player_is_white: bool,
) -> str:
    """Классифицирует ход по шкале Chess.com (Brilliant, Great, Best, Excellent, Good, Inaccuracy, Mistake, Blunder)."""
    if is_brilliant_candidate(board, cand, candidates, player_is_white):
        return "brilliant"

    is_top = cand.rank == 1 or (cand.cp_loss <= 10 and cand.win_drop <= 0.35)
    if is_top:
        # Great (!): лучший ход в критический момент, когда 2-й вариант ощутимо хуже (>= 85 cp).
        if len(candidates) >= 2 and (cand.side_cp - candidates[1].side_cp) >= 85:
            return "great"
        return "best"

    # Для не лучших ходов используем ту же формулу effective_drop, что и в accuracy_limiter / game_review.
    eff_drop = cand.effective_drop
    if eff_drop <= 2.8:
        return "excellent"
    if eff_drop <= 6.0:
        return "good"
    if eff_drop <= 11.0:
        return "inaccuracy"
    if eff_drop <= 18.0:
        return "mistake"
    return "blunder"


def _rating_to_prior_skill(rating: int) -> float:
    """Обратное преобразование Chess.com Game Rating -> нормализованный навык (0..1)."""
    clamped = max(100, min(3000, int(rating)))
    return max(0.05, min(1.0, ((clamped - 100.0) / 3000.0) ** (1.0 / 1.65)))


def _skill_to_rating(avg_skill: float) -> int:
    """Преобразует взвешенный навык (0..1) в непрерывный целочисленный Game Rating (100..3000)."""
    s = max(0.0, min(1.0, float(avg_skill)))
    rating = 100.0 + 3000.0 * (s ** 1.65)
    return int(round(max(100.0, min(3000.0, rating))))


def _move_skill(move_accuracy: float, cp_loss: int) -> float:
    """Вычисляет нормализованный навык одного хода (0..1) на основе точности и ACPL."""
    acc_norm = max(0.0, min(1.0, float(move_accuracy) / 100.0))
    capped_cp = max(0, min(600, int(cp_loss)))
    acpl_score = 1.0 / (1.0 + (capped_cp / 65.0) ** 1.15)
    return 0.55 * acc_norm + 0.45 * acpl_score


def _contribution_weight(contrib: MoveContribution) -> float:
    """Вес хода в расчёте Game Rating с учётом сложности позиции и дебютной книги."""
    w = max(0.5, min(1.5, float(contrib.complexity)))
    # В первые 3 хода партии при малой потере (<= 12 cp) снижаем вес, чтобы 1-2 книжных хода
    # не взвинчивали Game Rating искусственно до 3000.
    if contrib.move_number <= 3 and contrib.cp_loss <= 12:
        w *= 0.65
    return w


def compute_chess_com_game_rating(
    contributions: list[MoveContribution],
    prior_rating: int | None = None,
) -> int | None:
    """Рассчитывает Chess.com Game Rating (100..3000) по списку ходов и сложности позиций.

    Если передан prior_rating и ходов ещё мало (1-5 полуходов), применяется мягкое
    байесовское сглаживание в пространстве навыка, чтобы 1-й ход не вызывал резкий скачок.
    """
    if not contributions:
        if prior_rating is not None:
            return int(max(100, min(3000, prior_rating)))
        return None

    weighted_skill_sum = 0.0
    weight_sum = 0.0
    for contrib in contributions:
        w = _contribution_weight(contrib)
        weighted_skill_sum += w * _move_skill(contrib.move_accuracy, contrib.cp_loss)
        weight_sum += w

    if weight_sum <= 0.0:
        return prior_rating if prior_rating is not None else 1000

    if prior_rating is not None:
        # prior_weight = 2.0 ходов сглаживают старт партии (1-4 ходы), но быстро уступают
        # реальным данным партии начиная с 5-6 хода.
        prior_w = 2.0
        prior_skill = _rating_to_prior_skill(prior_rating)
        avg_skill = (weighted_skill_sum + prior_w * prior_skill) / (weight_sum + prior_w)
    else:
        avg_skill = weighted_skill_sum / weight_sum

    return _skill_to_rating(avg_skill)


def project_game_rating_after_candidate(
    existing_contributions: list[MoveContribution],
    cand: MoveCandidate,
    complexity: float,
    move_number: int,
    prior_rating: int | None = None,
) -> int:
    """Прогнозирует Game Rating игрока сразу после выполнения хода cand."""
    next_contrib = MoveContribution(
        move_accuracy=cand.move_accuracy,
        cp_loss=cand.cp_loss,
        win_drop=cand.win_drop,
        complexity=complexity,
        move_number=move_number,
    )
    rating = compute_chess_com_game_rating(
        list(existing_contributions) + [next_contrib],
        prior_rating=prior_rating,
    )
    return rating if rating is not None else 1000


def project_game_accuracy_after_candidate(
    existing_accuracies: list[float],
    cand: MoveCandidate,
) -> float:
    """Прогнозирует среднюю точность партии игрока (CAPS2) после выполнения хода cand."""
    accs = list(existing_accuracies) + [cand.move_accuracy]
    proj = game_accuracy_percent(accs)
    return float(proj) if proj is not None else float(cand.move_accuracy)


def compute_target_accuracy(opponent_accuracy: float, accuracy_gap: int) -> float:
    """Вычисляет целевую точность игрока: Target Accuracy = Opponent Accuracy + gap."""
    gap = ChessComMaskerSettings(accuracy_gap=accuracy_gap).normalized_gap()
    return max(20.0, min(99.5, float(opponent_accuracy) + float(gap)))


def blend_live_and_external_stats(
    live: SideGameStats,
    external: SideGameStats | None = None,
) -> SideGameStats:
    """Объединяет live-статистику с доски (GameReviewTracker) и внешние/ручные данные о сопернике.

    Логика смешивания:
    - Для противника: на старте партии (0-2 хода) опираемся на данные Chess.com API / ручной ввод,
      затем (3+ хода) плавно переходим на реальную live-статистику текущей партии.
    - Для игрока: приоритет всегда у live-статистики текущей партии.
    """
    if external is None:
        return live

    # Если ходов ещё нет — полностью используем внешние данные (API / ручной ввод).
    if live.total_moves == 0:
        return SideGameStats(
            accuracy=external.accuracy if external.accuracy is not None else live.accuracy,
            game_rating=external.game_rating if external.game_rating is not None else (
                external.elo if external.elo is not None else live.game_rating
            ),
            elo=external.elo if external.elo is not None else (
                external.game_rating if external.game_rating is not None else live.elo
            ),
            best_moves=external.best_moves if external.best_moves > 0 else live.best_moves,
            brilliant_moves=live.brilliant_moves,
            great_moves=live.great_moves,
            inaccuracies=live.inaccuracies,
            mistakes=live.mistakes,
            blunders=live.blunders,
            total_moves=0,
            move_contributions=list(live.move_contributions),
            username=external.username or live.username,
            source=external.source,
        )

    # Если в партии сыграно 1-2 хода и есть внешний ориентир точности противника,
    # сглаживаем выборку, чтобы 1 дебютный ход не давал ложные 100%.
    blended_acc = live.accuracy
    if external.accuracy is not None and live.accuracy is not None and live.total_moves < 4:
        w_live = live.total_moves / 4.0
        blended_acc = round(w_live * live.accuracy + (1.0 - w_live) * external.accuracy, 1)

    blended_rating = live.game_rating
    ext_rating = external.game_rating if external.game_rating is not None else external.elo
    if ext_rating is not None and live.game_rating is not None and live.total_moves < 5:
        w_live = live.total_moves / 5.0
        blended_rating = int(round(w_live * live.game_rating + (1.0 - w_live) * ext_rating))
    elif ext_rating is not None and live.game_rating is None:
        blended_rating = ext_rating

    # Если пользователь явно указал базовый ориентир Best-ходов для короткой партии,
    # берём максимум между live и ручной оценкой только на 0-2 ходах, далее — реальный live.
    blended_best = live.best_moves
    if live.total_moves <= 2 and external.best_moves > blended_best:
        blended_best = external.best_moves

    return SideGameStats(
        accuracy=blended_acc,
        game_rating=blended_rating,
        elo=external.elo if external.elo is not None else live.elo,
        best_moves=blended_best,
        brilliant_moves=live.brilliant_moves,
        great_moves=live.great_moves,
        inaccuracies=live.inaccuracies,
        mistakes=live.mistakes,
        blunders=live.blunders,
        total_moves=live.total_moves,
        move_contributions=list(live.move_contributions),
        username=external.username or live.username,
        source=f"live+{external.source}" if (external.accuracy is not None or ext_rating is not None) else live.source,
    )


# ---------------------------------------------------------------------------
# Основной класс адаптивной маскировки под Chess.com
# ---------------------------------------------------------------------------


class ChessComMasker:
    """Модуль адаптивной маскировки подсказок под алгоритмы античита Chess.com.

    Приоритеты выбора хода:
    1. Game Rating Balancer (главный приоритет): Target Game Rating = Opponent Game Rating + (5..15).
       При превышении лимита бот остужает рейтинг ходом из топ-3 / топ-5.
    2. Лимит Brilliant-ходов: строго 0-1 за всю партию; при исчерпании лимита даже гениальный
       ход заменяется на Great / Excellent.
    3. Контроль Best-ходов: удержание числа Best-ходов примерно на уровне противника (+1..+2),
       замена лишних Best-ходов на Excellent.
    4. Естественные неточности (Inaccuracy): периодическое предложение безопасной лёгкой
       неточности, чтобы статистика не выглядела стерильной.
    5. Настройка разрыва точности (Accuracy Gap): Target Accuracy = Opponent Accuracy + (+2/+5/+10%).
    """

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._game_rating_offset: int | None = None

    def reset_game(self) -> None:
        """Сбрасывает случайное смещение Game Rating при начале новой партии."""
        self._game_rating_offset = None

    def _get_game_rating_offset(self, settings: ChessComMaskerSettings) -> int:
        """Возвращает случайную добавку к Game Rating противника в диапазоне [5, 15] на партию."""
        lo, hi = settings.normalized_rating_offset_bounds()
        if settings.random_seed is not None:
            local_rng = random.Random(settings.random_seed)
            return local_rng.randint(lo, hi)
        if self._game_rating_offset is None or not (lo <= self._game_rating_offset <= hi):
            self._game_rating_offset = self._rng.randint(lo, hi)
        return self._game_rating_offset

    def _get_rng(self, settings: ChessComMaskerSettings) -> random.Random:
        if settings.random_seed is not None:
            return random.Random(settings.random_seed)
        return self._rng

    def compute_status_summary(
        self,
        opponent_stats: SideGameStats,
        player_stats: SideGameStats,
        settings: ChessComMaskerSettings,
    ) -> tuple[int, int, int, int]:
        """Возвращает (текущий Rating, целевой Rating, Brilliant игрока, лимит Brilliant) для UI."""
        opp_rating = self._resolve_opponent_game_rating(opponent_stats)
        target_rating = opp_rating + self._get_game_rating_offset(settings)
        cur_rating = (
            player_stats.game_rating
            if player_stats.game_rating is not None
            else opp_rating
        )
        return (
            int(cur_rating),
            int(target_rating),
            int(player_stats.brilliant_moves),
            settings.normalized_brilliant_limit(),
        )

    def _resolve_opponent_game_rating(self, opponent_stats: SideGameStats) -> int:
        """Определяет опорный Game Rating противника для формулы Target = Opp + (5..15)."""
        if opponent_stats.game_rating is not None:
            return max(100, min(3000, int(opponent_stats.game_rating)))
        if opponent_stats.elo is not None:
            return max(100, min(3000, int(opponent_stats.elo)))
        if opponent_stats.accuracy is not None:
            # Если известен только процент точности противника (например, ручной ввод 48%),
            # вычисляем соответствующий ожидаемый Game Rating по обратной кривой.
            skill = max(0.08, min(0.98, float(opponent_stats.accuracy) / 100.0))
            return _skill_to_rating(skill)
        return 1000

    def _resolve_opponent_accuracy(self, opponent_stats: SideGameStats) -> float:
        """Определяет текущую точность противника (%)."""
        if opponent_stats.accuracy is not None:
            return max(15.0, min(99.5, float(opponent_stats.accuracy)))
        if opponent_stats.elo is not None:
            # Приближённая ожидаемая точность по Elo, если точность не была передана явно.
            elo = max(100, min(2800, int(opponent_stats.elo)))
            est = 45.0 + ((elo - 100.0) / 2700.0) * 42.0
            return max(35.0, min(92.0, est))
        return 65.0

    def select_move(
        self,
        board: chess.Board,
        candidates: list[MoveCandidate],
        opponent_stats: SideGameStats,
        player_stats: SideGameStats,
        settings: ChessComMaskerSettings,
    ) -> MaskerDecision:
        """Выбирает адаптированный ход из топ-N вариантов Stockfish под метрики Chess.com."""
        if not candidates:
            raise ValueError("Список кандидатов ходов не может быть пустым.")

        player_is_white = board.turn == chess.WHITE
        compute_move_candidates_metrics(candidates, player_is_white=player_is_white)

        best = candidates[0]
        n_cands = len(candidates)
        move_number = max(1, (len(board.move_stack) // 2) + 1)
        complexity = estimate_position_complexity(board, candidates)

        # Классифицируем всех кандидатов по шкале Chess.com.
        classifications: dict[str, str] = {
            c.move_uci: classify_chess_com_move(board, c, candidates, player_is_white)
            for c in candidates
        }
        original_cls = classifications[best.move_uci]

        # 1. Расчёт целевых показателей Chess.com.
        gap = settings.normalized_gap()
        brilliant_limit = settings.normalized_brilliant_limit()
        opp_acc = self._resolve_opponent_accuracy(opponent_stats)
        target_acc = compute_target_accuracy(opp_acc, gap)

        opp_rating = self._resolve_opponent_game_rating(opponent_stats)
        target_rating = opp_rating + self._get_game_rating_offset(settings)

        initial_prior = opp_rating if player_stats.total_moves <= 2 else None
        raw_contrib_rating = (
            compute_chess_com_game_rating(
                player_stats.move_contributions, prior_rating=initial_prior
            )
            if player_stats.move_contributions
            else None
        )
        current_rating = (
            player_stats.game_rating
            if player_stats.game_rating is not None
            else (raw_contrib_rating if raw_contrib_rating is not None else opp_rating)
        )
        # Если caller передал агрегированный game_rating без точного совпадения с move_contributions,
        # используем current_rating как prior_rating для корректного прогноза без скачка к 3000.
        if (
            not player_stats.move_contributions
            or (
                player_stats.game_rating is not None
                and raw_contrib_rating is not None
                and abs(raw_contrib_rating - player_stats.game_rating) > 80
            )
        ):
            prior_for_player: int | None = current_rating
        else:
            prior_for_player = initial_prior

        player_accs = [c.move_accuracy for c in player_stats.move_contributions]
        current_acc = (
            game_accuracy_percent(player_accs)
            if player_accs
            else player_stats.accuracy
        )

        def _proj_rating(cand: MoveCandidate) -> int:
            if (
                not player_stats.move_contributions
                or (
                    player_stats.game_rating is not None
                    and raw_contrib_rating is not None
                    and abs(raw_contrib_rating - player_stats.game_rating) > 80
                )
            ):
                # Для агрегированной или синтетической статистики моделируем один шаг напрямую
                # от текущего Game Rating игрока, чтобы прогноз был монотонным относительно хода.
                skill_now = _rating_to_prior_skill(current_rating)
                ref_skill = _move_skill(90.0, 15)
                cand_skill = _move_skill(cand.move_accuracy, cand.cp_loss)
                projected_skill = skill_now + 0.28 * (cand_skill - ref_skill)
                return _skill_to_rating(projected_skill)
            return project_game_rating_after_candidate(
                existing_contributions=player_stats.move_contributions,
                cand=cand,
                complexity=complexity,
                move_number=move_number,
                prior_rating=prior_for_player,
            )

        def _proj_acc(cand: MoveCandidate) -> float:
            return project_game_accuracy_after_candidate(player_accs, cand)

        # Если маскировка выключена или легальный ход всего один — возвращаем лучший ход движка.
        if not settings.enabled or n_cands == 1:
            proj_r = _proj_rating(best)
            proj_a = _proj_acc(best)
            return MaskerDecision(
                selected=best,
                engine_best=best,
                was_masked=False,
                reason="disabled" if not settings.enabled else "only_one_candidate",
                move_classification=original_cls,
                original_classification=original_cls,
                target_accuracy=round(target_acc, 1),
                target_game_rating=target_rating,
                opponent_game_rating=opp_rating,
                current_game_rating=current_rating,
                projected_game_rating=proj_r,
                projected_game_accuracy=round(proj_a, 1),
                brilliant_count=player_stats.brilliant_moves,
                max_brilliant=brilliant_limit,
                player_best_count=player_stats.best_moves,
                opponent_best_count=opponent_stats.best_moves,
                candidates_evaluated=n_cands,
            )

        # 2. Фильтр стратегической безопасности (не допускать зева мата и проигрыша выигранной позиции).
        safe_candidates = self._filter_strategically_safe(board, candidates, best)

        brilliant_exhausted = player_stats.brilliant_moves >= brilliant_limit
        best_margin = max(1, int(settings.best_move_margin))
        max_allowed_best = opponent_stats.best_moves + best_margin
        best_parity_reached = player_stats.best_moves >= max_allowed_best

        # Если лучший ход — Brilliant (!!), а лимит уже исчерпан, но стандартный фильтр
        # оставил только сам best, расширяем безопасный пул надёжными ходами (>= 0 cp),
        # чтобы гарантированно скрыть Brilliant.
        if (
            brilliant_exhausted
            and original_cls == "brilliant"
            and len([c for c in safe_candidates if classifications[c.move_uci] != "brilliant"]) == 0
        ):
            for cand in candidates:
                if (
                    cand.move_uci != best.move_uci
                    and not cand.is_mated_against_us
                    and classifications[cand.move_uci] != "brilliant"
                    and cand.side_cp >= 0
                ):
                    safe_candidates.append(cand)

        if len(safe_candidates) <= 1:
            proj_r = _proj_rating(best)
            proj_a = _proj_acc(best)
            return MaskerDecision(
                selected=best,
                engine_best=best,
                was_masked=False,
                reason="only_safe_candidate",
                move_classification=original_cls,
                original_classification=original_cls,
                target_accuracy=round(target_acc, 1),
                target_game_rating=target_rating,
                opponent_game_rating=opp_rating,
                current_game_rating=current_rating,
                projected_game_rating=proj_r,
                projected_game_accuracy=round(proj_a, 1),
                brilliant_count=player_stats.brilliant_moves,
                max_brilliant=brilliant_limit,
                player_best_count=player_stats.best_moves,
                opponent_best_count=opponent_stats.best_moves,
                candidates_evaluated=n_cands,
            )

        def _allowed_by_computer_limits(cand: MoveCandidate) -> bool:
            """Проверяет, не нарушает ли кандидат жёсткие лимиты Brilliant и Best."""
            cls = classifications[cand.move_uci]
            if brilliant_exhausted and cls == "brilliant":
                return False
            if best_parity_reached and cls in ("best", "brilliant"):
                return False
            return True

        # ------------------------------------------------------------------
        # ПРИОРИТЕТ 1: GAME RATING BALANCER (главный приоритет для Chess.com)
        # Если текущий или прогнозируемый Game Rating превышает Target Rating,
        # бот обязан выбрать менее идеальный ход из топ-3 / топ-5, чтобы остудить рейтинг.
        # ------------------------------------------------------------------
        best_proj_rating = _proj_rating(best)
        rating_over_limit = current_rating > target_rating or (
            best_proj_rating > target_rating and current_rating >= target_rating - 10
        )
        if rating_over_limit:
            cooling_pool_top5 = [
                c
                for c in safe_candidates
                if c.rank <= max(3, settings.top_n_cooling)
                and c.rank > 1
                and _allowed_by_computer_limits(c)
            ]
            # Если топ-5 не остужают рейтинг достаточно (например, все 5 ходов равны в дебюте),
            # расширяем пул до топ-10 безопасных ходов.
            cooling_pool_all = [
                c for c in safe_candidates if c.rank > 1 and _allowed_by_computer_limits(c)
            ]
            cooling_pool = cooling_pool_top5 if cooling_pool_top5 else cooling_pool_all

            if cooling_pool:
                # Если текущий рейтинг уже ощутимо выше цели, оцениваем кандидатов по тому,
                # насколько хорошо они опускают projected_rating к target_rating без зевка победы.
                under_target = [c for c in cooling_pool if _proj_rating(c) <= target_rating]
                if under_target:
                    # Из остужающих ходов выбираем самый качественный (ближайший к цели снизу),
                    # чтобы не переохладить рейтинг в зевок.
                    chosen = max(under_target, key=lambda c: (_proj_rating(c), c.side_cp))
                    reason = "rating_cooling_top5"
                else:
                    # Все ходы из топ-5 всё ещё выше цели — берём самый остужающий из топ-5,
                    # а если перегрев > 120 пунктов, смотрим среди всех безопасных (топ-10).
                    if current_rating - target_rating > 120 and cooling_pool_all:
                        chosen = min(
                            cooling_pool_all,
                            key=lambda c: (_proj_rating(c), -c.side_cp),
                        )
                    else:
                        chosen = min(
                            cooling_pool,
                            key=lambda c: (_proj_rating(c), -c.side_cp),
                        )
                    reason = "rating_cooling_deep"
                return self._build_decision(
                    chosen=chosen,
                    best=best,
                    reason=reason,
                    classifications=classifications,
                    original_cls=original_cls,
                    target_acc=target_acc,
                    target_rating=target_rating,
                    opp_rating=opp_rating,
                    current_rating=current_rating,
                    proj_r=_proj_rating(chosen),
                    proj_a=_proj_acc(chosen),
                    player_stats=player_stats,
                    opponent_stats=opponent_stats,
                    brilliant_limit=brilliant_limit,
                    n_cands=n_cands,
                )

        # ------------------------------------------------------------------
        # ПРИОРИТЕТ 2: СКРЫТИЕ ЛИШНИХ BRILLIANT-ХОДОВ (строгий лимит 0-1)
        # Если лучший ход движка классифицирован как Brilliant, а лимит исчерпан,
        # заменяем его на Great или Excellent.
        # ------------------------------------------------------------------
        if brilliant_exhausted and original_cls == "brilliant":
            non_brilliant_safe = [
                c
                for c in safe_candidates
                if c.move_uci != best.move_uci and classifications[c.move_uci] != "brilliant"
            ]
            # Если лучший ход — рискованная Brilliant-жертва (+2.00), а 2-й вариант ведёт к
            # надёжной равной/слегка лучшей позиции (>= 0 cp), всё равно скрываем Brilliant!
            if not non_brilliant_safe:
                non_brilliant_safe = [
                    c
                    for c in candidates
                    if c.move_uci != best.move_uci
                    and not c.is_mated_against_us
                    and classifications[c.move_uci] != "brilliant"
                    and c.side_cp >= 0
                ]
            if non_brilliant_safe:
                preferred = [
                    c
                    for c in non_brilliant_safe
                    if classifications[c.move_uci] in ("great", "excellent", "good")
                ]
                pool = preferred if preferred else non_brilliant_safe
                chosen = self._pick_closest_to_targets(
                    pool=pool,
                    target_acc=target_acc,
                    target_rating=target_rating,
                    current_acc=current_acc,
                    player_moves_count=player_stats.total_moves,
                    proj_acc_fn=_proj_acc,
                    proj_rating_fn=_proj_rating,
                    rng=self._get_rng(settings),
                )
                return self._build_decision(
                    chosen=chosen,
                    best=best,
                    reason="brilliant_limit_replaced",
                    classifications=classifications,
                    original_cls=original_cls,
                    target_acc=target_acc,
                    target_rating=target_rating,
                    opp_rating=opp_rating,
                    current_rating=current_rating,
                    proj_r=_proj_rating(chosen),
                    proj_a=_proj_acc(chosen),
                    player_stats=player_stats,
                    opponent_stats=opponent_stats,
                    brilliant_limit=brilliant_limit,
                    n_cands=n_cands,
                )

        # ------------------------------------------------------------------
        # ПРИОРИТЕТ 3: КОНТРОЛЬ BEST-ХОДОВ (примерно равно противнику, +1..+2)
        # Если количество Best-ходов игрока достигло лимита opponent_best + margin,
        # заменяем лучший ход на качественный Excellent из топ-3 / топ-5.
        # ------------------------------------------------------------------
        if best_parity_reached and original_cls in ("best", "brilliant"):
            excellent_alts = [
                c
                for c in safe_candidates
                if c.move_uci != best.move_uci
                and _allowed_by_computer_limits(c)
                and classifications[c.move_uci] in ("excellent", "great", "good")
            ]
            if excellent_alts:
                chosen = self._pick_closest_to_targets(
                    pool=excellent_alts,
                    target_acc=target_acc,
                    target_rating=target_rating,
                    current_acc=current_acc,
                    player_moves_count=player_stats.total_moves,
                    proj_acc_fn=_proj_acc,
                    proj_rating_fn=_proj_rating,
                    rng=self._get_rng(settings),
                )
                return self._build_decision(
                    chosen=chosen,
                    best=best,
                    reason="best_parity_excellent",
                    classifications=classifications,
                    original_cls=original_cls,
                    target_acc=target_acc,
                    target_rating=target_rating,
                    opp_rating=opp_rating,
                    current_rating=current_rating,
                    proj_r=_proj_rating(chosen),
                    proj_a=_proj_acc(chosen),
                    player_stats=player_stats,
                    opponent_stats=opponent_stats,
                    brilliant_limit=brilliant_limit,
                    n_cands=n_cands,
                )

        # ------------------------------------------------------------------
        # ПРИОРИТЕТ 4: ЕСТЕСТВЕННЫЕ НЕТОЧНОСТИ (Inaccuracy), ЧТОБЫ СТАТИСТИКА
        # НЕ ВЫГЛЯДЕЛА СТЕРИЛЬНОЙ
        # ------------------------------------------------------------------
        if settings.allow_inaccuracies and not best.is_forced_mate_for_us and best.side_cp >= -20:
            if self._should_offer_inaccuracy(board, player_stats, opponent_stats, settings):
                inaccuracy_pool = [
                    c
                    for c in safe_candidates
                    if 4.5 <= c.effective_drop <= 11.5
                    and _allowed_by_computer_limits(c)
                    and c.side_cp >= max(-35, best.side_cp - 120)
                ]
                if inaccuracy_pool:
                    chosen = self._pick_closest_to_targets(
                        pool=inaccuracy_pool,
                        target_acc=target_acc,
                        target_rating=target_rating,
                        current_acc=current_acc,
                        player_moves_count=player_stats.total_moves,
                        proj_acc_fn=_proj_acc,
                        proj_rating_fn=_proj_rating,
                        rng=self._get_rng(settings),
                    )
                    return self._build_decision(
                        chosen=chosen,
                        best=best,
                        reason="anti_sterile_inaccuracy",
                        classifications=classifications,
                        original_cls=original_cls,
                        target_acc=target_acc,
                        target_rating=target_rating,
                        opp_rating=opp_rating,
                        current_rating=current_rating,
                        proj_r=_proj_rating(chosen),
                        proj_a=_proj_acc(chosen),
                        player_stats=player_stats,
                        opponent_stats=opponent_stats,
                        brilliant_limit=brilliant_limit,
                        n_cands=n_cands,
                    )

        # ------------------------------------------------------------------
        # ПРИОРИТЕТ 5: ПОДГОНКА ПОД ЦЕЛЕВУЮ ТОЧНОСТЬ (Target = Opp + Gap)
        # ------------------------------------------------------------------
        eligible = [c for c in safe_candidates if _allowed_by_computer_limits(c)]
        if not eligible:
            eligible = safe_candidates

        # Если лимит Best почти достигнут (уже +1 к сопернику) и наша точность не проседает,
        # слегка предпочитаем Excellent вместо лишнего Best.
        if (
            original_cls == "best"
            and player_stats.best_moves == max_allowed_best - 1
            and opponent_stats.total_moves >= 3
            and (current_acc is None or current_acc >= target_acc - 3.0)
        ):
            non_best = [c for c in eligible if classifications[c.move_uci] != "best"]
            if non_best:
                eligible = non_best

        chosen = self._pick_closest_to_targets(
            pool=eligible,
            target_acc=target_acc,
            target_rating=target_rating,
            current_acc=current_acc,
            player_moves_count=player_stats.total_moves,
            proj_acc_fn=_proj_acc,
            proj_rating_fn=_proj_rating,
            rng=self._get_rng(settings),
        )
        reason = (
            "kept_best_matching_targets"
            if chosen.move_uci == best.move_uci
            else "target_accuracy_matched"
        )
        return self._build_decision(
            chosen=chosen,
            best=best,
            reason=reason,
            classifications=classifications,
            original_cls=original_cls,
            target_acc=target_acc,
            target_rating=target_rating,
            opp_rating=opp_rating,
            current_rating=current_rating,
            proj_r=_proj_rating(chosen),
            proj_a=_proj_acc(chosen),
            player_stats=player_stats,
            opponent_stats=opponent_stats,
            brilliant_limit=brilliant_limit,
            n_cands=n_cands,
        )

    def _build_decision(
        self,
        chosen: MoveCandidate,
        best: MoveCandidate,
        reason: str,
        classifications: dict[str, str],
        original_cls: str,
        target_acc: float,
        target_rating: int,
        opp_rating: int,
        current_rating: int,
        proj_r: int,
        proj_a: float,
        player_stats: SideGameStats,
        opponent_stats: SideGameStats,
        brilliant_limit: int,
        n_cands: int,
    ) -> MaskerDecision:
        return MaskerDecision(
            selected=chosen,
            engine_best=best,
            was_masked=(chosen.move_uci != best.move_uci),
            reason=reason,
            move_classification=classifications.get(chosen.move_uci, "excellent"),
            original_classification=original_cls,
            target_accuracy=round(target_acc, 1),
            target_game_rating=target_rating,
            opponent_game_rating=opp_rating,
            current_game_rating=current_rating,
            projected_game_rating=proj_r,
            projected_game_accuracy=round(proj_a, 1),
            brilliant_count=player_stats.brilliant_moves,
            max_brilliant=brilliant_limit,
            player_best_count=player_stats.best_moves,
            opponent_best_count=opponent_stats.best_moves,
            candidates_evaluated=n_cands,
        )

    @staticmethod
    def _filter_strategically_safe(
        board: chess.Board,
        candidates: list[MoveCandidate],
        best: MoveCandidate,
    ) -> list[MoveCandidate]:
        """Отбирает кандидатов, не допускающих зева мата и не упускающих выигрышную позицию."""
        safe: list[MoveCandidate] = []
        for cand in candidates:
            # Никогда не допускаем форсированный мат против нас.
            if cand.is_mated_against_us and not best.is_mated_against_us:
                continue

            # Если у нас форсированный мат — разрешаем только ходы, сохраняющие мат
            # (или уверенно выигрышный перевес +4.50, если это единственный способ скрыть Brilliant M1).
            if best.is_forced_mate_for_us:
                if cand.is_forced_mate_for_us and cand.side_mate is not None and best.side_mate is not None:
                    max_delay = max(best.side_mate + 2, 4) if best.side_mate <= 3 else best.side_mate + 1
                    if cand.side_mate <= max_delay:
                        safe.append(cand)
                elif cand.side_cp >= 450:
                    safe.append(cand)
                continue

            # Если позиция уже явно хуже (-120 cp и ниже) — держим минимальную потерю.
            if best.side_cp <= -120:
                if best.side_cp - cand.side_cp <= 15:
                    safe.append(cand)
                continue

            # В обычной или выигрышной позиции не допускаем обвала в проигрыш,
            # но позволяем заменить Brilliant-жертву (+2.30) на надёжный позиционный ход (>= +0.30).
            cp_drop = max(0, best.side_cp - cand.side_cp)
            if best.side_cp >= 300:
                floor_cp = min(280, max(140, int(best.side_cp * 0.42)))
                if cand.side_cp >= floor_cp:
                    safe.append(cand)
            elif best.side_cp >= 120:
                floor_cp = max(15, int(best.side_cp * 0.22))
                if cand.side_cp >= floor_cp:
                    safe.append(cand)
            elif best.side_cp >= 30:
                floor_cp = max(-35, best.side_cp - 120)
                if cand.side_cp >= floor_cp and cp_drop <= 120:
                    safe.append(cand)
            else:
                # Равная / слегка хуже позиция: не уходим в явный проигрыш.
                if cand.side_cp >= max(-95, best.side_cp - 90) and cp_drop <= 95:
                    safe.append(cand)

        return safe if safe else [best]

    def _should_offer_inaccuracy(
        self,
        board: chess.Board,
        player_stats: SideGameStats,
        opponent_stats: SideGameStats,
        settings: ChessComMaskerSettings,
    ) -> bool:
        """Решает, стоит ли в текущей спокойной позиции предложить лёгкую неточность (?!)."""
        rng = self._get_rng(settings)
        move_num = (
            max(1, (len(board.move_stack) // 2) + 1)
            if board.move_stack
            else max(1, player_stats.total_moves + 1)
        )

        player_errs = player_stats.inaccuracies + player_stats.mistakes
        opp_errs = opponent_stats.inaccuracies + opponent_stats.mistakes

        # Не предлагаем неточности слишком часто (минимум 3 полных хода между неточностями,
        # чтобы статистика была естественной, а не чередой ошибок).
        recent_inaccuracy = any(
            c.cp_loss >= 28 and c.win_drop >= 4.5
            for c in player_stats.move_contributions[-4:]
        )
        if recent_inaccuracy:
            return False

        # Если у соперника уже есть ошибки, а у нас стерильный ноль после 5-го хода —
        # повышаем шанс естественной неточности.
        if move_num >= 5 and player_errs == 0 and opp_errs >= 1:
            return rng.random() < max(settings.inaccuracy_probability, 0.38)
        if move_num >= 7 and player_errs + 2 <= opp_errs:
            return rng.random() < max(settings.inaccuracy_probability, 0.30)

        # Периодическая лёгкая неточность для человеческой статистики.
        if move_num >= 4 and player_errs <= 1:
            return rng.random() < settings.inaccuracy_probability
        return False

    @staticmethod
    def _pick_closest_to_targets(
        pool: list[MoveCandidate],
        target_acc: float,
        target_rating: int,
        current_acc: float | None,
        player_moves_count: int,
        proj_acc_fn,
        proj_rating_fn,
        rng: random.Random,
    ) -> MoveCandidate:
        """Взвешенный выбор хода, оптимально приближающего точность и Game Rating к целям."""
        if len(pool) == 1:
            return pool[0]

        n_next = max(1, player_moves_count + 1)
        if current_acc is not None:
            # Требуемая точность хода, чтобы подтянуть среднюю точность партии к target_acc.
            needed_move_acc = n_next * target_acc - (n_next - 1) * current_acc
            needed_move_acc = max(35.0, min(100.0, needed_move_acc))
            desired_move_acc = 0.45 * needed_move_acc + 0.55 * target_acc
        else:
            desired_move_acc = target_acc

        scored: list[tuple[MoveCandidate, float]] = []
        for cand in pool:
            p_acc = proj_acc_fn(cand)
            p_rat = proj_rating_fn(cand)

            # Близость к желаемой точности хода и к целевому Game Rating (не превышая рейтинг).
            acc_dist = abs(cand.move_accuracy - desired_move_acc)
            rat_dist = abs(p_rat - target_rating)
            over_penalty = max(0.0, p_rat - target_rating) * 0.8

            score = acc_dist * 1.4 + rat_dist * 0.14 + over_penalty
            weight = math.exp(-score / 12.0) + 0.01
            scored.append((cand, max(0.005, weight)))

        total = sum(w for _, w in scored)
        if total <= 0.0:
            return scored[0][0]

        roll = rng.random() * total
        acc_w = 0.0
        for cand, w in scored:
            acc_w += w
            if acc_w >= roll:
                return cand
        return scored[-1][0]


def get_chess_com_safe_move(
    board: chess.Board,
    top_moves: list[MoveCandidate],
    opponent_stats: SideGameStats | dict[str, object],
    player_stats: SideGameStats | dict[str, object],
    user_settings: ChessComMaskerSettings | dict[str, object],
    masker: ChessComMasker | None = None,
) -> MaskerDecision:
    """Функциональная обёртка над ChessComMasker.select_move (совместима со словарями и dataclass)."""
    if isinstance(opponent_stats, dict):
        opp = SideGameStats.from_dict(opponent_stats)
    else:
        opp = opponent_stats

    if isinstance(player_stats, dict):
        plr = SideGameStats.from_dict(player_stats)
    else:
        plr = player_stats

    if isinstance(user_settings, dict):
        cfg = ChessComMaskerSettings(
            enabled=bool(user_settings.get("enabled", True)),
            accuracy_gap=int(user_settings.get("accuracy_gap", 5)),
            max_brilliant_moves=int(user_settings.get("max_brilliant_moves", 1)),
            rating_offset_min=int(user_settings.get("rating_offset_min", DEFAULT_RATING_OFFSET_MIN)),
            rating_offset_max=int(user_settings.get("rating_offset_max", DEFAULT_RATING_OFFSET_MAX)),
            best_move_margin=int(user_settings.get("best_move_margin", 2)),
            allow_inaccuracies=bool(user_settings.get("allow_inaccuracies", True)),
        )
    else:
        cfg = user_settings

    active_masker = masker or ChessComMasker()
    return active_masker.select_move(
        board=board,
        candidates=top_moves,
        opponent_stats=opp,
        player_stats=plr,
        settings=cfg,
    )


# ---------------------------------------------------------------------------
# Получение статистики противника из официального публичного API Chess.com
# ---------------------------------------------------------------------------

_PGN_ACCURACY_RE = re.compile(r'\[%accuracy\s+"[^"]*?(white|black)\s+([0-9]+(?:\.[0-9]+)?)[^"]*"\]', re.IGNORECASE)
_PGN_WHITE_ACC_RE = re.compile(r'\[WhiteAccuracy\s+"([0-9]+(?:\.[0-9]+)?)"\]')
_PGN_BLACK_ACC_RE = re.compile(r'\[BlackAccuracy\s+"([0-9]+(?:\.[0-9]+)?)"\]')


def parse_chess_com_pgn_accuracy(pgn_text: str, username: str) -> float | None:
    """Извлекает точность указанного игрока (Chess.com accuracy) из PGN-текста партии."""
    target = username.strip().lower()
    if not pgn_text or not target:
        return None

    white_match = re.search(r'\[White\s+"([^"]+)"\]', pgn_text)
    black_match = re.search(r'\[Black\s+"([^"]+)"\]', pgn_text)
    if not white_match or not black_match:
        return None

    white_name = white_match.group(1).strip().lower()
    black_name = black_match.group(1).strip().lower()

    if target == white_name:
        m = _PGN_WHITE_ACC_RE.search(pgn_text)
        if m:
            return float(m.group(1))
        for color, val in _PGN_ACCURACY_RE.findall(pgn_text):
            if color.lower() == "white":
                return float(val)
    elif target == black_name:
        m = _PGN_BLACK_ACC_RE.search(pgn_text)
        if m:
            return float(m.group(1))
        for color, val in _PGN_ACCURACY_RE.findall(pgn_text):
            if color.lower() == "black":
                return float(val)
    return None


def _chess_com_get_json(url: str, timeout: float = 5.0) -> object:
    """Выполняет безопасный GET-запрос к публичному JSON API Chess.com."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ChessScreenAssistant/1.0 (PublicStatsLookup)",
            "Accept": "application/json",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def fetch_chess_com_opponent_stats(
    username: str,
    time_class: str | None = None,
    max_games: int = 12,
    timeout: float = 5.0,
) -> ChessComOpponentProfile:
    """Загружает публичную статистику противника с официального Chess.com PubAPI.

    Использует открытые эндпоинты (не требуют ключа и не вмешиваются в DOM браузера):
    - https://api.chess.com/pub/player/{username}/stats
    - https://api.chess.com/pub/player/{username}/games/archives
    """
    clean_name = username.strip().lower()
    chosen_tc = (time_class or "").strip().lower()
    if not clean_name:
        return ChessComOpponentProfile(
            username="",
            status_message="Введите ник противника на Chess.com.",
        )

    encoded = urllib.parse.quote(clean_name)
    stats_url = f"https://api.chess.com/pub/player/{encoded}/stats"

    try:
        stats_data = _chess_com_get_json(stats_url, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ChessComOpponentProfile(
                username=clean_name,
                status_message=f"Игрок '{clean_name}' не найден на Chess.com.",
            )
        return ChessComOpponentProfile(
            username=clean_name,
            status_message=f"Ошибка API Chess.com (HTTP {exc.code}).",
        )
    except Exception as exc:
        logger.warning("Chess.com API lookup failed for %s: %s", clean_name, exc)
        return ChessComOpponentProfile(
            username=clean_name,
            status_message=f"Не удалось подключиться к Chess.com API: {exc}",
        )

    if not isinstance(stats_data, dict):
        return ChessComOpponentProfile(
            username=clean_name,
            status_message="Некорректный ответ Chess.com API.",
        )

    # Выбираем приоритетный формат контроля времени (rapid -> blitz -> bullet -> daily).
    tc_priority = [chosen_tc] if chosen_tc in ("rapid", "blitz", "bullet", "daily") else [
        "rapid",
        "blitz",
        "bullet",
        "daily",
    ]
    rating: int | None = None
    resolved_tc = tc_priority[0]
    for tc in tc_priority:
        block = stats_data.get(f"chess_{tc}")
        if isinstance(block, dict):
            last = block.get("last")
            best = block.get("best")
            val = (
                last.get("rating")
                if isinstance(last, dict) and last.get("rating")
                else (best.get("rating") if isinstance(best, dict) else None)
            )
            if isinstance(val, (int, float)):
                rating = int(val)
                resolved_tc = tc
                break

    # Пытаемся получить среднюю точность из последних завершённых партий игрока.
    avg_accuracy: float | None = None
    avg_best_moves: int | None = None
    accuracies: list[float] = []
    best_counts: list[int] = []

    try:
        archives_data = _chess_com_get_json(
            f"https://api.chess.com/pub/player/{encoded}/games/archives",
            timeout=timeout,
        )
        archives = (
            archives_data.get("archives", [])
            if isinstance(archives_data, dict)
            else []
        )
        for archive_url in reversed(archives[-3:]):
            month_data = _chess_com_get_json(str(archive_url), timeout=timeout)
            games = month_data.get("games", []) if isinstance(month_data, dict) else []
            for game in reversed(games):
                if not isinstance(game, dict):
                    continue
                if chosen_tc and game.get("time_class") != chosen_tc:
                    continue
                acc_obj = game.get("accuracies")
                if not isinstance(acc_obj, dict):
                    continue
                white_info = game.get("white") or {}
                black_info = game.get("black") or {}
                w_name = str(white_info.get("username", "")).strip().lower()
                b_name = str(black_info.get("username", "")).strip().lower()
                if w_name == clean_name and isinstance(acc_obj.get("white"), (int, float)):
                    accuracies.append(float(acc_obj["white"]))
                elif b_name == clean_name and isinstance(acc_obj.get("black"), (int, float)):
                    accuracies.append(float(acc_obj["black"]))
                if len(accuracies) >= max_games:
                    break
            if len(accuracies) >= max_games:
                break
    except Exception as exc:
        logger.info("Could not load recent games accuracies for %s: %s", clean_name, exc)

    if accuracies:
        avg_accuracy = round(sum(accuracies) / len(accuracies), 1)

    # Оценка ожидаемого Game Rating по точности (если партии с accuracy найдены) или по Elo.
    avg_game_rating: int | None = None
    if avg_accuracy is not None:
        avg_game_rating = _skill_to_rating(avg_accuracy / 100.0)
    elif rating is not None:
        avg_game_rating = rating

    msg_parts = []
    if rating is not None:
        msg_parts.append(f"Elo {rating} ({resolved_tc})")
    if avg_accuracy is not None:
        msg_parts.append(f"Точн. {avg_accuracy:.1f}% ({len(accuracies)} парт.)")
    status_msg = ", ".join(msg_parts) if msg_parts else f"Профиль {clean_name} загружен"

    return ChessComOpponentProfile(
        username=clean_name,
        rating=rating,
        avg_accuracy=avg_accuracy,
        avg_game_rating=avg_game_rating,
        avg_best_moves=avg_best_moves,
        games_sampled=len(accuracies),
        time_class=resolved_tc,
        status_message=status_msg,
    )
