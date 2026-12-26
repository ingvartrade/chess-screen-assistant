from __future__ import annotations

import io
import json
import random
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

# Добавляем корень проекта в sys.path для запуска тестов из любой директории.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess

from accuracy_limiter import MoveCandidate, compute_move_candidates_metrics
from chess_com_masker import (
    ACCURACY_GAP_CHOICES,
    ChessComMasker,
    ChessComMaskerSettings,
    MoveContribution,
    SideGameStats,
    classify_chess_com_move,
    compute_chess_com_game_rating,
    compute_target_accuracy,
    estimate_position_complexity,
    fetch_chess_com_opponent_stats,
    get_chess_com_safe_move,
    parse_chess_com_pgn_accuracy,
)
from config import AppConfig, load_config, save_config
from engine_worker import EngineState, EngineWorker
from game_review import GameReviewTracker
from i18n import TRANSLATIONS, tr


def _cand(
    uci: str,
    san: str,
    rank: int,
    side_cp: int,
    player_is_white: bool = True,
    side_mate: int | None = None,
    depth: int = 18,
) -> MoveCandidate:
    """Вспомогательный конструктор MoveCandidate для модульных тестов."""
    mv = chess.Move.from_uci(uci)
    if side_mate is not None:
        white_mate = side_mate if player_is_white else -side_mate
        white_cp = None
        score_text = f"M{white_mate}" if white_mate > 0 else f"-M{abs(white_mate)}"
    else:
        white_mate = None
        white_cp = side_cp if player_is_white else -side_cp
        score_text = f"{white_cp / 100.0:+.2f}"
    return MoveCandidate(
        move_uci=uci,
        move_san=san,
        from_square=mv.from_square,
        to_square=mv.to_square,
        rank=rank,
        score_cp=white_cp,
        mate=white_mate,
        score_text=score_text,
        pv_san=[san],
        depth=depth,
        side_cp=side_cp,
        side_mate=side_mate,
    )


class TestChessComMaskerCore(unittest.TestCase):
    """Модульные тесты адаптивной маскировки под алгоритмы Chess.com."""

    def setUp(self) -> None:
        # Позиция с большим выбором ходов у белых (материальный перевес +2.60).
        self.middlegame_board = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7")
        self.base_candidates = [
            _cand("c1g5", "Bg5", 1, side_cp=260),
            _cand("h2h3", "h3", 2, side_cp=245),
            _cand("c3a4", "Na4", 3, side_cp=225),
            _cand("c4b3", "Bb3", 4, side_cp=200),
            _cand("a2a3", "a3", 5, side_cp=170),
            _cand("f1e1", "Re1", 6, side_cp=140),
            _cand("c1e3", "Be3", 7, side_cp=110),
            _cand("d1e2", "Qe2", 8, side_cp=85),
        ]

    def test_accuracy_gap_formula_and_choices(self) -> None:
        """Проверяет формулу Target Accuracy = Opponent Accuracy + Gap (+2%, +5%, +10%)."""
        self.assertEqual(ACCURACY_GAP_CHOICES, (2, 5, 10))
        # Пример из ТЗ: соперник 48%, выбрано +5% -> цель ~53%.
        self.assertEqual(compute_target_accuracy(48.0, 5), 53.0)
        self.assertEqual(compute_target_accuracy(48.0, 2), 50.0)
        self.assertEqual(compute_target_accuracy(48.0, 10), 58.0)
        # Недопустимое значение (например, 7) аккуратно привязывается к ближайшему варианту (5 или 10).
        cfg = ChessComMaskerSettings(enabled=True, accuracy_gap=6)
        self.assertEqual(cfg.normalized_gap(), 5)

    def test_rating_offset_is_between_5_and_15(self) -> None:
        """Проверяет формулу Target Game Rating = Opponent Game Rating + random(5..15)."""
        masker = ChessComMasker(rng=random.Random(101))
        cfg = ChessComMaskerSettings(enabled=True)
        opp = SideGameStats(game_rating=100, accuracy=48.0)
        plr = SideGameStats(game_rating=100, accuracy=48.0)

        seen_offsets: set[int] = set()
        for _ in range(40):
            masker.reset_game()
            cur, target, br_used, br_max = masker.compute_status_summary(opp, plr, cfg)
            offset = target - 100
            self.assertGreaterEqual(offset, 5)
            self.assertLessEqual(offset, 15)
            self.assertEqual(cur, 100)
            self.assertEqual(br_used, 0)
            self.assertEqual(br_max, 1)
            seen_offsets.add(offset)
        # За 40 сбросов должно выпасть несколько разных значений из диапазона 5..15.
        self.assertGreaterEqual(len(seen_offsets), 4)

    def test_game_rating_balancer_cools_down_via_top5(self) -> None:
        """При превышении Target Game Rating бот остужает рейтинг ходом из топ-5."""
        masker = ChessComMasker(rng=random.Random(42))
        cfg = ChessComMaskerSettings(
            enabled=True,
            accuracy_gap=5,
            rating_offset_min=10,
            rating_offset_max=10,
            random_seed=42,
        )
        opp = SideGameStats(accuracy=50.0, game_rating=100, best_moves=2, total_moves=8)
        # Текущий рейтинг игрока 165 > Target 110.
        plr = SideGameStats(
            accuracy=65.0,
            game_rating=165,
            best_moves=3,
            total_moves=8,
            move_contributions=[
                MoveContribution(move_accuracy=100.0, cp_loss=0, complexity=1.0, move_number=i)
                for i in range(1, 9)
            ],
        )
        cands = [_cand(c.move_uci, c.move_san, c.rank, c.side_cp) for c in self.base_candidates]
        decision = masker.select_move(self.middlegame_board, cands, opp, plr, cfg)

        self.assertTrue(decision.was_masked)
        self.assertIn(decision.reason, ("rating_cooling_top5", "rating_cooling_deep"))
        self.assertNotEqual(decision.selected.move_uci, cands[0].move_uci)
        self.assertEqual(decision.target_game_rating, 110)
        self.assertLess(decision.projected_game_rating, decision.current_game_rating)
        # Не выбрасываем выигранную позицию в зевок.
        self.assertGreaterEqual(decision.selected.side_cp, 0)

    def test_brilliant_detection_and_strict_cap(self) -> None:
        """Проверяет детектор Brilliant (!!) и строгий лимит 0-1 за всю партию."""
        # Классическая позиция-жертва слона Bxf7+ (слон за пешку под шахом, разрыв с #2 >= 150 cp).
        sac_board = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        # В этом тесте проверяем: 1) когда #1 жертва даёт +2.30, а #2 даёт +0.40 (разрыв 190 cp >= 120 cp) -> Brilliant!
        # 2) при исчерпанном лимите (1/1) даже Brilliant #1 заменяется на не-Brilliant ход из кандидатов,
        #    не упуская равенство/перевес; а если рядом есть Great/Excellent — выбирается именно он!
        sac_cands = [
            _cand("c4f7", "Bxf7+", 1, side_cp=230),   # Жертва слона (330) за пешку (100) под шахом королю!
            _cand("d2d3", "d3", 2, side_cp=40),       # Разрыв 190 cp -> #1 классифицируется как Brilliant!
            _cand("b1c3", "Nc3", 3, side_cp=30),
            _cand("e1g1", "O-O", 4, side_cp=25),
        ]
        compute_move_candidates_metrics(sac_cands, player_is_white=True)
        cls_first = classify_chess_com_move(sac_board, sac_cands[0], sac_cands, True)
        self.assertEqual(cls_first, "brilliant")

        # Если в пуле есть ход Excellent (например, #1 — Brilliant-жертва с матом в 2,
        # а #2 — спокойный форсированный мат в 4, классифицируемый как Excellent),
        # при исчерпании лимита выбирается именно Excellent!
        sac_board2 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        sac_with_excellent = [
            MoveCandidate(
                move_uci="c4f7",
                move_san="Bxf7+",
                from_square="c4",
                to_square="f7",
                rank=1,
                score_cp=None,
                mate=2,
                score_text="+M2",
                side_cp=10000,
                side_mate=2,
                is_forced_mate_for_us=True,
            ),
            MoveCandidate(
                move_uci="d2d3",
                move_san="d3",
                from_square="d2",
                to_square="d3",
                rank=2,
                score_cp=None,
                mate=4,
                score_text="+M4",
                side_cp=5000,
                side_mate=4,
                is_forced_mate_for_us=True,
            ),
            _cand("b1c3", "Nc3", 3, side_cp=450),
        ]
        compute_move_candidates_metrics(sac_with_excellent, player_is_white=True)
        self.assertEqual(classify_chess_com_move(sac_board2, sac_with_excellent[0], sac_with_excellent, True), "brilliant")
        self.assertEqual(classify_chess_com_move(sac_board2, sac_with_excellent[1], sac_with_excellent, True), "excellent")

        # Обычный равноценный размен (Nxe5 за коня, защищённый d6) НЕ является Brilliant.
        trade_board = chess.Board("r1bqkbnr/ppp2ppp/2np4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
        trade_board.set_piece_at(chess.E5, chess.Piece(chess.KNIGHT, chess.BLACK))
        trade_board.set_piece_at(chess.D6, chess.Piece(chess.PAWN, chess.BLACK))
        trade_cands = [
            _cand("f3e5", "Nxe5", 1, side_cp=180),
            _cand("d2d4", "d4", 2, side_cp=20),
        ]
        compute_move_candidates_metrics(trade_cands, player_is_white=True)
        self.assertNotEqual(classify_chess_com_move(trade_board, trade_cands[0], trade_cands, True), "brilliant")

        # Когда лимит Brilliant (1/1) уже исчерпан -> Brilliant #1 заменяется на Excellent!
        masker = ChessComMasker(rng=random.Random(7))
        cfg = ChessComMaskerSettings(enabled=True, max_brilliant_moves=1)
        opp = SideGameStats(accuracy=60.0, game_rating=1150, best_moves=2, total_moves=10)
        plr = SideGameStats(
            accuracy=65.0,
            game_rating=1100,
            best_moves=3,
            brilliant_moves=1,
            total_moves=10,
            move_contributions=[
                MoveContribution(move_accuracy=70.0, cp_loss=35, complexity=1.0, move_number=i)
                for i in range(1, 11)
            ],
        )
        decision = masker.select_move(sac_board2, [c for c in sac_with_excellent], opp, plr, cfg)
        self.assertTrue(decision.was_masked)
        self.assertEqual(decision.original_classification, "brilliant")
        self.assertEqual(decision.reason, "brilliant_limit_replaced")
        self.assertNotEqual(decision.selected.move_uci, "c4f7")
        self.assertIn(decision.move_classification, ("great", "excellent"))

        # Даже когда #2 даёт только +0.40 (разрыв 190 cp), лимит Brilliant всё равно срабатывает
        # и скрывает Brilliant #1 в пользу не-Brilliant хода без потери равенства!
        dec_wide_gap = masker.select_move(sac_board, [c for c in sac_cands], opp, plr, cfg)
        self.assertTrue(dec_wide_gap.was_masked)
        self.assertEqual(dec_wide_gap.reason, "brilliant_limit_replaced")
        self.assertNotEqual(dec_wide_gap.selected.move_uci, "c4f7")
        self.assertNotEqual(dec_wide_gap.move_classification, "brilliant")

        # При max_brilliant_moves=0 даже первый Brilliant должен быть скрыт.
        plr_zero = SideGameStats(
            accuracy=65.0,
            game_rating=1100,
            best_moves=3,
            brilliant_moves=0,
            total_moves=10,
            move_contributions=plr.move_contributions,
        )
        cfg_zero = ChessComMaskerSettings(enabled=True, max_brilliant_moves=0)
        dec_zero = masker.select_move(sac_board2, [c for c in sac_with_excellent], opp, plr_zero, cfg_zero)
        self.assertEqual(dec_zero.reason, "brilliant_limit_replaced")
        self.assertNotEqual(dec_zero.selected.move_uci, "c4f7")

    def test_best_moves_parity_replaces_excess_best_with_excellent(self) -> None:
        """Когда Best-ходов игрока уже на +2 больше соперника, бот выбирает Excellent вместо Best."""
        masker = ChessComMasker(rng=random.Random(11))
        cfg = ChessComMaskerSettings(
            enabled=True,
            accuracy_gap=5,
            best_move_margin=2,
            allow_inaccuracies=False,
        )
        opp = SideGameStats(accuracy=75.0, game_rating=1500, best_moves=2, total_moves=8)
        # Игрок уже имеет 4 Best-хода (= 2 + 2) и рейтинг чуть ниже цели.
        plr = SideGameStats(
            accuracy=74.0,
            game_rating=1420,
            best_moves=4,
            total_moves=8,
            move_contributions=[
                MoveContribution(move_accuracy=92.0, cp_loss=12, complexity=1.0, move_number=i)
                for i in range(1, 9)
            ],
        )
        # Позиция, где все топ-4 хода очень близки (потеря 10-35 cp -> Excellent / Good).
        cands = [
            _cand("c1g5", "Bg5", 1, side_cp=60),
            _cand("h2h3", "h3", 2, side_cp=48),
            _cand("c4b3", "Bb3", 3, side_cp=38),
            _cand("a2a3", "a3", 4, side_cp=28),
        ]
        compute_move_candidates_metrics(cands, player_is_white=True)
        self.assertEqual(classify_chess_com_move(self.middlegame_board, cands[0], cands, True), "best")

        decision = masker.select_move(self.middlegame_board, cands, opp, plr, cfg)
        self.assertTrue(decision.was_masked)
        self.assertEqual(decision.reason, "best_parity_excellent")
        self.assertNotEqual(decision.selected.move_uci, "c1g5")
        self.assertIn(decision.move_classification, ("excellent", "great", "good"))

    def test_anti_sterile_inaccuracy_injected_safely(self) -> None:
        """В спокойной позиции при стерильном 0 неточностей бот иногда предлагает лёгкую Inaccuracy."""
        masker = ChessComMasker(rng=random.Random(1))
        cfg = ChessComMaskerSettings(
            enabled=True,
            accuracy_gap=5,
            rating_offset_min=15,
            rating_offset_max=15,
            allow_inaccuracies=True,
            inaccuracy_probability=1.0,  # детерминированно проверяем срабатывание механизма
            random_seed=1,
        )
        opp = SideGameStats(
            accuracy=68.0,
            game_rating=1300,
            best_moves=2,
            inaccuracies=2,
            total_moves=8,
        )
        plr = SideGameStats(
            accuracy=73.0,
            game_rating=1290,
            best_moves=3,
            inaccuracies=0,
            mistakes=0,
            total_moves=8,
            move_contributions=[
                MoveContribution(move_accuracy=90.0, cp_loss=10, complexity=1.0, move_number=i)
                for i in range(1, 9)
            ],
        )
        # Кандидаты в спокойной позиции (+0.80), включая безопасную лёгкую неточность (~110 cp, win_drop ~6.7%).
        board = chess.Board("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 9")
        cands = [
            _cand("c1e3", "Be3", 1, side_cp=80),
            _cand("h2h3", "h3", 2, side_cp=72),
            _cand("c3a4", "Na4", 3, side_cp=62),
            _cand("c4b3", "Bb3", 4, side_cp=50),
            _cand("a2a3", "a3", 5, side_cp=-30),  # потеря 110 cp -> win_drop ~6.7% -> безопасная Inaccuracy!
            _cand("c1d2", "Bd2", 6, side_cp=-35),
        ]
        decision = masker.select_move(board, cands, opp, plr, cfg)
        self.assertEqual(decision.reason, "anti_sterile_inaccuracy")
        self.assertEqual(decision.move_classification, "inaccuracy")
        self.assertGreaterEqual(decision.selected.side_cp, -35)

    def test_position_complexity_weighting(self) -> None:
        """Единственный ход имеет низкую сложность, а критический тактический — высокую."""
        # 1. Единственный легальный ход (король под шахом с единственным отходом).
        forced_board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        forced_cands = [_cand("h8h7", "Kh7", 1, side_cp=-900, player_is_white=False)]
        self.assertLessEqual(estimate_position_complexity(forced_board, forced_cands), 0.65)

        # 2. Критический ход с большим разрывом (+220 cp) в напряжённой равной позиции.
        sharp_cands = [
            _cand("c1g5", "Bg5", 1, side_cp=120),
            _cand("a2a3", "a3", 2, side_cp=-110),
        ]
        self.assertGreaterEqual(estimate_position_complexity(self.middlegame_board, sharp_cands), 1.25)

        # 3. Равноценный спокойный выбор в дебюте (разрыв 10 cp).
        quiet_cands = [
            _cand("c1g5", "Bg5", 1, side_cp=20),
            _cand("h2h3", "h3", 2, side_cp=12),
        ]
        self.assertLessEqual(estimate_position_complexity(self.middlegame_board, quiet_cands), 0.95)

    def test_functional_wrapper_accepts_dicts(self) -> None:
        """Функция get_chess_com_safe_move поддерживает передачу словарей (как в примере ТЗ)."""
        cands = [_cand(c.move_uci, c.move_san, c.rank, c.side_cp) for c in self.base_candidates]
        decision = get_chess_com_safe_move(
            board=self.middlegame_board,
            top_moves=cands,
            opponent_stats={"accuracy": 48.0, "rating": 100, "best_moves": 2},
            player_stats={"accuracy": 62.0, "game_rating": 150, "best_moves": 3, "brilliant_moves": 0},
            user_settings={"enabled": True, "accuracy_gap": 5, "max_brilliant_moves": 1},
        )
        self.assertEqual(decision.target_accuracy, 53.0)
        self.assertTrue(105 <= decision.target_game_rating <= 115)
        self.assertTrue(decision.was_masked)

    def test_full_24_move_masked_game_metrics(self) -> None:
        """Симуляция 24 ходов (48 полуходов) под Chess.com: проверка всех ограничений вместе."""
        masker = ChessComMasker(rng=random.Random(2026))
        cfg = ChessComMaskerSettings(
            enabled=True,
            accuracy_gap=5,
            max_brilliant_moves=1,
            rating_offset_min=5,
            rating_offset_max=15,
            random_seed=2026,
        )
        tracker = GameReviewTracker()
        board = chess.Board()
        # Имитируем соперника с точностью ~48% и Game Rating ~750.
        opp_target_profile = SideGameStats(accuracy=48.0, game_rating=750, best_moves=4, total_moves=24)

        rng = random.Random(2026)
        for ply in range(1, 49):
            if board.is_game_over():
                break
            fen_before = board.fen()
            is_white = board.turn == chess.WHITE

            # Строим синтетический набор из 10 легальных кандидатов (ранжированных по оценке).
            legal_moves = list(board.legal_moves)
            rng.shuffle(legal_moves[: min(10, len(legal_moves))])
            cands: list[MoveCandidate] = []
            for idx, mv in enumerate(legal_moves[:10], start=1):
                # #1 ход имеет 0 потери, #2..#10 постепенно слабее (реалистичный разброс MultiPV).
                drops = (0, 28, 60, 95, 135, 175, 215, 255, 295, 340)
                base_cp = 180 if is_white else -180
                side_cp = max(-300, base_cp - drops[idx - 1])
                cands.append(
                    _cand(
                        mv.uci(),
                        board.san(mv),
                        rank=idx,
                        side_cp=side_cp,
                        player_is_white=is_white,
                    )
                )

            plr_stats = tracker.get_side_stats(
                is_white,
                prior_rating=opp_target_profile.game_rating if tracker.get_side_summary(is_white).total_moves <= 2 else None,
            )
            decision = masker.select_move(board, cands, opp_target_profile, plr_stats, cfg)
            chosen = chess.Move.from_uci(decision.selected.move_uci)
            self.assertIn(chosen, board.legal_moves)

            tracker.record_eval(
                fen=fen_before,
                score_cp=cands[0].score_cp,
                mate=None,
                score_text=cands[0].score_text,
                best_uci=cands[0].move_uci,
                best_san=cands[0].move_san,
                complexity=estimate_position_complexity(board, cands),
            )
            board.push(chosen)
            tracker.record_eval(
                fen=board.fen(),
                score_cp=decision.selected.score_cp,
                mate=None,
                score_text=decision.selected.score_text,
            )
            tracker.record_move(
                fen_before=fen_before,
                fen_after=board.fen(),
                move_uci=chosen.uci(),
                move_san=decision.selected.move_san,
                is_white=is_white,
                ply=ply,
            )

        you_sum = tracker.get_side_summary(True)
        self.assertIsNotNone(you_sum.accuracy)
        self.assertIsNotNone(you_sum.game_rating)
        # 1. Лимит Brilliant <= 1 строго соблюдён.
        self.assertLessEqual(you_sum.brilliant_count, 1)
        # 2. Точность игрока приближена к целевой (~53%), а не стерильным 95-100%.
        self.assertGreaterEqual(you_sum.accuracy, 35.0)
        self.assertLessEqual(you_sum.accuracy, 72.0)
        # 3. Game Rating игрока значительно ближе к сопернику (750), чем 2500+.
        self.assertIsNotNone(you_sum.game_rating)
        self.assertLess(you_sum.game_rating, 1300)
        # 4. Есть естественные неточности (статистика не стерильная).
        self.assertGreaterEqual(you_sum.counts["inaccuracy"], 1)

    def test_chess_com_pgn_accuracy_and_pubapi_mock(self) -> None:
        """Проверяет парсинг Chess.com PGN accuracy и безопасную загрузку из PubAPI."""
        sample_pgn = """
        [Event "Live Chess"]
        [White "MagnusCarlsen"]
        [Black "Hikaru"]
        [WhiteAccuracy "78.4"]
        [BlackAccuracy "64.2"]
        1. e4 e5 2. Nf3 Nc6 *
        """
        self.assertAlmostEqual(parse_chess_com_pgn_accuracy(sample_pgn, "Hikaru"), 64.2)
        self.assertAlmostEqual(parse_chess_com_pgn_accuracy(sample_pgn, "magnuscarlsen"), 78.4)

        def _fake_get_json(url: str, timeout: float = 5.0) -> object:
            if "unknown_player_xyz" in url:
                raise urllib.error.HTTPError(url, 404, "Not Found", io.BytesIO(), None)
            if url.endswith("/stats"):
                return {
                    "chess_rapid": {"last": {"rating": 1245}},
                    "chess_blitz": {"last": {"rating": 1180}},
                }
            if url.endswith("/games/archives"):
                return {"archives": ["https://api.chess.com/pub/player/testuser/games/2026/12"]}
            if url.endswith("/games/2026/12"):
                return {
                    "games": [
                        {
                            "time_class": "rapid",
                            "white": {"username": "testuser"},
                            "black": {"username": "other"},
                            "accuracies": {"white": 46.0, "black": 51.0},
                        },
                        {
                            "time_class": "rapid",
                            "white": {"username": "another"},
                            "black": {"username": "testuser"},
                            "accuracies": {"white": 55.0, "black": 50.0},
                        },
                    ]
                }
            raise urllib.error.HTTPError(url, 404, "Not Found", io.BytesIO(), None)

        with mock.patch("chess_com_masker._chess_com_get_json", side_effect=_fake_get_json):
            profile = fetch_chess_com_opponent_stats("TestUser", time_class="rapid")
            self.assertEqual(profile.username, "testuser")
            self.assertEqual(profile.rating, 1245)
            self.assertAlmostEqual(profile.avg_accuracy, 48.0)
            self.assertEqual(profile.games_sampled, 2)
            self.assertIsNotNone(profile.avg_game_rating)

            missing = fetch_chess_com_opponent_stats("unknown_player_xyz")
            self.assertIn("не найден", missing.status_message)

    def test_config_persistence_and_i18n_keys(self) -> None:
        """Проверяет сохранение/загрузку новых полей config.json и переводы ru/en/pl."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            # Старый config.json без новых полей должен загружаться без ошибок.
            cfg_path.write_text(json.dumps({"player_color": "white", "threads": 2}), encoding="utf-8")
            loaded = load_config(cfg_path)
            self.assertFalse(loaded.masker_enabled)
            self.assertEqual(loaded.masker_accuracy_gap, 5)
            self.assertEqual(loaded.masker_max_brilliant, 1)
            self.assertTrue(loaded.masker_overlay_visible)
            self.assertIsNone(loaded.opponent_manual_accuracy)

            # Сохранение и нормализация новых полей.
            custom = AppConfig(
                masker_enabled=True,
                masker_accuracy_gap=10,
                masker_max_brilliant=5,  # ограничится до 1
                masker_overlay_visible=True,
                masker_overlay_x=200,
                masker_overlay_y=120,
                opponent_username="hikaru",
                opponent_manual_accuracy=48.5,
                opponent_manual_rating=1100,
                opponent_manual_best_moves=3,
            )
            save_config(custom, cfg_path)
            reloaded = load_config(cfg_path)
            self.assertTrue(reloaded.masker_enabled)
            self.assertEqual(reloaded.masker_accuracy_gap, 10)
            self.assertEqual(reloaded.masker_max_brilliant, 1)
            self.assertEqual(reloaded.masker_overlay_x, 200)
            self.assertEqual(reloaded.opponent_username, "hikaru")
            self.assertAlmostEqual(reloaded.opponent_manual_accuracy or 0.0, 48.5)
            self.assertEqual(reloaded.opponent_manual_rating, 1100)
            self.assertEqual(reloaded.opponent_manual_best_moves, 3)

        required_keys = (
            "masker_title",
            "masker_toggle_on",
            "masker_toggle_off",
            "masker_details_expand",
            "masker_details_collapse",
            "masker_gap_prompt",
            "masker_status_rating",
            "masker_status_brilliant",
            "masker_status_best",
            "masker_opp_btn_auto",
            "masker_btn_overlay_show",
            "masker_dlg_title",
            "cls_brilliant",
            "cls_great",
            "cls_best",
            "cls_excellent",
            "cls_inaccuracy",
        )
        for lang in ("ru", "en", "pl"):
            for key in required_keys:
                self.assertIn(key, TRANSLATIONS[lang], f"Missing {key} in {lang}")
        self.assertEqual(tr("ru", "masker_status_brilliant", used=0, max=1), "Brilliant: 0/1")
        self.assertEqual(tr("ru", "masker_status_rating", cur=105, target=110), "Rating: 105 (Цель: 110)")

    def test_engine_worker_routes_to_masker_when_enabled(self) -> None:
        """Проверяет интеграцию ChessComMasker внутрь EngineWorker через имитацию UCI-движка."""
        done = threading.Event()
        results = []

        def _on_res(res) -> None:
            results.append(res)
            done.set()

        worker = EngineWorker(
            stockfish_path="fake_stockfish",
            threads=1,
            hash_mb=32,
            on_result=_on_res,
            on_state_change=lambda _st: None,
            chess_com_masker=ChessComMasker(rng=random.Random(9)),
        )
        # Подставляем тестовую доску-кандидатов вместо запуска реального бинарника Stockfish.
        sample_infos = [
            {
                "pv": [chess.Move.from_uci("c1g5")],
                "score": chess.engine.PovScore(chess.engine.Cp(260), chess.WHITE),
                "depth": 18,
            },
            {
                "pv": [chess.Move.from_uci("h2h3")],
                "score": chess.engine.PovScore(chess.engine.Cp(245), chess.WHITE),
                "depth": 18,
            },
            {
                "pv": [chess.Move.from_uci("c3a4")],
                "score": chess.engine.PovScore(chess.engine.Cp(215), chess.WHITE),
                "depth": 18,
            },
            {
                "pv": [chess.Move.from_uci("c4b3")],
                "score": chess.engine.PovScore(chess.engine.Cp(185), chess.WHITE),
                "depth": 18,
            },
            {
                "pv": [chess.Move.from_uci("a2a3")],
                "score": chess.engine.PovScore(chess.engine.Cp(145), chess.WHITE),
                "depth": 18,
            },
            {
                "pv": [chess.Move.from_uci("f1e1")],
                "score": chess.engine.PovScore(chess.engine.Cp(95), chess.WHITE),
                "depth": 18,
            },
        ]

        class _FakeEngine:
            def analyse(self, board, limit, multipv=None):
                return sample_infos if multipv else sample_infos[0]

        worker._engine = _FakeEngine()  # type: ignore[assignment]
        worker._ready = True

        board = self.middlegame_board
        worker._run_analysis(
            type(
                "_Req",
                (),
                {
                    "fen": board.fen(),
                    "movetime_ms": 350,
                    "eval_only": False,
                    "accuracy_config": None,
                    "opponent_prev_fen": None,
                    "opponent_last_move_uci": None,
                    "game_context": None,
                    "masker_settings": ChessComMaskerSettings(
                        enabled=True,
                        accuracy_gap=5,
                        random_seed=9,
                    ),
                    "opponent_stats": SideGameStats(accuracy=48.0, game_rating=100, best_moves=2, total_moves=8),
                    "player_stats": SideGameStats(accuracy=62.0, game_rating=155, best_moves=3, total_moves=8),
                },
            )()
        )

        self.assertTrue(done.wait(timeout=2.0))
        self.assertEqual(len(results), 1)
        res = results[0]
        # Истинный лучший ход движка сохранён для GameReviewTracker.
        self.assertEqual(res.best_move_uci, "c1g5")
        # Рекомендованный ход маскирован (не #1, из топ-5) для остужения Game Rating.
        self.assertIn(res.recommended_move_uci, ("h2h3", "c3a4", "c4b3", "a2a3"))
        self.assertTrue(res.masker_applied)
        self.assertIn(res.masker_reason, ("rating_cooling_top5", "rating_cooling_deep"))
        self.assertEqual(res.masker_target_accuracy, 53.0)
        self.assertTrue(105 <= (res.masker_target_rating or 0) <= 115)
        self.assertIsNotNone(res.position_complexity)


if __name__ == "__main__":
    unittest.main(verbosity=2)
