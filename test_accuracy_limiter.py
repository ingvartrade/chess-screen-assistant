from __future__ import annotations

import json
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

# Добавляем корень проекта в sys.path для запуска тестов из любой директории.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chess
import chess.engine

from accuracy_limiter import (
    AccuracyLimitConfig,
    AccuracyLimiter,
    GameScoreContext,
    MoveCandidate,
    OpponentMoveQuality,
    build_opponent_move_quality,
    compute_move_candidates_metrics,
    eval_to_win_percent,
    game_accuracy_percent,
    move_accuracy_percent,
)
from config import AppConfig, load_config, save_config
from engine_worker import (
    AnalysisResult,
    EngineState,
    EngineWorker,
    eval_to_win_percent as ew_eval_to_win_percent,
    game_accuracy_percent as ew_game_accuracy_percent,
    move_accuracy_percent as ew_move_accuracy_percent,
)
from game_review import GameReviewTracker
from i18n import TRANSLATIONS, tr


STOCKFISH_BIN = "/usr/games/stockfish"


def _make_candidate(
    uci: str,
    san: str,
    rank: int,
    side_cp: int,
    player_is_white: bool = True,
    side_mate: int | None = None,
) -> MoveCandidate:
    mv = chess.Move.from_uci(uci)
    if side_mate is not None:
        white_mate = side_mate if player_is_white else -side_mate
        white_cp = None
        score_text = f"M{white_mate}" if white_mate > 0 else f"-M{abs(white_mate)}"
    else:
        white_mate = None
        white_cp = side_cp if player_is_white else -side_cp
        pawns = white_cp / 100.0
        score_text = f"+{pawns:.2f}" if pawns > 0 else f"{pawns:.2f}"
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
        depth=14,
        side_cp=side_cp,
        side_mate=side_mate,
    )


class TestAccuracyLimiterUnit(unittest.TestCase):
    """Модульные тесты алгоритма ослабления точности с гарантией победы."""

    def setUp(self) -> None:
        # Позиция, где у белых большой перевес (+4.50): лишняя ладья и сильная структура.
        self.winning_board = chess.Board("6k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1")
        self.candidates = [
            _make_candidate("e1e8", "Re8#", 1, side_cp=1000, player_is_white=True, side_mate=1),
            _make_candidate("d4d8", "Qd8#", 2, side_cp=1000, player_is_white=True, side_mate=1),
        ]
        # Позиция с большим, но не матовым перевесом (+4.50).
        self.winning_non_mate_board = chess.Board("4r1k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1")
        self.non_mate_candidates = [
            _make_candidate("e1e8", "Rxe8+", 1, side_cp=520),
            _make_candidate("d4d7", "Qd7", 2, side_cp=470),
            _make_candidate("d4c4", "Qc4", 3, side_cp=430),
            _make_candidate("h2h3", "h3", 4, side_cp=360),
            _make_candidate("g1f1", "Kf1", 5, side_cp=260),
            _make_candidate("d4a7", "Qa7??", 6, side_cp=40),  # Опасный ход — теряет перевес
        ]

    def test_disabled_returns_engine_best(self) -> None:
        limiter = AccuracyLimiter(rng=random.Random(42))
        cfg = AccuracyLimitConfig(enabled=False, accuracy_percent=10)
        decision = limiter.select_move(
            board=self.winning_non_mate_board,
            candidates=list(self.non_mate_candidates),
            config=cfg,
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.selected.move_uci, self.non_mate_candidates[0].move_uci)
        self.assertEqual(decision.reason, "disabled")

    def test_slider_100_returns_engine_best(self) -> None:
        limiter = AccuracyLimiter(rng=random.Random(42))
        cfg = AccuracyLimitConfig(enabled=True, accuracy_percent=100)
        decision = limiter.select_move(
            board=self.winning_non_mate_board,
            candidates=list(self.non_mate_candidates),
            config=cfg,
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.selected.move_uci, self.non_mate_candidates[0].move_uci)
        self.assertEqual(decision.reason, "slider_100")

    def test_single_candidate_returns_only_move(self) -> None:
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        only = [_make_candidate("h8h7", "Kh7", 1, side_cp=-950, player_is_white=False)]
        limiter = AccuracyLimiter(rng=random.Random(42))
        decision = limiter.select_move(
            board=board,
            candidates=only,
            config=AccuracyLimitConfig(enabled=True, accuracy_percent=20),
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.selected.move_uci, "h8h7")

    def test_preserves_winning_advantage_and_weaker_than_opponent(self) -> None:
        limiter = AccuracyLimiter(rng=random.Random(123))
        cfg = AccuracyLimitConfig(enabled=True, accuracy_percent=70)
        opp = OpponentMoveQuality(
            move_uci="a7a6",
            cp_loss=15,
            win_drop=0.3,
            accuracy=97.5,
            is_best_move=False,
        )
        ctx = GameScoreContext(
            player_move_accuracies=[95.0, 92.0],
            opponent_avg_accuracy=88.0,
            opponent_estimated_elo=2000,
        )
        for _ in range(30):
            decision = limiter.select_move(
                board=self.winning_non_mate_board,
                candidates=[
                    _make_candidate(c.move_uci, c.move_san, c.rank, c.side_cp)
                    for c in self.non_mate_candidates
                ],
                config=cfg,
                opponent_last=opp,
                game_context=ctx,
            )
            self.assertTrue(decision.was_limited)
            # Никогда не выбираем опасный ход Qa7 (теряет перевес до +0.40).
            self.assertNotEqual(decision.selected.move_uci, "d4a7")
            # Выбранный ход строго слабее хода соперника (15 cp).
            self.assertGreater(decision.selected.cp_loss, opp.cp_loss)
            # Очки точности за партию строго ниже соперника (88.0%).
            self.assertIsNotNone(decision.projected_player_game_accuracy)
            self.assertLess(decision.projected_player_game_accuracy, 88.0)

    def test_forced_mate_never_drops_forced_win(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1")
        cands = [
            _make_candidate("e1e8", "Re8#", 1, side_cp=1000, side_mate=1),
            _make_candidate("d4d8", "Qd8+", 2, side_cp=1000, side_mate=3),
            _make_candidate("d4d7", "Qd7", 3, side_cp=600, side_mate=None),  # Упускает форс. мат
        ]
        limiter = AccuracyLimiter(rng=random.Random(7))
        decision = limiter.select_move(
            board=board,
            candidates=cands,
            config=AccuracyLimitConfig(enabled=True, accuracy_percent=10),
            opponent_last=OpponentMoveQuality(cp_loss=0, win_drop=0.0, accuracy=100.0, is_best_move=True),
        )
        # Должен выбрать M3 (сохраняет форсированный мат), но НЕ Qd7 (+6.00).
        self.assertEqual(decision.selected.move_uci, "d4d8")
        self.assertTrue(decision.selected.is_forced_mate_for_us)

    def test_forced_mate_unique_falls_back_to_mate_in_1(self) -> None:
        board = chess.Board("6k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1")
        cands = [
            _make_candidate("e1e8", "Re8#", 1, side_cp=1000, side_mate=1),
            _make_candidate("h2h3", "h3", 2, side_cp=500, side_mate=None),
        ]
        limiter = AccuracyLimiter(rng=random.Random(7))
        decision = limiter.select_move(
            board=board,
            candidates=cands,
            config=AccuracyLimitConfig(enabled=True, accuracy_percent=0),
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.selected.move_uci, "e1e8")

    def test_never_allows_mate_against_us(self) -> None:
        board = chess.Board("4r1k1/5ppp/8/8/3Q4/8/5PPP/4R1K1 w - - 0 1")
        cands = [
            _make_candidate("d4d7", "Qd7", 1, side_cp=400),
            _make_candidate("f2f3", "f3??", 2, side_cp=-1000, side_mate=-1),
        ]
        limiter = AccuracyLimiter(rng=random.Random(7))
        decision = limiter.select_move(
            board=board,
            candidates=cands,
            config=AccuracyLimitConfig(enabled=True, accuracy_percent=0),
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.selected.move_uci, "d4d7")

    def test_defensive_losing_position_keeps_best_move(self) -> None:
        board = chess.Board("4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1")
        cands = [
            _make_candidate("e1e8", "Rxe8+", 1, side_cp=-250),
            _make_candidate("h2h3", "h3", 2, side_cp=-280),
        ]
        limiter = AccuracyLimiter(rng=random.Random(7))
        decision = limiter.select_move(
            board=board,
            candidates=cands,
            config=AccuracyLimitConfig(enabled=True, accuracy_percent=20),
        )
        self.assertFalse(decision.was_limited)
        self.assertEqual(decision.reason, "defensive_position_best")

    def test_slider_monotonicity_statistical(self) -> None:
        """Более низкое значение ползунка приводит к более низкой средней точности ходов."""
        limiter = AccuracyLimiter(rng=random.Random(99))
        opp = OpponentMoveQuality(cp_loss=0, win_drop=0.0, accuracy=100.0, is_best_move=True)

        def _avg_acc(slider: int, trials: int = 150) -> float:
            total = 0.0
            for _ in range(trials):
                cands = [
                    _make_candidate(c.move_uci, c.move_san, c.rank, c.side_cp)
                    for c in self.non_mate_candidates
                ]
                dec = limiter.select_move(
                    board=self.winning_non_mate_board,
                    candidates=cands,
                    config=AccuracyLimitConfig(enabled=True, accuracy_percent=slider),
                    opponent_last=opp,
                    game_context=GameScoreContext(
                        player_move_accuracies=[70.0, 70.0],
                        opponent_avg_accuracy=90.0,
                    ),
                )
                total += dec.selected.move_accuracy
            return total / trials

        avg_90 = _avg_acc(90)
        avg_50 = _avg_acc(50)
        avg_10 = _avg_acc(10)
        self.assertGreater(avg_90, avg_50)
        self.assertGreater(avg_50, avg_10)

    def test_config_persistence_and_backwards_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            # Старый config.json без новых полей должен загружаться со значениями по умолчанию.
            cfg_path.write_text(
                json.dumps({"player_color": "black", "threads": 4}),
                encoding="utf-8",
            )
            loaded_old = load_config(cfg_path)
            self.assertFalse(loaded_old.accuracy_limit_enabled)
            self.assertEqual(loaded_old.accuracy_limit_percent, 80)

            # Сохранение и загрузка новых параметров + ограничение 0..100.
            custom = AppConfig(
                player_color="white",
                accuracy_limit_enabled=True,
                accuracy_limit_percent=145,
            )
            save_config(custom, cfg_path)
            loaded_new = load_config(cfg_path)
            self.assertTrue(loaded_new.accuracy_limit_enabled)
            self.assertEqual(loaded_new.accuracy_limit_percent, 100)

    def test_reexports_and_translations(self) -> None:
        self.assertIs(ew_eval_to_win_percent, eval_to_win_percent)
        self.assertIs(ew_move_accuracy_percent, move_accuracy_percent)
        self.assertIs(ew_game_accuracy_percent, game_accuracy_percent)
        required_keys = (
            "acc_limit_title",
            "acc_limit_toggle",
            "acc_limit_slider_label",
            "acc_limit_mode_off",
            "acc_limit_mode_on",
            "acc_limit_hint",
            "acc_limit_status_limited",
            "acc_limit_status_optimal",
            "acc_limit_msg_updated",
            "mini_acc_off",
            "mini_acc_on",
        )
        for lang in ("ru", "en", "pl"):
            for key in required_keys:
                self.assertIn(key, TRANSLATIONS[lang], f"Missing {key} in {lang}")
        self.assertIn("80%", tr("ru", "acc_limit_mode_on", pct=80))


@unittest.skipUnless(Path(STOCKFISH_BIN).is_file(), "Stockfish not installed in environment")
class TestStockfishIntegration(unittest.TestCase):
    """Интеграционные тесты с реальным движком Stockfish UCI."""

    def _run_worker_once(
        self,
        fen: str,
        acc_cfg: AccuracyLimitConfig,
        opp_prev_fen: str | None = None,
        opp_last_uci: str | None = None,
        game_ctx: GameScoreContext | None = None,
    ) -> AnalysisResult:
        done = threading.Event()
        results: list[AnalysisResult] = []
        states: list[EngineState] = []

        def _on_res(r: AnalysisResult) -> None:
            results.append(r)
            done.set()

        worker = EngineWorker(
            stockfish_path=STOCKFISH_BIN,
            threads=2,
            hash_mb=64,
            on_result=_on_res,
            on_state_change=states.append,
        )
        worker.start()
        try:
            # Ждём готовности движка
            deadline = time.time() + 5.0
            while not worker.is_ready and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(worker.is_ready, "Stockfish did not start in time")

            worker.request_analysis(
                fen=fen,
                movetime_ms=450,
                accuracy_config=acc_cfg,
                opponent_prev_fen=opp_prev_fen,
                opponent_last_move_uci=opp_last_uci,
                game_context=game_ctx,
            )
            self.assertTrue(done.wait(timeout=10.0), "Analysis timed out")
            return results[-1]
        finally:
            worker.stop()

    def test_engine_worker_disabled_vs_enabled(self) -> None:
        # Middlegame-позиция с явным перевесом белых после хода чёрных (6...Qxe5).
        board = chess.Board()
        for mv in (
            "e2e4", "e7e5",
            "g1f3", "b8c6",
            "f1c4", "c6d4",
            "f3e5", "d8g5",
            "c4f7", "e8e7",
            "e1g1", "g5e5",
        ):
            prev_fen = board.fen()
            board.push_uci(mv)
        opp_move = "g5e5"
        curr_fen = board.fen()

        # 1. Выключенный режим -> recommended совпадает с best, без ослабления.
        res_off = self._run_worker_once(
            curr_fen,
            AccuracyLimitConfig(enabled=False, accuracy_percent=50),
        )
        self.assertIsNone(res_off.error)
        self.assertFalse(res_off.accuracy_limited)
        self.assertEqual(res_off.recommended_move_uci, res_off.best_move_uci)

        # 2. Включённый режим -> best_move остаётся истинным ходом Stockfish (для ревью),
        #    а recommended_move выбирается из топ-N слабее лучшего хода.
        res_on = self._run_worker_once(
            curr_fen,
            AccuracyLimitConfig(enabled=True, accuracy_percent=75, random_seed=42),
            opp_prev_fen=prev_fen,
            opp_last_uci=opp_move,
            game_ctx=GameScoreContext(
                player_move_accuracies=[96.0, 95.5, 95.0],
                opponent_avg_accuracy=92.0,
            ),
        )
        self.assertIsNone(res_on.error)
        self.assertIsNotNone(res_on.best_move_uci)
        self.assertIsNotNone(res_on.recommended_move_uci)
        self.assertIn(chess.Move.from_uci(res_on.recommended_move_uci), chess.Board(curr_fen).legal_moves)
        # Должен быть заполнен предыдущий FEN соперника для GameReviewTracker
        self.assertEqual(res_on.opponent_prev_fen, prev_fen)
        self.assertIsNotNone(res_on.opponent_prev_score_cp)
        # Точность выбранного хода должна быть строго меньше 100%, а очки за партию < 92.0%
        self.assertTrue(res_on.accuracy_limited)
        self.assertNotEqual(res_on.recommended_move_uci, res_on.best_move_uci)
        self.assertIsNotNone(res_on.accuracy_projected_game_percent)
        self.assertLess(res_on.accuracy_projected_game_percent, 92.0)

    def _simulate_game(self, slider_percent: int, seed: int = 2026) -> dict[str, object]:
        """Проводит полную партию: Бот (белые, AccuracyLimiter) vs Соперник (чёрные, ~1000-1200 Elo)."""
        limiter = AccuracyLimiter(rng=random.Random(seed + slider_percent))
        opp_rng = random.Random(seed * 17 + 3)
        tracker = GameReviewTracker()

        bot_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
        opp_engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_BIN)
        try:
            board = chess.Board()
            player_is_white = True
            weaker_than_opp_safe_count = 0
            bot_turns = 0

            for ply in range(1, 180):
                if board.is_game_over():
                    break

                fen_before = board.fen()
                is_white_turn = board.turn == chess.WHITE

                if is_white_turn == player_is_white:
                    bot_turns += 1
                    infos = bot_engine.analyse(board, chess.engine.Limit(time=0.06), multipv=10)
                    if isinstance(infos, dict):
                        infos = [infos]
                    cands: list[MoveCandidate] = []
                    turn_is_white = board.turn == chess.WHITE
                    for info in infos:
                        pv = info.get("pv", [])
                        if not pv:
                            continue
                        mv = pv[0]
                        if mv not in board.legal_moves:
                            continue
                        ws = info["score"].white()
                        mate = ws.mate() if ws.is_mate() else None
                        cp = None if mate is not None else ws.score(mate_score=10000)
                        side_cp = (
                            (1000 if mate > 0 else -1000)
                            if mate is not None
                            else (cp if turn_is_white else -cp)
                        )
                        side_mate = (mate if turn_is_white else -mate) if mate is not None else None
                        st = f"M{mate}" if mate else f"{(cp or 0) / 100:+.2f}"
                        cands.append(
                            MoveCandidate(
                                move_uci=mv.uci(),
                                move_san=board.san(mv),
                                from_square=mv.from_square,
                                to_square=mv.to_square,
                                rank=len(cands) + 1,
                                score_cp=cp,
                                mate=mate,
                                score_text=st,
                                pv_san=[board.san(mv)],
                                side_cp=side_cp,
                                side_mate=side_mate,
                            )
                        )

                    opp_quality = None
                    if board.move_stack:
                        prev_b = board.copy(stack=True)
                        last_opp = prev_b.pop()
                        opp_info = bot_engine.analyse(prev_b, chess.engine.Limit(time=0.04))
                        opp_ws = opp_info["score"].white()
                        opp_m = opp_ws.mate() if opp_ws.is_mate() else None
                        opp_cp = None if opp_m is not None else opp_ws.score(mate_score=10000)
                        opp_pv = opp_info.get("pv", [])
                        opp_best_uci = opp_pv[0].uci() if opp_pv else None
                        opp_quality = build_opponent_move_quality(
                            opponent_prev_board=prev_b,
                            opponent_move_uci=last_opp.uci(),
                            prev_best_uci=opp_best_uci,
                            prev_best_san=None,
                            prev_score_cp=opp_cp,
                            prev_mate=opp_m,
                            prev_score_text="0.00",
                            current_best_white_cp=cands[0].score_cp,
                            current_best_white_mate=cands[0].mate,
                        )
                        if opp_best_uci:
                            tracker.record_eval(
                                fen=prev_b.fen(),
                                score_cp=opp_cp,
                                mate=opp_m,
                                score_text="0.00",
                                best_uci=opp_best_uci,
                            )

                    tracker.record_eval(
                        fen=fen_before,
                        score_cp=cands[0].score_cp,
                        mate=cands[0].mate,
                        score_text=cands[0].score_text,
                        best_uci=cands[0].move_uci,
                    )

                    opp_sum = tracker.get_side_summary(not player_is_white)
                    ctx = GameScoreContext(
                        player_move_accuracies=tracker.get_side_move_accuracies(player_is_white),
                        opponent_avg_accuracy=opp_sum.accuracy,
                        opponent_estimated_elo=opp_sum.estimated_elo,
                    )
                    decision = limiter.select_move(
                        board=board,
                        candidates=cands,
                        config=AccuracyLimitConfig(enabled=True, accuracy_percent=slider_percent),
                        opponent_last=opp_quality,
                        game_context=ctx,
                    )
                    if (
                        decision.was_limited
                        and decision.selected.cp_loss > 0
                        and decision.selected.side_cp >= 150
                    ):
                        weaker_than_opp_safe_count += 1

                    chosen = chess.Move.from_uci(decision.selected.move_uci)
                    chosen_san = board.san(chosen)
                    self.assertIn(chosen, chess.Board(fen_before).legal_moves)
                    board.push(chosen)
                    fen_after = board.fen()

                    if not board.is_game_over():
                        after_info = bot_engine.analyse(board, chess.engine.Limit(time=0.04))
                        aws = after_info["score"].white()
                        am = aws.mate() if aws.is_mate() else None
                        acp = None if am is not None else aws.score(mate_score=10000)
                        tracker.record_eval(fen_after, acp, am, "0.00")

                    tracker.record_move(
                        fen_before=fen_before,
                        fen_after=fen_after,
                        move_uci=chosen.uci(),
                        move_san=chosen_san,
                        is_white=True,
                        ply=ply,
                    )
                else:
                    # Имитация соперника ~1000-1150 Elo (обычный клубный/любительский уровень):
                    # выбирает среди разумных ходов в пределах 170 cp от лучшего (глубина 3).
                    opp_infos = opp_engine.analyse(board, chess.engine.Limit(depth=3), multipv=8)
                    if isinstance(opp_infos, dict):
                        opp_infos = [opp_infos]
                    legal_opp: list[chess.Move] = []
                    best_opp_cp: int | None = None
                    for info in opp_infos:
                        pv = info.get("pv", [])
                        if not pv or pv[0] not in board.legal_moves:
                            continue
                        cp = info["score"].pov(chess.BLACK).score(mate_score=10000)
                        if best_opp_cp is None:
                            best_opp_cp = cp
                        if cp >= best_opp_cp - 170:
                            legal_opp.append(pv[0])
                    if not legal_opp:
                        break
                    opp_move = opp_rng.choice(legal_opp)
                    opp_san = board.san(opp_move)

                    best_opp_info = bot_engine.analyse(
                        chess.Board(fen_before), chess.engine.Limit(time=0.04)
                    )
                    b_ws = best_opp_info["score"].white()
                    b_m = b_ws.mate() if b_ws.is_mate() else None
                    b_cp = None if b_m is not None else b_ws.score(mate_score=10000)
                    b_uci = best_opp_info["pv"][0].uci()
                    tracker.record_eval(fen_before, b_cp, b_m, "0.00", best_uci=b_uci)

                    board.push(opp_move)
                    fen_after = board.fen()
                    if not board.is_game_over():
                        a_info = bot_engine.analyse(board, chess.engine.Limit(time=0.04))
                        a_ws = a_info["score"].white()
                        a_m = a_ws.mate() if a_ws.is_mate() else None
                        a_cp = None if a_m is not None else a_ws.score(mate_score=10000)
                        tracker.record_eval(fen_after, a_cp, a_m, "0.00")

                    tracker.record_move(
                        fen_before=fen_before,
                        fen_after=fen_after,
                        move_uci=opp_move.uci(),
                        move_san=opp_san,
                        is_white=False,
                        ply=ply,
                    )

            you_sum = tracker.get_side_summary(True)
            opp_sum = tracker.get_side_summary(False)
            outcome = board.outcome()
            final_info = bot_engine.analyse(board, chess.engine.Limit(time=0.06)) if not board.is_game_over() else None
            if final_info is not None:
                fws = final_info["score"].white()
                final_cp = 1000 if (fws.mate() and fws.mate() > 0) else (-1000 if fws.mate() else fws.score(mate_score=10000))
            else:
                final_cp = 1000 if (outcome and outcome.winner is chess.WHITE) else -1000

            return {
                "plies": len(board.move_stack),
                "you_acc": you_sum.accuracy,
                "opp_acc": opp_sum.accuracy,
                "you_elo": you_sum.estimated_elo,
                "opp_elo": opp_sum.estimated_elo,
                "final_cp": final_cp,
                "game_over": board.is_game_over(),
                "outcome": outcome.result() if outcome else "*",
                "winner": outcome.winner if outcome else None,
                "weaker_safe_moves": weaker_than_opp_safe_count,
                "bot_turns": bot_turns,
            }
        finally:
            bot_engine.quit()
            opp_engine.quit()

    def test_full_game_simulation_with_review_tracker(self) -> None:
        """Симуляция полной партии (slider=75% и slider=40%) против соперника ~1100 Elo."""
        results: dict[int, dict[str, object]] = {}
        for slider in (75, 40):
            stats = self._simulate_game(slider_percent=slider, seed=2026)
            results[slider] = stats
            print(
                f"\n[SIM GAME slider={slider}%] plies={stats['plies']} "
                f"result={stats['outcome']} you_acc={stats['you_acc']:.1f}% "
                f"opp_acc={stats['opp_acc']:.1f}% you_elo={stats['you_elo']} "
                f"opp_elo={stats['opp_elo']} final_cp={stats['final_cp']} "
                f"weaker_safe_moves={stats['weaker_safe_moves']}"
            )
            self.assertIsNotNone(stats["you_acc"])
            self.assertIsNotNone(stats["opp_acc"])
            # 1. Гарантия победы (мат 1-0 или решающий выигрышный перевес >= +4.00).
            self.assertTrue(
                stats["winner"] == chess.WHITE or int(stats["final_cp"]) >= 400,
                f"Expected decisive win/advantage, got winner={stats['winner']}, final_cp={stats['final_cp']}",
            )
            # 2. Количество очков точности и рейтинг игрока за партию строго ниже соперника.
            self.assertLess(stats["you_acc"], stats["opp_acc"])
            self.assertLessEqual(stats["you_elo"], stats["opp_elo"])
            # 3. Были реальные ослабленные ходы с сохранением выигрышного преимущества.
            self.assertGreater(stats["weaker_safe_moves"], 0)

        # При более низком значении ползунка средняя точность ходов игрока не выше.
        self.assertLessEqual(results[40]["you_acc"], results[75]["you_acc"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
