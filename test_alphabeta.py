"""Compare alpha-beta against the unchanged Minimax baseline."""

import unittest

from connect_four import (
    MAX, MIN, MOVE_ORDER,
    apply_move, copy_board, create_board, legal_moves,
)
from heuristics import heuristic_one, heuristic_two
from search import (
    WIN_SCORE, alpha_beta, minimax, neutral_evaluation,
)


def play_moves(columns):
    """Create a board through alternating legal drops."""
    board = create_board()

    for turn, column in enumerate(columns):
        apply_move(
            board,
            column,
            MAX if turn % 2 == 0 else MIN,
        )

    return board


def draw_board():
    """Return the full draw fixture used in earlier tests."""
    return [
        [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
        [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
        [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
        [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
        [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
        [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
    ]


class AlphaBetaTests(unittest.TestCase):
    def assert_matches(self, board, depth, player, evaluate):
        before = copy_board(board)

        baseline = minimax(board, depth, player, evaluate=evaluate)
        pruned = alpha_beta(board, depth, player, evaluate=evaluate)

        self.assertEqual(pruned.move, baseline.move)
        self.assertEqual(pruned.value, baseline.value)

        self.assertLessEqual(
            pruned.stats.nodes_expanded,
            baseline.stats.nodes_expanded,
        )
        self.assertLessEqual(
            pruned.stats.nodes_visited,
            baseline.stats.nodes_visited,
        )
        self.assertEqual(baseline.stats.cutoffs, 0)
        self.assertEqual(board, before)

        if pruned.move is not None:
            self.assertIn(pruned.move, legal_moves(board))

        return pruned

    def test_depth_one_matches_both_heuristics(self):
        fixtures = (
            ([], MAX),
            ([3], MIN),
            ([3, 2, 4, 2], MAX),
        )

        for evaluate in (heuristic_one, heuristic_two):
            for moves, player in fixtures:
                with self.subTest(
                    evaluator=evaluate.__name__,
                    moves=moves,
                ):
                    self.assert_matches(
                        play_moves(moves), 1, player, evaluate
                    )

    def test_deeper_matches_both_heuristics(self):
        fixtures = (
            ([], MAX),
            ([3], MIN),
            ([3, 2, 4, 2], MAX),
        )

        for evaluate in (heuristic_one, heuristic_two):
            for depth in (2, 3, 4):
                for moves, player in fixtures:
                    with self.subTest(
                        evaluator=evaluate.__name__,
                        depth=depth,
                        moves=moves,
                    ):
                        self.assert_matches(
                            play_moves(moves),
                            depth,
                            player,
                            evaluate,
                        )

    def test_immediate_max_win(self):
        board = play_moves([0, 6, 1, 6, 2, 5])

        for evaluate in (heuristic_one, heuristic_two):
            result = self.assert_matches(board, 2, MAX, evaluate)
            self.assertEqual(result.move, 3)
            self.assertEqual(result.value, WIN_SCORE)

    def test_immediate_min_win(self):
        board = play_moves([6, 0, 6, 1, 5, 2, 5])

        for evaluate in (heuristic_one, heuristic_two):
            result = self.assert_matches(board, 2, MIN, evaluate)
            self.assertEqual(result.move, 3)
            self.assertEqual(result.value, -WIN_SCORE)

    def test_blocks_immediate_loss(self):
        fixtures = (
            ([6, 0, 6, 0, 5, 0], MAX),
            ([0, 6, 0, 6, 0], MIN),
        )

        for evaluate in (heuristic_one, heuristic_two):
            for moves, player in fixtures:
                with self.subTest(
                    evaluator=evaluate.__name__,
                    player=player,
                ):
                    result = self.assert_matches(
                        play_moves(moves), 2, player, evaluate
                    )
                    self.assertEqual(result.move, 0)

    def test_terminal_outcomes_bypass_evaluator(self):
        def forbidden_evaluation(board):
            raise AssertionError("Terminal position reached evaluator.")

        fixtures = (
            (play_moves([0, 6, 1, 6, 2, 5, 3]), WIN_SCORE),
            (play_moves([6, 0, 6, 1, 5, 2, 5, 3]), -WIN_SCORE),
            (draw_board(), 0),
        )

        for board, expected in fixtures:
            for depth in (0, 3):
                for player in (MAX, MIN):
                    with self.subTest(
                        expected=expected,
                        depth=depth,
                        player=player,
                    ):
                        result = self.assert_matches(
                            board, depth, player, forbidden_evaluation
                        )
                        self.assertIsNone(result.move)
                        self.assertEqual(result.value, expected)
                        self.assertEqual(result.stats.nodes_visited, 1)
                        self.assertEqual(result.stats.nodes_expanded, 0)
                        self.assertEqual(result.stats.cutoffs, 0)

    def test_depth_zero_uses_selected_heuristic(self):
        board = play_moves([3])

        for evaluate in (heuristic_one, heuristic_two):
            result = self.assert_matches(board, 0, MIN, evaluate)
            self.assertIsNone(result.move)
            self.assertEqual(result.value, evaluate(board))
            self.assertEqual(result.stats.nodes_visited, 1)
            self.assertEqual(result.stats.nodes_expanded, 0)
            self.assertEqual(result.stats.cutoffs, 0)

    def test_deterministic_ties_match(self):
        for player in (MAX, MIN):
            for depth in (1, 2, 3):
                for _ in range(2):
                    with self.subTest(player=player, depth=depth):
                        result = self.assert_matches(
                            create_board(),
                            depth,
                            player,
                            neutral_evaluation,
                        )
                        self.assertEqual(result.move, MOVE_ORDER[0])
                        self.assertEqual(result.value, 0)

    def test_full_column_is_skipped(self):
        board = create_board()

        for turn in range(6):
            apply_move(board, 3, MAX if turn % 2 == 0 else MIN)

        result = self.assert_matches(
            board, 2, MAX, neutral_evaluation
        )
        self.assertEqual(result.move, 2)

    def test_actual_pruning_reduces_work(self):
        board = create_board()
        baseline = minimax(board, 3, MAX)
        pruned = self.assert_matches(
            board, 3, MAX, neutral_evaluation
        )

        self.assertGreater(pruned.stats.cutoffs, 0)
        self.assertLess(
            pruned.stats.nodes_visited,
            baseline.stats.nodes_visited,
        )
        self.assertLess(
            pruned.stats.nodes_expanded,
            baseline.stats.nodes_expanded,
        )

    def test_counters_reset_and_results_are_independent(self):
        first = alpha_beta(create_board(), 2, MAX)

        # Neutral empty-board depth-2 search:
        # root + 7 first children + 7 replies for the first child
        # + 1 reply for each remaining child = 21 visited.
        self.assertEqual(first.stats.nodes_visited, 21)
        self.assertEqual(first.stats.nodes_expanded, 8)
        self.assertEqual(first.stats.cutoffs, 6)

        second = alpha_beta(create_board(), 0, MAX)
        self.assertEqual(second.stats.nodes_visited, 1)
        self.assertEqual(second.stats.nodes_expanded, 0)
        self.assertEqual(second.stats.cutoffs, 0)

        third = alpha_beta(create_board(), 2, MAX)
        self.assertEqual(third.stats, first.stats)
        self.assertIsNot(first.stats, third.stats)
        self.assertIsNot(first.stats, second.stats)

        # Later searches must not change earlier counters.
        self.assertEqual(first.stats.nodes_visited, 21)
        self.assertEqual(first.stats.cutoffs, 6)

    def test_original_board_unchanged(self):
        board = play_moves([3, 2, 4, 2])
        before = copy_board(board)

        for evaluate in (heuristic_one, heuristic_two):
            alpha_beta(board, 3, MAX, evaluate=evaluate)
            self.assertEqual(board, before)

    def test_invalid_arguments_rejected(self):
        for depth in (-1, 1.5, True):
            with self.subTest(depth=depth):
                with self.assertRaises(ValueError):
                    alpha_beta(create_board(), depth, MAX)

        for player in (0, 2, True):
            with self.subTest(player=player):
                with self.assertRaises(ValueError):
                    alpha_beta(create_board(), 1, player)


if __name__ == "__main__":
    unittest.main()