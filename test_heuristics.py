"""Tests for heuristic features and Minimax integration."""

import unittest

from connect_four import (
    ROWS, COLUMNS, MAX, MIN,
    apply_move, copy_board, create_board,
)
from heuristics import (
    WINDOWS, heuristic_one, heuristic_two,
)
from search import WIN_SCORE, minimax


EVALUATORS = (heuristic_one, heuristic_two)


def bottom_pattern(player, columns):
    """Create a gravity-supported feature fixture.

    These isolate evaluation features; they are not the project's
    six named legal game positions.
    """
    board = create_board()

    for column in columns:
        apply_move(board, column, player)

    return board


class HeuristicTests(unittest.TestCase):
    def test_window_geometry(self):
        self.assertEqual(len(WINDOWS), 69)
        self.assertEqual(len(set(WINDOWS)), 69)

        for window in WINDOWS:
            self.assertEqual(len(window), 4)
            for row, column in window:
                self.assertTrue(0 <= row < ROWS)
                self.assertTrue(0 <= column < COLUMNS)

    def test_empty_board_scores_zero(self):
        for evaluate in EVALUATORS:
            self.assertEqual(evaluate(create_board()), 0)

    def test_center_control_exact_weights(self):
        for player in (MAX, MIN):
            board = bottom_pattern(player, [3])
            self.assertEqual(heuristic_one(board), 3 * player)
            self.assertEqual(heuristic_two(board), 6 * player)

    def test_single_edge_piece_scores_zero(self):
        board = bottom_pattern(MAX, [0])
        for evaluate in EVALUATORS:
            self.assertEqual(evaluate(board), 0)

    def test_open_two_exact_weights(self):
        board = bottom_pattern(MAX, [0, 1])
        self.assertEqual(heuristic_one(board), 5)
        self.assertEqual(heuristic_two(board), 10)

    def test_open_three_and_immediate_win_weights(self):
        board = bottom_pattern(MAX, [0, 1, 2])

        # One open three and one overlapping open two.
        self.assertEqual(heuristic_one(board), 25 + 5)

        # Same patterns plus one winning drop in column 3.
        self.assertEqual(heuristic_two(board), 60 + 10 + 100)

    def test_min_threats_are_penalized(self):
        two = bottom_pattern(MIN, [0, 1])
        three = bottom_pattern(MIN, [0, 1, 2])

        self.assertEqual(heuristic_one(two), -5)
        self.assertEqual(heuristic_two(two), -10)
        self.assertEqual(heuristic_one(three), -30)
        self.assertEqual(heuristic_two(three), -170)

    def test_mixed_windows_are_not_open(self):
        board = create_board()
        apply_move(board, 0, MAX)
        apply_move(board, 1, MIN)
        apply_move(board, 2, MAX)

        for evaluate in EVALUATORS:
            self.assertEqual(evaluate(board), 0)

    def test_three_is_more_valuable_than_two(self):
        two = bottom_pattern(MAX, [0, 1])
        three = bottom_pattern(MAX, [0, 1, 2])

        for evaluate in EVALUATORS:
            self.assertGreater(evaluate(three), evaluate(two))

    def test_heuristics_differ(self):
        board = bottom_pattern(MAX, [0, 1, 2])
        self.assertNotEqual(
            heuristic_one(board), heuristic_two(board)
        )

    def test_color_swap_negates_score(self):
        board = bottom_pattern(MAX, [0, 1, 2])
        swapped = [[-cell for cell in row] for row in board]

        for evaluate in EVALUATORS:
            self.assertEqual(evaluate(swapped), -evaluate(board))

    def test_evaluation_does_not_mutate_board(self):
        board = bottom_pattern(MAX, [0, 1, 2])
        before = copy_board(board)

        for evaluate in EVALUATORS:
            evaluate(board)
            self.assertEqual(board, before)

    def test_search_uses_evaluator_at_depth_limit(self):
        board = bottom_pattern(MAX, [3])

        for evaluate in EVALUATORS:
            result = minimax(board, 0, MIN, evaluate=evaluate)
            self.assertIsNone(result.move)
            self.assertEqual(result.value, evaluate(board))
            self.assertEqual(result.stats.nodes_expanded, 0)

    def test_terminal_scores_bypass_evaluator(self):
        def forbidden_evaluation(board):
            raise AssertionError("Terminal board reached evaluator.")

        max_win = bottom_pattern(MAX, [0, 1, 2, 3])
        min_win = bottom_pattern(MIN, [0, 1, 2, 3])
        draw = [
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
        ] * 3

        for board, expected in (
            (max_win, WIN_SCORE),
            (min_win, -WIN_SCORE),
            (draw, 0),
        ):
            with self.subTest(expected=expected):
                result = minimax(
                    board, 0, MAX,
                    evaluate=forbidden_evaluation,
                )
                self.assertIsNone(result.move)
                self.assertEqual(result.value, expected)

    def test_search_with_each_heuristic_finds_win(self):
        board = create_board()
        moves = [0, 6, 1, 6, 2, 5]

        for turn, column in enumerate(moves):
            apply_move(
                board, column, MAX if turn % 2 == 0 else MIN
            )

        for evaluate in EVALUATORS:
            result = minimax(board, 1, MAX, evaluate=evaluate)
            self.assertEqual(result.move, 3)
            self.assertEqual(result.value, WIN_SCORE)


if __name__ == "__main__":
    unittest.main()