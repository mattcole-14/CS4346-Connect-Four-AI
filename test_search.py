"""Correctness tests for baseline Minimax."""

import unittest

from connect_four import (
    MAX, MIN, MOVE_ORDER,
    apply_move, copy_board, create_board, legal_moves,
)
from search import WIN_SCORE, minimax


def play_moves(columns):
    board = create_board()

    for turn, column in enumerate(columns):
        player = MAX if turn % 2 == 0 else MIN
        apply_move(board, column, player)

    return board


class MinimaxTests(unittest.TestCase):
    def test_max_immediate_win(self):
        board = play_moves([0, 6, 1, 6, 2, 5])
        result = minimax(board, 1, MAX)
        self.assertEqual(result.move, 3)
        self.assertEqual(result.value, WIN_SCORE)

    def test_min_immediate_win(self):
        board = play_moves([6, 0, 6, 1, 5, 2, 5])
        result = minimax(board, 1, MIN)
        self.assertEqual(result.move, 3)
        self.assertEqual(result.value, -WIN_SCORE)

    def test_max_blocks_loss_at_depth_two(self):
        # MIN threatens a vertical win in column 0.
        board = play_moves([6, 0, 6, 0, 5, 0])

        # At depth 1, the neutral evaluator cannot see MIN's reply.
        shallow = minimax(board, 1, MAX)
        self.assertEqual(shallow.move, MOVE_ORDER[0])

        deeper = minimax(board, 2, MAX)
        self.assertEqual(deeper.move, 0)
        self.assertEqual(deeper.value, 0)

    def test_min_blocks_loss_at_depth_two(self):
        board = play_moves([0, 6, 0, 6, 0])
        result = minimax(board, 2, MIN)
        self.assertEqual(result.move, 0)
        self.assertEqual(result.value, 0)

    def test_terminal_win_and_loss_even_at_depth_zero(self):
        positions = (
            ([0, 6, 1, 6, 2, 5, 3], MIN, WIN_SCORE),
            ([6, 0, 6, 1, 5, 2, 5, 3], MAX, -WIN_SCORE),
        )

        for moves, player, expected in positions:
            for depth in (0, 3):
                with self.subTest(player=player, depth=depth):
                    result = minimax(play_moves(moves), depth, player)
                    self.assertIsNone(result.move)
                    self.assertEqual(result.value, expected)
                    self.assertEqual(result.stats.nodes_visited, 1)
                    self.assertEqual(result.stats.nodes_expanded, 0)

    def test_terminal_draw(self):
        board = [
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
        ]
        result = minimax(board, 3, MAX)
        self.assertIsNone(result.move)
        self.assertEqual(result.value, 0)
        self.assertEqual(result.stats.nodes_visited, 1)
        self.assertEqual(result.stats.nodes_expanded, 0)

    def test_depth_zero_does_not_expand(self):
        result = minimax(create_board(), 0, MAX)
        self.assertIsNone(result.move)
        self.assertEqual(result.value, 0)
        self.assertEqual(result.stats.nodes_visited, 1)
        self.assertEqual(result.stats.nodes_expanded, 0)

    def test_selected_move_is_legal_with_full_column(self):
        board = create_board()

        for turn in range(6):
            apply_move(board, 3, MAX if turn % 2 == 0 else MIN)

        result = minimax(board, 1, MAX)
        self.assertIn(result.move, legal_moves(board))
        self.assertEqual(result.move, 2)

    def test_node_counts_and_reset(self):
        # Empty board, depth 2:
        # visited = root + 7 children + 49 grandchildren = 57
        # expanded = root + 7 children = 8
        for _ in range(2):
            result = minimax(create_board(), 2, MAX)
            self.assertEqual(result.stats.nodes_visited, 57)
            self.assertEqual(result.stats.nodes_expanded, 8)

    def test_deterministic_ties_for_both_players(self):
        for player in (MAX, MIN):
            for _ in range(2):
                with self.subTest(player=player):
                    result = minimax(create_board(), 2, player)
                    self.assertEqual(result.move, MOVE_ORDER[0])
                    self.assertEqual(result.value, 0)

    def test_search_preserves_original_board(self):
        board = play_moves([0, 6, 1, 6])
        before = copy_board(board)
        minimax(board, 3, MAX)
        self.assertEqual(board, before)

    def test_invalid_depth_rejected(self):
        for depth in (-1, 1.5, True):
            with self.subTest(depth=depth):
                with self.assertRaises(ValueError):
                    minimax(create_board(), depth, MAX)

    def test_invalid_player_rejected(self):
        for player in (0, 2, True):
            with self.subTest(player=player):
                with self.assertRaises(ValueError):
                    minimax(create_board(), 1, player)


if __name__ == "__main__":
    unittest.main()