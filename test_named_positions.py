"""Validate named positions before running search experiments."""

import unittest

from connect_four import (
    ROWS, COLUMNS, EMPTY, MAX, MIN,
    apply_move, copy_board, create_board,
    has_won, is_draw, is_terminal, legal_moves,
)
from test_positions import POSITIONS


BY_NAME = {position.name: position for position in POSITIONS}


def winning_moves(board, player):
    """Find immediate winning drops using engine operations."""
    wins = []

    for column in legal_moves(board):
        child = copy_board(board)
        apply_move(child, column, player)

        if has_won(child, player):
            wins.append(column)

    return wins


class NamedPositionTests(unittest.TestCase):
    def test_exactly_six_unique_names(self):
        self.assertEqual(len(POSITIONS), 6)
        self.assertEqual(len(BY_NAME), 6)
        self.assertEqual(
            set(BY_NAME),
            {
                "Immediate win",
                "Immediate block",
                "Horizontal threat",
                "Vertical threat",
                "Diagonal threat",
                "Near-full draw",
            },
        )

    def test_histories_are_legal_and_stop_before_terminal(self):
        for position in POSITIONS:
            with self.subTest(position=position.name):
                board = create_board()

                for turn, column in enumerate(position.moves):
                    # No move may follow a completed game.
                    self.assertFalse(is_terminal(board))
                    self.assertIn(column, legal_moves(board))
                    player = MAX if turn % 2 == 0 else MIN
                    apply_move(board, column, player)

                self.assertEqual(board, position.build_board())
                self.assertFalse(is_terminal(board))

    def test_board_shape_cells_and_gravity(self):
        for position in POSITIONS:
            with self.subTest(position=position.name):
                board = position.build_board()
                self.assertEqual(len(board), ROWS)

                for row in board:
                    self.assertEqual(len(row), COLUMNS)
                    self.assertTrue(
                        all(cell in (EMPTY, MAX, MIN) for cell in row)
                    )

                for column in range(COLUMNS):
                    empty_seen = False

                    # Row 0 is the bottom.
                    for row in range(ROWS):
                        if board[row][column] == EMPTY:
                            empty_seen = True
                        else:
                            self.assertFalse(
                                empty_seen,
                                "Found a piece above an empty cell.",
                            )

    def test_player_to_move_matches_history_and_piece_counts(self):
        for position in POSITIONS:
            with self.subTest(position=position.name):
                board = position.build_board()
                max_count = sum(row.count(MAX) for row in board)
                min_count = sum(row.count(MIN) for row in board)

                expected = MAX if len(position.moves) % 2 == 0 else MIN
                self.assertEqual(position.player_to_move, expected)

                if expected == MAX:
                    self.assertEqual(max_count, min_count)
                else:
                    self.assertEqual(max_count, min_count + 1)

    def test_expected_moves_are_legal(self):
        for position in POSITIONS:
            with self.subTest(position=position.name):
                self.assertIn(
                    position.expected_move,
                    legal_moves(position.build_board()),
                )

    def test_immediate_win(self):
        position = BY_NAME["Immediate win"]
        board = position.build_board()

        self.assertEqual(winning_moves(board, MAX), [4])
        apply_move(board, position.expected_move, MAX)
        self.assertTrue(has_won(board, MAX))

    def test_immediate_block(self):
        position = BY_NAME["Immediate block"]
        board = position.build_board()

        self.assertEqual(winning_moves(board, MIN), [0])
        self.assertEqual(winning_moves(board, MAX), [])

        # Every other move leaves MIN's immediate win available.
        for column in legal_moves(board):
            child = copy_board(board)
            apply_move(child, column, MAX)

            if column == position.expected_move:
                self.assertEqual(winning_moves(child, MIN), [])
            else:
                self.assertIn(0, winning_moves(child, MIN))

    def test_horizontal_threat_structure_and_block(self):
        position = BY_NAME["Horizontal threat"]
        board = position.build_board()

        self.assertEqual(board[0][:4], [MAX, MAX, MAX, EMPTY])
        self.assertEqual(winning_moves(board, MAX), [3])
        self.assertEqual(winning_moves(board, MIN), [])

        apply_move(board, position.expected_move, MIN)
        self.assertEqual(winning_moves(board, MAX), [])
        self.assertFalse(is_terminal(board))

    def test_vertical_threat_structure_and_win(self):
        position = BY_NAME["Vertical threat"]
        board = position.build_board()

        self.assertEqual(
            [board[row][6] for row in range(4)],
            [MIN, MIN, MIN, EMPTY],
        )
        self.assertEqual(winning_moves(board, MIN), [6])

        apply_move(board, position.expected_move, MIN)
        self.assertTrue(has_won(board, MIN))

    def test_diagonal_threat_structure_and_win(self):
        position = BY_NAME["Diagonal threat"]
        board = position.build_board()

        self.assertEqual(
            [board[offset][offset] for offset in range(4)],
            [MAX, MAX, MAX, EMPTY],
        )

        # The target cell is supported by three pieces below it.
        self.assertTrue(
            all(board[row][3] != EMPTY for row in range(3))
        )
        self.assertEqual(winning_moves(board, MAX), [3])

        placed_row = apply_move(board, position.expected_move, MAX)
        self.assertEqual(placed_row, 3)
        self.assertTrue(has_won(board, MAX))

    def test_near_full_becomes_draw(self):
        position = BY_NAME["Near-full draw"]
        board = position.build_board()

        piece_count = sum(
            cell != EMPTY for row in board for cell in row
        )
        self.assertEqual(piece_count, 41)
        self.assertEqual(legal_moves(board), [4])
        self.assertFalse(is_terminal(board))

        apply_move(board, position.expected_move, MIN)

        self.assertFalse(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))
        self.assertTrue(is_draw(board))
        self.assertTrue(is_terminal(board))

    def test_builds_are_independent_and_repeatable(self):
        for position in POSITIONS:
            with self.subTest(position=position.name):
                first = position.build_board()
                second = position.build_board()

                self.assertEqual(first, second)
                self.assertIsNot(first, second)

                for first_row, second_row in zip(first, second):
                    self.assertIsNot(first_row, second_row)

                apply_move(
                    first,
                    position.expected_move,
                    position.player_to_move,
                )
                self.assertEqual(second, position.build_board())
                self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()