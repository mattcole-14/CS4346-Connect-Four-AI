import unittest

from connect_four import (
    MAX, MIN, MOVE_ORDER,
    apply_move, copy_board, create_board,
    has_won, is_draw, is_terminal,
    legal_moves, successor_states,
)


def play_moves(columns):
    """Build a position by alternating MAX and MIN."""
    board = create_board()

    for turn, column in enumerate(columns):
        player = MAX if turn % 2 == 0 else MIN
        apply_move(board, column, player)

    return board


class WinDetectionTests(unittest.TestCase):
    def test_empty_board_has_no_winner(self):
        board = create_board()
        self.assertFalse(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

    def test_three_pieces_are_not_a_win(self):
        board = play_moves([0, 6, 1, 6, 2])
        self.assertFalse(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

    def test_horizontal_win(self):
        board = play_moves([0, 6, 1, 6, 2, 5, 3])
        self.assertTrue(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

    def test_vertical_win_for_min(self):
        board = play_moves([0, 6, 1, 6, 0, 6, 1, 6])
        self.assertTrue(has_won(board, MIN))
        self.assertFalse(has_won(board, MAX))

    def test_diagonal_upward_right(self):
        board = play_moves([0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3, 3])
        self.assertTrue(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

    def test_diagonal_upward_left(self):
        board = play_moves([6, 5, 5, 4, 2, 4, 4, 3, 2, 3, 1, 3, 3])
        self.assertTrue(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

    def test_separated_pieces_are_not_a_win(self):
        board = play_moves([0, 6, 1, 6, 3, 5, 4])
        self.assertFalse(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))

class StateTests(unittest.TestCase):
    def test_empty_board_is_not_terminal(self):
        board = create_board()
        self.assertFalse(is_draw(board))
        self.assertFalse(is_terminal(board))

    def test_full_board_draw(self):
        # Bottom row first; no four-in-a-row for either player.
        board = [
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
            [MAX, MAX, MIN, MIN, MAX, MAX, MIN],
            [MIN, MIN, MAX, MAX, MIN, MIN, MAX],
        ]
        self.assertFalse(has_won(board, MAX))
        self.assertFalse(has_won(board, MIN))
        self.assertEqual(legal_moves(board), [])
        self.assertTrue(is_draw(board))
        self.assertTrue(is_terminal(board))

    def test_winning_board_is_not_draw(self):
        board = play_moves([0, 6, 1, 6, 2, 5, 3])
        self.assertFalse(is_draw(board))
        self.assertTrue(is_terminal(board))

    def test_copy_is_independent(self):
        original = create_board()
        copied = copy_board(original)
        self.assertEqual(copied, original)

        apply_move(copied, 3, MAX)
        self.assertEqual(original, create_board())
        self.assertEqual(copied[0][3], MAX)

    def test_successors_are_independent_and_ordered(self):
        original = create_board()
        successors = list(successor_states(original, MIN))

        self.assertEqual(
            [column for column, _ in successors],
            list(MOVE_ORDER),
        )

        for column, child in successors:
            expected = create_board()
            apply_move(expected, column, MIN)
            self.assertEqual(child, expected)

        apply_move(successors[0][1], 0, MAX)
        self.assertEqual(original, create_board())
        self.assertEqual(successors[1][1][0][0], 0)

    def test_terminal_board_has_no_successors(self):
        board = play_moves([0, 6, 1, 6, 2, 5, 3])
        self.assertEqual(list(successor_states(board, MIN)), [])

class MoveTests(unittest.TestCase):
    def test_empty_board_move_order(self):
        self.assertEqual(legal_moves(create_board()), list(MOVE_ORDER))

    def test_gravity_and_full_column(self):
        board = create_board()

        for row in range(6):
            player = MAX if row % 2 == 0 else MIN
            self.assertEqual(apply_move(board, 3, player), row)
            self.assertEqual(board[row][3], player)

        self.assertEqual(legal_moves(board), [2, 4, 1, 5, 0, 6])
        before = copy_board(board)

        with self.assertRaises(ValueError):
            apply_move(board, 3, MAX)

        self.assertEqual(board, before)

    def test_invalid_columns_leave_board_unchanged(self):
        for column in (-1, 7, 1.5, "3", None, True):
            with self.subTest(column=column):
                board = create_board()

                with self.assertRaises(ValueError):
                    apply_move(board, column, MAX)

                self.assertEqual(board, create_board())

    def test_invalid_player_leaves_board_unchanged(self):
        board = create_board()

        with self.assertRaises(ValueError):
            apply_move(board, 3, 0)

        self.assertEqual(board, create_board())

    def test_successors_skip_full_column(self):
        board = create_board()

        for turn in range(6):
            apply_move(board, 3, MAX if turn % 2 == 0 else MIN)

        successors = list(successor_states(board, MAX))
        self.assertEqual(
            [column for column, _ in successors],
            [2, 4, 1, 5, 0, 6],
        )

if __name__ == "__main__":
    display_board(create_board())