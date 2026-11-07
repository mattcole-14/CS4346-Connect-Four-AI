"""Nonterminal Connect Four evaluations from MAX's perspective."""

from connect_four import (
    ROWS, COLUMNS, EMPTY, MAX, MIN,
    apply_move, copy_board, has_won, legal_moves,
)


def _build_windows():
    """Precompute every in-bounds four-cell window."""
    windows = []

    for row in range(ROWS):
        for column in range(COLUMNS):
            for row_step, column_step in (
                (0, 1), (1, 0), (1, 1), (1, -1)
            ):
                end_row = row + 3 * row_step
                end_column = column + 3 * column_step

                if (
                    0 <= end_row < ROWS
                    and 0 <= end_column < COLUMNS
                ):
                    windows.append(tuple(
                        (
                            row + offset * row_step,
                            column + offset * column_step,
                        )
                        for offset in range(4)
                    ))

    return tuple(windows)


WINDOWS = _build_windows()


def _pattern_features(board):
    """Return signed center, open-two, and open-three counts."""
    center_column = COLUMNS // 2
    center = sum(
        board[row][center_column] for row in range(ROWS)
    )

    open_twos = 0
    open_threes = 0

    for window in WINDOWS:
        cells = [board[row][column] for row, column in window]
        max_count = cells.count(MAX)
        min_count = cells.count(MIN)
        empty_count = cells.count(EMPTY)

        if max_count == 2 and empty_count == 2:
            open_twos += 1
        elif min_count == 2 and empty_count == 2:
            open_twos -= 1

        if max_count == 3 and empty_count == 1:
            open_threes += 1
        elif min_count == 3 and empty_count == 1:
            open_threes -= 1

    return center, open_twos, open_threes


def _immediate_wins(board, player):
    """Count distinct legal drops that would win for player.

    This is a hypothetical opportunity count, independent of whose
    turn it currently is. Call only on nonterminal boards.
    """
    count = 0

    for column in legal_moves(board):
        child = copy_board(board)
        apply_move(child, column, player)

        if has_won(child, player):
            count += 1

    return count


def heuristic_one(board):
    """H1: center control and open two/three-piece windows."""
    center, open_twos, open_threes = _pattern_features(board)

    return (
        3 * center
        + 5 * open_twos
        + 25 * open_threes
    )


def heuristic_two(board):
    """H2: stronger pattern weights plus playable winning threats."""
    center, open_twos, open_threes = _pattern_features(board)
    immediate = (
        _immediate_wins(board, MAX)
        - _immediate_wins(board, MIN)
    )

    return (
        6 * center
        + 10 * open_twos
        + 60 * open_threes
        + 100 * immediate
    )