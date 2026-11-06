"""Connect Four game engine."""

ROWS = 6
COLUMNS = 7

EMPTY = 0
MAX = 1
MIN = -1

# Fixed center-first ordering; internal columns are numbered 0–6.
MOVE_ORDER = (3, 2, 4, 1, 5, 0, 6)


def create_board():
    """Create an empty board with row 0 at the bottom."""
    return [[EMPTY for _ in range(COLUMNS)] for _ in range(ROWS)]


def display_board(board):
    """Print the board from top to bottom."""
    symbols = {EMPTY: ".", MAX: "X", MIN: "O"}

    for row in reversed(board):
        print("| " + " ".join(symbols[cell] for cell in row) + " |")

    print("  1 2 3 4 5 6 7")

def legal_moves(board):
    """Return open columns in our fixed center-first order."""
    return [
        column
        for column in MOVE_ORDER
        if board[ROWS - 1][column] == EMPTY
    ]


def apply_move(board, column, player):
    """Place a piece in the lowest open row and return that row."""
    if player not in (MAX, MIN):
        raise ValueError("Player must be MAX or MIN.")

    if not isinstance(column, int) or isinstance(column, bool):
        raise ValueError("Column must be an integer.")

    if column < 0 or column >= COLUMNS:
        raise ValueError("Column must be between 0 and 6.")

    for row in range(ROWS):
        if board[row][column] == EMPTY:
            board[row][column] = player
            return row

    raise ValueError("Column is full.")

def has_won(board, player):
    """Check horizontal, vertical, and both diagonal directions."""
    if player not in (MAX, MIN):
        raise ValueError("Player must be MAX or MIN.")

    directions = (
        (0, 1),   # Horizontal
        (1, 0),   # Vertical
        (1, 1),   # Diagonal upward-right
        (1, -1),  # Diagonal upward-left
    )

    for row in range(ROWS):
        for column in range(COLUMNS):
            if board[row][column] != player:
                continue

            for row_step, column_step in directions:
                end_row = row + 3 * row_step
                end_column = column + 3 * column_step

                if not (
                    0 <= end_row < ROWS
                    and 0 <= end_column < COLUMNS
                ):
                    continue

                if all(
                    board[row + offset * row_step]
                         [column + offset * column_step] == player
                    for offset in range(4)
                ):
                    return True

    return False

def is_draw(board):
    """A draw is a full board with no winner."""
    return (
        not legal_moves(board)
        and not has_won(board, MAX)
        and not has_won(board, MIN)
    )


def is_terminal(board):
    """Check whether the game has ended."""
    return (
        has_won(board, MAX)
        or has_won(board, MIN)
        or is_draw(board)
    )


def copy_board(board):
    """Copy every row so changes cannot affect the original."""
    return [row[:] for row in board]


def successor_states(board, player):
    """Yield (column, new_board) pairs in fixed move order."""
    if player not in (MAX, MIN):
        raise ValueError("Player must be MAX or MIN.")

    if is_terminal(board):
        return

    for column in legal_moves(board):
        next_board = copy_board(board)
        apply_move(next_board, column, player)
        yield column, next_board


if __name__ == "__main__":
    board = create_board()

    assert legal_moves(board) == list(MOVE_ORDER)

    # Pieces should stack from the bottom upward.
    for expected_row in range(ROWS):
        player = MAX if expected_row % 2 == 0 else MIN
        actual_row = apply_move(board, 3, player)
        assert actual_row == expected_row
        assert board[expected_row][3] == player

    assert legal_moves(board) == [2, 4, 1, 5, 0, 6]

    # A full column must reject another piece.
    try:
        apply_move(board, 3, MAX)
    except ValueError:
        print("PASS: Full column rejected.")
    else:
        raise AssertionError("A full column accepted another piece.")

    display_board(board)
    print("PASS: Move ordering, gravity, and full-column checks.")