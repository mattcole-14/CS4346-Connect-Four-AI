"""Six reproducible named positions for controlled experiments."""

from dataclasses import dataclass

from connect_four import (
    MAX, MIN, apply_move, create_board, display_board,
)


@dataclass(frozen=True)
class NamedPosition:
    name: str
    moves: tuple[int, ...]
    player_to_move: int
    expected_move: int
    expected_action: str

    def build_board(self):
        """Return a fresh board reconstructed from the move history."""
        board = create_board()

        for turn, column in enumerate(self.moves):
            player = MAX if turn % 2 == 0 else MIN
            apply_move(board, column, player)

        return board


POSITIONS = (
    NamedPosition(
        name="Immediate win",
        moves=(4, 0, 4, 1, 4, 0),
        player_to_move=MAX,
        expected_move=4,
        expected_action="MAX wins vertically by dropping in column 5.",
    ),
    NamedPosition(
        name="Immediate block",
        moves=(6, 0, 6, 0, 5, 0),
        player_to_move=MAX,
        expected_move=0,
        expected_action="MAX must block MIN's vertical win in column 1.",
    ),
    NamedPosition(
        name="Horizontal threat",
        moves=(0, 6, 1, 6, 2),
        player_to_move=MIN,
        expected_move=3,
        expected_action="MIN must block MAX's horizontal win in column 4.",
    ),
    NamedPosition(
        name="Vertical threat",
        moves=(0, 6, 1, 6, 0, 6, 1),
        player_to_move=MIN,
        expected_move=6,
        expected_action="MIN wins vertically by dropping in column 7.",
    ),
    NamedPosition(
        name="Diagonal threat",
        moves=(0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3),
        player_to_move=MAX,
        expected_move=3,
        expected_action=(
            "MAX wins with an upward-right diagonal "
            "by dropping in column 4."
        ),
    ),
    NamedPosition(
        name="Near-full draw",
        moves=(
            6, 5, 6, 5, 3, 5, 1, 3, 4, 1, 3, 6, 0, 6,
            0, 1, 0, 6, 1, 1, 3, 3, 4, 1, 5, 3, 4, 5,
            5, 2, 2, 2, 2, 4, 6, 2, 2, 0, 0, 0, 4,
        ),
        player_to_move=MIN,
        expected_move=4,
        expected_action=(
            "MIN fills the only remaining cell in column 5; "
            "the game ends in a draw."
        ),
    ),
)


def display_positions():
    """Print all positions with their reproduction information."""
    for position in POSITIONS:
        print("=" * 64)
        print(position.name)
        player = "MAX (X)" if position.player_to_move == MAX else "MIN (O)"
        print(f"Player to move: {player}")
        print(f"Expected action: {position.expected_action}")
        print(f"Expected column: {position.expected_move + 1}")
        print(
            "Move history (displayed columns): "
            + " ".join(str(column + 1) for column in position.moves)
        )
        display_board(position.build_board())
        print()


if __name__ == "__main__":
    display_positions()