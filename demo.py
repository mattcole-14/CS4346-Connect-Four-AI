"""Recording-only demo: py demo.py match | py demo.py compare.

Prints to the terminal only; does not write experiment files.
"""

import argparse
from time import perf_counter

from connect_four import (
    MAX, MIN, MOVE_ORDER, apply_move, copy_board, create_board,
    display_board, has_won, is_draw, is_terminal, legal_moves,
)
from heuristics import heuristic_one
from search import alpha_beta, minimax
from test_positions import POSITIONS

DEPTH = 4


def player_label(player):
    return "MAX (X)" if player == MAX else "MIN (O)"


def measured_search(search, board, player):
    """Time only search; protect the displayed position with a copy."""
    position = copy_board(board)
    started = perf_counter()
    result = search(position, DEPTH, player, evaluate=heuristic_one)
    elapsed = perf_counter() - started
    if position != board:
        raise RuntimeError("Search changed its input board.")
    if result.move not in legal_moves(board):
        raise RuntimeError("Search did not return a legal move.")
    return result, elapsed


def configuration():
    print("Search depth: 4 plies | Heuristic: H1 | Values: MAX's perspective")
    print("Fixed move order (displayed columns):", " ".join(str(c + 1) for c in MOVE_ORDER))


def match():
    print("ONE COMPUTER-TO-COMPUTER MATCH")
    print("Both players: Alpha-Beta | MAX (X) starts on an empty board")
    configuration()
    board = create_board()
    print("Starting board:")
    display_board(board)
    player = MAX
    moves = 0

    while not is_terminal(board):
        result, elapsed = measured_search(alpha_beta, board, player)
        apply_move(board, result.move, player)
        moves += 1
        print(f"\nMove {moves}: {player_label(player)} | column {result.move + 1} | value {result.value}")
        print(f"Visited {result.stats.nodes_visited} | expanded {result.stats.nodes_expanded} | "
              f"cutoffs {result.stats.cutoffs} | search {elapsed:.6f} s")
        display_board(board)
        player = MIN if player == MAX else MAX

    print("\nFINAL BOARD")
    display_board(board)
    if has_won(board, MAX):
        print("Winner: MAX (X)")
    elif has_won(board, MIN):
        print("Winner: MIN (O)")
    elif is_draw(board):
        print("Result: DRAW")
    print(f"Total game length: {moves} moves")


def compare():
    position = next(p for p in POSITIONS if p.name == "Immediate win")
    board = position.build_board()
    print("MINIMAX VERSUS ALPHA-BETA")
    print(f"Position: {position.name} | To move: {player_label(position.player_to_move)}")
    print("Expected action:", position.expected_action)
    configuration()
    print("Starting board (independent identical copies for both searches):")
    display_board(board)
    baseline, baseline_seconds = measured_search(minimax, board, position.player_to_move)
    pruned, pruned_seconds = measured_search(alpha_beta, board, position.player_to_move)
    print(f"\n{'Measurement':<20} {'Minimax':>16} {'Alpha-Beta':>16}")
    print("-" * 54)
    for label, first, second in (
        ("Selected column", baseline.move + 1, pruned.move + 1),
        ("Search value", baseline.value, pruned.value),
        ("Nodes visited", baseline.stats.nodes_visited, pruned.stats.nodes_visited),
        ("Nodes expanded", baseline.stats.nodes_expanded, pruned.stats.nodes_expanded),
        ("Elapsed seconds", f"{baseline_seconds:.6f}", f"{pruned_seconds:.6f}"),
        ("Cutoffs", baseline.stats.cutoffs, pruned.stats.cutoffs),
    ):
        print(f"{label:<20} {str(first):>16} {str(second):>16}")
    moves_match = baseline.move == pruned.move
    values_match = baseline.value == pruned.value
    print("Selected moves match:", "YES" if moves_match else "NO")
    print("Returned values match:", "YES" if values_match else "NO")
    if not moves_match or not values_match:
        raise RuntimeError("Minimax and Alpha-Beta disagree.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("match", "compare"))
    args = parser.parse_args()
    {"match": match, "compare": compare}[args.command]()
