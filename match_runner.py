"""Resumable, deterministic 80-game depth-8 versus depth-4 study.

All games start empty. MAX/X moves first. Odd games within each pairing
assign depth 8 to MAX; even games assign depth 4 to MAX. Every game is
searched independently; repeated deterministic games are not cached.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep

from connect_four import (
    MAX, MIN, MOVE_ORDER, apply_move, copy_board, create_board,
    has_won, is_draw, is_terminal, legal_moves,
)
from heuristics import heuristic_one, heuristic_two
from search import minimax, alpha_beta

ROOT = Path(__file__).resolve().parent
SEARCHES = {"Minimax": minimax, "Alpha-beta": alpha_beta}
HEURISTICS = {"H1": heuristic_one, "H2": heuristic_two}
PAIRINGS = tuple((a, h) for a in SEARCHES for h in HEURISTICS)
GAME_FIELDS = (
    "game_number", "pairing_game", "algorithm", "heuristic", "starting_depth",
    "starting_player", "starting_symbol", "move_sequence", "winner",
    "winning_symbol", "winning_depth", "game_length", "final_board",
    "nodes_expanded", "nodes_visited", "cutoffs", "search_seconds",
)
MOVE_FIELDS = (
    "game_number", "algorithm", "heuristic", "starting_depth", "ply", "player",
    "symbol", "depth", "column", "search_value", "nodes_expanded",
    "nodes_visited", "cutoffs", "elapsed_seconds",
)


def schedule():
    return [
        {"game_number": pair * 20 + n, "pairing_game": n,
         "algorithm": algorithm, "heuristic": heuristic,
         "starting_depth": 8 if n % 2 else 4,
         "starting_player": "MAX", "starting_symbol": "X"}
        for pair, (algorithm, heuristic) in enumerate(PAIRINGS)
        for n in range(1, 21)
    ]


def provenance(test_mode=False):
    digest = hashlib.sha256()
    for name in ("connect_four.py", "search.py", "heuristics.py", "match_runner.py"):
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return {
        "schema": 1, "source_sha256": digest.hexdigest(),
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "computer": platform.node(), "move_order": list(MOVE_ORDER),
        "mode": "TEST_DOUBLES" if test_mode else "MEASURED_SEARCHES",
    }


def require(condition, message):
    if not condition:
        raise ValueError(message)


def outcome(board):
    if has_won(board, MAX):
        return "MAX"
    if has_won(board, MIN):
        return "MIN"
    if is_draw(board):
        return "DRAW"
    return None


def replay(game):
    """Validate all drops, alternation, depth assignments and counters."""
    board = create_board()
    for ply, move in enumerate(game["moves"], 1):
        require(not is_terminal(board), "Move recorded after game ended.")
        player = MAX if ply % 2 else MIN
        depth = game["starting_depth"] if player == MAX else 12 - game["starting_depth"]
        require(move["ply"] == ply, "Incorrect ply.")
        require(move["player"] == ("MAX" if player == MAX else "MIN"), "Wrong player.")
        require(move["depth"] == depth, "Wrong search depth.")
        require(type(move["column"]) is int, "Column is not an integer.")
        column = move["column"] - 1
        require(column in legal_moves(board), "Illegal recorded move.")
        require(type(move["search_value"]) is int, "Invalid search value.")
        for field in ("nodes_expanded", "nodes_visited", "cutoffs"):
            require(type(move[field]) is int and move[field] >= 0, "Invalid counter.")
        require(move["nodes_visited"] > move["nodes_expanded"] >= 1, "Invalid nodes.")
        require(move["cutoffs"] <= move["nodes_expanded"], "Invalid cutoffs.")
        if game["algorithm"] == "Minimax":
            require(move["cutoffs"] == 0, "Baseline recorded a cutoff.")
        require(
            isinstance(move["elapsed_seconds"], (int, float))
            and math.isfinite(move["elapsed_seconds"])
            and move["elapsed_seconds"] >= 0, "Invalid elapsed time.")
        apply_move(board, column, player)
    return board


def finish(game, board):
    winner = outcome(board)
    if winner is None:
        return
    game["winner"] = winner
    game["winning_symbol"] = {"MAX": "X", "MIN": "O", "DRAW": ""}[winner]
    game["winning_depth"] = (
        None if winner == "DRAW" else game["starting_depth"]
        if winner == "MAX" else 12 - game["starting_depth"]
    )
    game["game_length"] = len(game["moves"])
    game["final_board"] = copy_board(board)


def validate_state(state, complete=False):
    require(state["metadata"]["schema"] == 1, "Unsupported checkpoint.")
    require(len(state["games"]) <= 80, "Too many games.")
    planned = schedule()
    for index, game in enumerate(state["games"]):
        for field, expected in planned[index].items():
            require(game[field] == expected, "Schedule mismatch: " + field)
        board = replay(game)
        winner = outcome(board)
        if winner is None:
            require(index == len(state["games"]) - 1, "Unfinished earlier game.")
            require(not game.get("winner"), "Nonterminal game has a winner.")
        else:
            expected = dict(game)
            finish(expected, board)
            for field in ("winner", "winning_symbol", "winning_depth", "game_length", "final_board"):
                require(game.get(field) == expected[field], "Incorrect final result: " + field)
            require(7 <= len(game["moves"]) <= 42, "Invalid game length.")
    if complete:
        require(len(state["games"]) == 80, "Study does not contain 80 games.")
        require(all(g.get("winner") for g in state["games"]), "Unfinished study.")
        for algorithm, heuristic in PAIRINGS:
            group = [g for g in state["games"] if (g["algorithm"], g["heuristic"]) == (algorithm, heuristic)]
            require(len(group) == 20, "Expected 20 games per pairing.")
            require(Counter(g["starting_depth"] for g in group) == {8: 10, 4: 10}, "Unbalanced starts.")


def summary_rows(state):
    rows = []
    for algorithm, heuristic in PAIRINGS:
        for starter in (None, 8, 4):
            games = [g for g in state["games"] if g.get("winner")
                     and (g["algorithm"], g["heuristic"]) == (algorithm, heuristic)
                     and (starter is None or g["starting_depth"] == starter)]
            rows.append({
                "algorithm": algorithm, "heuristic": heuristic,
                "starting_depth": "ALL" if starter is None else starter,
                "games": len(games),
                "depth8_wins": sum(g["winning_depth"] == 8 for g in games),
                "depth4_wins": sum(g["winning_depth"] == 4 for g in games),
                "draws": sum(g["winner"] == "DRAW" for g in games),
                "average_game_length": sum(g["game_length"] for g in games) / len(games) if games else 0.0,
            })
    return rows


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def artifacts(state):
    games, moves = [], []
    for game in state["games"]:
        for move in game["moves"]:
            row = {k: game[k] for k in ("game_number", "algorithm", "heuristic", "starting_depth")}
            row.update(move)
            row["symbol"] = "X" if move["player"] == "MAX" else "O"
            moves.append(row)
        if not game.get("winner"):
            continue
        row = {k: game[k] for k in GAME_FIELDS if k in game}
        row["move_sequence"] = json.dumps([m["column"] for m in game["moves"]])
        row["final_board"] = json.dumps(game["final_board"], separators=(",", ":"))
        for field in ("nodes_expanded", "nodes_visited", "cutoffs"):
            row[field] = sum(m[field] for m in game["moves"])
        row["search_seconds"] = sum(m["elapsed_seconds"] for m in game["moves"])
        games.append(row)
    summaries = summary_rows(state)
    count = len(games)
    lines = [f"{'COMPLETE' if count == 80 else 'INCOMPLETE'}: {count}/80 games",
             json.dumps(state["metadata"], sort_keys=True),
             "All games start empty; MAX/X starts. Odd pairing games: MAX depth 8; even: MAX depth 4.",
             "Columns use 1-7. Final board JSON stores bottom row first; MAX=1, MIN=-1, empty=0.",
             "Repeated games are searched independently. Timing can vary; moves and outcomes are deterministic.",
             "Node counts exclude heuristic-internal work; cutoffs count bound-trigger events.",
             "Full log has one row per completed move, including an interrupted game's saved moves.",
             "", "Algorithm | Heuristic | Starter depth | Games | D8 wins | D4 wins | Draws | Avg moves"]
    for s in summaries:
        lines.append(f"{s['algorithm']} | {s['heuristic']} | {s['starting_depth']} | {s['games']} | "
                     f"{s['depth8_wins']} | {s['depth4_wins']} | {s['draws']} | {s['average_game_length']:.3f}")
    return {
        "match_results.csv": csv_text(games, GAME_FIELDS),
        "full_game_log.csv": csv_text(moves, MOVE_FIELDS),
        "match_summary.csv": csv_text(summaries, tuple(summaries[0])),
        "match_summary.txt": "\n".join(lines) + "\n",
    }


def atomic_write(path, content):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as target:
        target.write(content)
        target.flush()
        os.fsync(target.fileno())
    # Windows file scanners can briefly hold the destination open.
    # Retry the atomic replacement; never truncate the good checkpoint.
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 9:
                raise
            sleep(0.05)


def save(directory, state):
    # Checkpoint is authoritative; derived files can be rebuilt on resume.
    atomic_write(directory / "match_checkpoint.json", json.dumps(state, indent=2))
    for name, content in artifacts(state).items():
        atomic_write(directory / name, content)


def validate_outputs(directory, measured=True):
    directory = Path(directory)
    state = json.loads((directory / "match_checkpoint.json").read_text(encoding="utf-8"))
    require(state["metadata"] == provenance(not measured), "Sources, environment or execution mode changed.")
    validate_state(state, complete=True)
    for name, expected in artifacts(state).items():
        actual = (directory / name).read_text(encoding="utf-8")
        require(actual == expected, "Output does not match checkpoint: " + name)
    return state


def run_study(directory=None, searches=None, stop_after_moves=None, max_new_games=None):
    directory = ROOT / "results" if directory is None else Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    custom = searches is not None
    searches = SEARCHES if searches is None else searches
    require(set(searches) == set(SEARCHES), "Both search algorithms are required.")
    checkpoint = directory / "match_checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        require(state["metadata"] == provenance(custom), "Sources, environment or mode changed; checkpoint preserved.")
        validate_state(state)
    else:
        require(not any((directory / n).exists() for n in artifacts({"games": [], "metadata": {}})),
                "Existing outputs without checkpoint; refusing to overwrite.")
        state = {"metadata": provenance(custom), "games": []}
    save(directory, state)
    moved = completed = 0
    for config in schedule():
        index = config["game_number"] - 1
        if index < len(state["games"]):
            game = state["games"][index]
            if game.get("winner"):
                continue
        else:
            game = dict(config, moves=[])
            state["games"].append(game)
        board = replay(game)
        while not is_terminal(board):
            ply = len(game["moves"]) + 1
            player = MAX if ply % 2 else MIN
            depth = config["starting_depth"] if player == MAX else 12 - config["starting_depth"]
            print(f"Game {index + 1}/80 | {config['algorithm']} {config['heuristic']} | "
                  f"move {ply} | {'MAX' if player == MAX else 'MIN'} depth {depth}: searching...", flush=True)
            before = copy_board(board)
            search_board = copy_board(board)
            started = perf_counter()
            result = searches[config["algorithm"]](search_board, depth, player, evaluate=HEURISTICS[config["heuristic"]])
            elapsed = perf_counter() - started
            require(search_board == before and board == before, "Search mutated its input.")
            require(type(result.move) is int and result.move in legal_moves(board), "Search returned illegal move.")
            move = {"ply": ply, "player": "MAX" if player == MAX else "MIN", "depth": depth,
                    "column": result.move + 1, "search_value": result.value,
                    "nodes_expanded": result.stats.nodes_expanded,
                    "nodes_visited": result.stats.nodes_visited, "cutoffs": result.stats.cutoffs,
                    "elapsed_seconds": elapsed}
            apply_move(board, result.move, player)
            game["moves"].append(move)
            finish(game, board)
            # Earlier completed games were validated when loaded/finished.
            # Replay just the active game here; validate all 80 at completion.
            require(replay(game) == board, "Active game replay differs.")
            save(directory, state)
            moved += 1
            print(f"  Saved column {move['column']} | {elapsed:.3f}s | visited {move['nodes_visited']}", flush=True)
            if stop_after_moves is not None and moved >= stop_after_moves:
                return state
        completed += 1
        print(f"Game {index + 1} finished: {game['winner']}; winning depth {game['winning_depth']}; "
              f"{game['game_length']} moves", flush=True)
        if max_new_games is not None and completed >= max_new_games:
            return state
    validate_outputs(directory, measured=not custom)
    print((directory / "match_summary.txt").read_text(encoding="utf-8"))
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-new-games", type=int, help="Stop after this many additional completed games; rerun to resume.")
    args = parser.parse_args()
    if args.max_new_games is not None and args.max_new_games < 1:
        parser.error("--max-new-games must be positive")
    if args.validate_only:
        validate_outputs(ROOT / "results")
        print("PASS: 80 legal games, balanced starts, full move log and summary totals validated.")
    else:
        run_study(max_new_games=args.max_new_games)
