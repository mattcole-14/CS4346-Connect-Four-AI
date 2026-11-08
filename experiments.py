"""Run the 48 controlled Connect Four search experiments."""

import csv
import hashlib
import math
import platform
import sys
from itertools import product
from pathlib import Path
from time import get_clock_info, perf_counter

from connect_four import MAX, MOVE_ORDER, copy_board, legal_moves
from heuristics import heuristic_one, heuristic_two
from search import alpha_beta, minimax
from test_positions import POSITIONS


ROOT = Path(__file__).resolve().parent

DEPTHS = (4, 8)

ALGORITHMS = {
    "Minimax": minimax,
    "Alpha-beta": alpha_beta,
}

HEURISTICS = {
    "H1": heuristic_one,
    "H2": heuristic_two,
}

FIELDS = (
    "position",
    "player_to_move",
    "algorithm",
    "depth",
    "heuristic",
    "selected_move",
    "selected_column",
    "search_value",
    "nodes_expanded",
    "nodes_visited",
    "elapsed_seconds",
    "cutoffs",
    "expected_action",
    "expected_column",
    "action_satisfied",
)

INTEGER_FIELDS = (
    "depth",
    "selected_move",
    "selected_column",
    "search_value",
    "nodes_expanded",
    "nodes_visited",
    "cutoffs",
    "expected_column",
)


def source_fingerprint():
    """Identify the exact source used for these experiments."""
    digest = hashlib.sha256()

    for name in (
        "connect_four.py",
        "search.py",
        "heuristics.py",
        "test_positions.py",
        "experiments.py",
    ):
        digest.update(name.encode("utf-8"))
        digest.update((ROOT / name).read_bytes())

    return digest.hexdigest()


def load_results(path):
    """Read CSV results back into their original data types."""
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)

        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unexpected results CSV columns.")

        rows = []

        for raw in reader:
            row = dict(raw)

            for field in INTEGER_FIELDS:
                row[field] = int(row[field])

            row["elapsed_seconds"] = float(row["elapsed_seconds"])

            if row["action_satisfied"] not in ("True", "False"):
                raise ValueError("Invalid action_satisfied value.")

            row["action_satisfied"] = row["action_satisfied"] == "True"
            rows.append(row)

    return rows


def validate_results(rows):
    """Validate coverage, measurements, and algorithm agreement."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    positions = {position.name: position for position in POSITIONS}

    expected_keys = set(product(
        positions,
        DEPTHS,
        HEURISTICS,
        ALGORITHMS,
    ))

    require(len(rows) == 48, "Expected exactly 48 rows.")
    indexed = {}

    for row in rows:
        key = (
            row["position"],
            row["depth"],
            row["heuristic"],
            row["algorithm"],
        )
        require(key in expected_keys, f"Unexpected configuration: {key}")
        require(key not in indexed, f"Duplicate configuration: {key}")
        indexed[key] = row

        position = positions[row["position"]]
        board = position.build_board()

        expected_player = (
            "MAX" if position.player_to_move == MAX else "MIN"
        )
        require(
            row["player_to_move"] == expected_player,
            f"Incorrect player: {key}",
        )
        require(
            row["selected_move"] in legal_moves(board),
            f"Illegal selected move: {key}",
        )
        require(
            row["selected_column"] == row["selected_move"] + 1,
            f"Incorrect displayed column: {key}",
        )
        require(
            row["expected_column"] == position.expected_move + 1,
            f"Incorrect expected column: {key}",
        )
        require(
            row["expected_action"] == position.expected_action,
            f"Incorrect expected action: {key}",
        )
        require(
            row["action_satisfied"]
            == (row["selected_move"] == position.expected_move),
            f"Incorrect action result: {key}",
        )

        for field in (
            "nodes_expanded", "nodes_visited", "cutoffs",
        ):
            require(
                type(row[field]) is int and row[field] >= 0,
                f"Invalid {field}: {key}",
            )

        require(
            row["nodes_visited"] > row["nodes_expanded"] >= 1,
            f"Inconsistent node counts: {key}",
        )
        require(
            math.isfinite(row["elapsed_seconds"])
            and row["elapsed_seconds"] >= 0,
            f"Invalid elapsed time: {key}",
        )
        require(
            type(row["search_value"]) is int,
            f"Invalid search value: {key}",
        )

        if row["algorithm"] == "Minimax":
            require(row["cutoffs"] == 0, f"Baseline cutoff count: {key}")
        else:
            require(
                row["cutoffs"] <= row["nodes_expanded"],
                f"Inconsistent cutoff count: {key}",
            )

    require(set(indexed) == expected_keys, "Missing configurations.")

    for name, depth, heuristic in product(
        positions, DEPTHS, HEURISTICS
    ):
        baseline = indexed[(name, depth, heuristic, "Minimax")]
        pruned = indexed[(name, depth, heuristic, "Alpha-beta")]

        require(
            (baseline["selected_move"], baseline["search_value"])
            == (pruned["selected_move"], pruned["search_value"]),
            f"Algorithm disagreement: {name}, depth {depth}, {heuristic}",
        )

        for field in ("nodes_expanded", "nodes_visited"):
            require(
                pruned[field] <= baseline[field],
                f"Alpha-beta used more {field}: "
                f"{name}, depth {depth}, {heuristic}",
            )


def run_experiments(output_dir=None, algorithms=None):
    """Execute all configurations sequentially and save full results.

    algorithms is injectable for fast runner tests. Normal execution
    always uses the real Minimax and alpha-beta implementations.
    """
    output_dir = (
        ROOT / "results" if output_dir is None else Path(output_dir)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    algorithms = ALGORITHMS if algorithms is None else algorithms

    if set(algorithms) != set(ALGORITHMS):
        raise ValueError("Both Minimax and Alpha-beta are required.")

    csv_path = output_dir / "controlled_search_results.csv"
    text_path = output_dir / "controlled_search_results.txt"

    originals = {
        position.name: position.build_board()
        for position in POSITIONS
    }

    rows = []
    paired = {}

    with (
        csv_path.open("w", newline="", encoding="utf-8") as csv_file,
        text_path.open("w", newline="", encoding="utf-8") as text_file,
    ):
        clock = get_clock_info("perf_counter")

        metadata = (
            "Controlled Connect Four search experiments",
            "Status: incomplete until COMPLETE appears at the end",
            f"Source SHA-256: {source_fingerprint()}",
            f"Python: {sys.version.replace(chr(10), ' ')}",
            f"OS: {platform.platform()}",
            f"Machine: {platform.machine()}",
            f"Processor: {platform.processor() or 'not reported'}",
            f"Timer: perf_counter; resolution={clock.resolution}",
            f"MOVE_ORDER, internal columns: {MOVE_ORDER}",
            "selected_move uses 0-6; selected_column uses 1-7.",
            "action_satisfied means the documented expected column was selected.",
            "Node counts exclude work performed inside heuristic evaluation.",
            "Cutoffs count alpha >= beta events, not skipped nodes.",
            "Each configuration is measured once; times may vary between runs.",
            "",
        )

        for line in metadata:
            text_file.write(line + "\n")

        csv_writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
        text_writer = csv.DictWriter(
            text_file, fieldnames=FIELDS, delimiter="\t"
        )

        csv_writer.writeheader()
        text_writer.writeheader()
        csv_file.flush()
        text_file.flush()

        # Complete depth 4 before starting the more expensive depth 8.
        for depth in DEPTHS:
            for position in POSITIONS:
                for heuristic_name, evaluate in HEURISTICS.items():
                    for algorithm_name in ALGORITHMS:
                        number = len(rows) + 1
                        label = (
                            f"{position.name} | {algorithm_name} | "
                            f"depth {depth} | {heuristic_name}"
                        )
                        print(f"[{number}/48] START {label}", flush=True)

                        original = originals[position.name]
                        before = copy_board(original)
                        board = copy_board(original)

                        start = perf_counter()
                        result = algorithms[algorithm_name](
                            board,
                            depth,
                            position.player_to_move,
                            evaluate=evaluate,
                        )
                        elapsed = perf_counter() - start

                        if board != before or original != before:
                            raise RuntimeError(
                                f"Search mutated the board: {label}"
                            )

                        if result.move not in legal_moves(original):
                            raise RuntimeError(
                                f"Search returned an illegal move: {label}"
                            )

                        row = {
                            "position": position.name,
                            "player_to_move": (
                                "MAX"
                                if position.player_to_move == MAX
                                else "MIN"
                            ),
                            "algorithm": algorithm_name,
                            "depth": depth,
                            "heuristic": heuristic_name,
                            "selected_move": result.move,
                            "selected_column": result.move + 1,
                            "search_value": result.value,
                            "nodes_expanded": result.stats.nodes_expanded,
                            "nodes_visited": result.stats.nodes_visited,
                            "elapsed_seconds": elapsed,
                            "cutoffs": result.stats.cutoffs,
                            "expected_action": position.expected_action,
                            "expected_column": position.expected_move + 1,
                            "action_satisfied": (
                                result.move == position.expected_move
                            ),
                        }

                        # Persist each completed measurement immediately.
                        csv_writer.writerow(row)
                        text_writer.writerow(row)
                        csv_file.flush()
                        text_file.flush()
                        rows.append(row)

                        key = (position.name, depth, heuristic_name)

                        if algorithm_name == "Minimax":
                            paired[key] = (result.move, result.value)
                        elif paired[key] != (result.move, result.value):
                            raise RuntimeError(
                                f"Minimax/alpha-beta disagree: {label}"
                            )

                        print(
                            f"  DONE column={result.move + 1} "
                            f"value={result.value} "
                            f"expanded={result.stats.nodes_expanded} "
                            f"visited={result.stats.nodes_visited} "
                            f"seconds={elapsed:.6f} "
                            f"cutoffs={result.stats.cutoffs} "
                            f"expected={row['action_satisfied']}",
                            flush=True,
                        )

        for position in POSITIONS:
            if originals[position.name] != position.build_board():
                raise RuntimeError("An original position changed.")

        validate_results(rows)

        # Confirm the serialized CSV also passes validation.
        validate_results(load_results(csv_path))

        satisfied = sum(row["action_satisfied"] for row in rows)
        summary = (
            f"COMPLETE: 48 rows; 24 matching algorithm pairs; "
            f"expected column selected in {satisfied}/48 runs."
        )
        text_file.write("\n" + summary + "\n")
        print(summary, flush=True)

    return rows


if __name__ == "__main__":
    run_experiments()