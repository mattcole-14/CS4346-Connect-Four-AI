"""Runner tests and validation of saved controlled-search results."""

import copy
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from connect_four import legal_moves
from experiments import (
    ROOT, load_results, run_experiments,
    source_fingerprint, validate_results,
)
from search import SearchResult, SearchStats
from test_positions import POSITIONS


def fake_search(board, depth, player, evaluate):
    """Fast test double; never used for real experiment results."""
    return SearchResult(
        move=legal_moves(board)[0],
        value=42,
        stats=SearchStats(
            nodes_visited=depth + 1,
            nodes_expanded=depth,
            cutoffs=0,
        ),
    )


class ExperimentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)

        with redirect_stdout(StringIO()):
            cls.rows = run_experiments(
                cls.directory,
                algorithms={
                    "Minimax": fake_search,
                    "Alpha-beta": fake_search,
                },
            )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_exact_coverage(self):
        self.assertEqual(len(self.rows), 48)
        counts = Counter(row["position"] for row in self.rows)

        self.assertEqual(
            counts,
            {position.name: 8 for position in POSITIONS},
        )
        self.assertEqual(
            {row["algorithm"] for row in self.rows},
            {"Minimax", "Alpha-beta"},
        )
        self.assertEqual(
            {row["depth"] for row in self.rows}, {4, 8}
        )
        self.assertEqual(
            {row["heuristic"] for row in self.rows}, {"H1", "H2"}
        )
        validate_results(self.rows)

    def test_measurements_and_csv_round_trip(self):
        loaded = load_results(
            self.directory / "controlled_search_results.csv"
        )
        self.assertEqual(loaded, self.rows)

        for row in loaded:
            self.assertGreater(row["nodes_visited"], 0)
            self.assertGreater(row["nodes_expanded"], 0)
            self.assertGreaterEqual(row["elapsed_seconds"], 0)
            self.assertGreaterEqual(row["cutoffs"], 0)

        validate_results(loaded)

    def test_text_contains_full_output_and_provenance(self):
        text = (
            self.directory / "controlled_search_results.txt"
        ).read_text(encoding="utf-8")

        self.assertIn("COMPLETE: 48 rows", text)
        self.assertIn(source_fingerprint(), text)

        for position in POSITIONS:
            self.assertIn(position.name, text)
            self.assertIn(position.expected_action, text)

    def test_missing_or_duplicate_rows_rejected(self):
        with self.assertRaises(ValueError):
            validate_results(self.rows[:-1])

        duplicate = copy.deepcopy(self.rows)
        duplicate[-1] = copy.deepcopy(duplicate[0])

        with self.assertRaises(ValueError):
            validate_results(duplicate)

    def test_algorithm_disagreement_rejected(self):
        for field in ("search_value", "selected_move"):
            rows = copy.deepcopy(self.rows)

            if field == "search_value":
                rows[1][field] += 1
            else:
                rows[1][field] = 2
                rows[1]["selected_column"] = 3
                rows[1]["action_satisfied"] = False

            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_results(rows)

    def test_invalid_measurements_rejected(self):
        for field, value in (
            ("nodes_expanded", -1),
            ("nodes_visited", 0),
            ("elapsed_seconds", float("nan")),
            ("cutoffs", -1),
        ):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value

            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    validate_results(rows)

    def test_mutating_search_rejected(self):
        def mutating_search(board, depth, player, evaluate):
            result = fake_search(board, depth, player, evaluate)
            board[0][0] = -board[0][0]
            return result

        originals = [
            position.build_board() for position in POSITIONS
        ]

        with tempfile.TemporaryDirectory() as directory:
            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(
                    RuntimeError, "mutated the board"
                ):
                    run_experiments(
                        directory,
                        algorithms={
                            "Minimax": mutating_search,
                            "Alpha-beta": fake_search,
                        },
                    )

        self.assertEqual(
            originals,
            [position.build_board() for position in POSITIONS],
        )


class SavedControlledResultsTests(unittest.TestCase):
    def test_actual_saved_results(self):
        csv_path = ROOT / "results" / "controlled_search_results.csv"
        text_path = ROOT / "results" / "controlled_search_results.txt"

        self.assertTrue(csv_path.is_file(), "Run py experiments.py first.")
        self.assertTrue(text_path.is_file(), "Missing text results.")

        rows = load_results(csv_path)
        validate_results(rows)

        text = text_path.read_text(encoding="utf-8")
        self.assertIn("COMPLETE: 48 rows", text)
        self.assertIn(
            source_fingerprint(),
            text,
            "Sources changed after the experiment run.",
        )


if __name__ == "__main__":
    unittest.main()