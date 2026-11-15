"""Fast orchestration tests; real saved study is validated when present."""

import copy
import csv
import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from connect_four import MAX, MIN, apply_move, create_board, legal_moves
from search import SearchResult, SearchStats
from match_runner import (
    ROOT, PAIRINGS, SEARCHES, HEURISTICS, artifacts, finish, outcome,
    provenance, replay, run_study, schedule, summary_rows,
    validate_outputs, validate_state,
)


def fake_search(board, depth, player, evaluate):
    """Orchestration only: never used for measured output."""
    return SearchResult(legal_moves(board)[0], 0, SearchStats(2, 1, 0))


FAKES = {name: fake_search for name in SEARCHES}


def ignore_times(state):
    state = copy.deepcopy(state)
    for game in state['games']:
        for move in game['moves']:
            move['elapsed_seconds'] = 0.0
    return state


class MatchRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temporary.name)
        with redirect_stdout(io.StringIO()):
            cls.state = run_study(cls.directory, searches=FAKES)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_exact_schedule_and_balanced_alternation(self):
        planned = schedule()
        self.assertEqual(len(planned), 80)
        self.assertEqual(len(PAIRINGS), 4)
        self.assertEqual([g['game_number'] for g in planned], list(range(1, 81)))
        for pairing in PAIRINGS:
            group = [g for g in planned if (g['algorithm'], g['heuristic']) == pairing]
            self.assertEqual(len(group), 20)
            self.assertEqual([g['starting_depth'] for g in group], [8, 4] * 10)
            self.assertEqual(Counter(g['starting_depth'] for g in group), {8: 10, 4: 10})
            self.assertTrue(all(g['starting_symbol'] == 'X' and g['starting_player'] == 'MAX' for g in group))

    def test_eighty_legal_games_and_winners(self):
        validate_state(self.state, complete=True)
        for game in self.state['games']:
            board = replay(game)
            self.assertEqual(outcome(board), game['winner'])
            self.assertEqual(board, game['final_board'])
            self.assertEqual(game['game_length'], len(game['moves']))
            self.assertTrue(7 <= game['game_length'] <= 42)
            self.assertIn(game['winner'], ('MAX', 'MIN', 'DRAW'))

    def test_csv_logs_and_summary_totals(self):
        state = validate_outputs(self.directory, measured=False)
        with (self.directory / 'match_results.csv').open(newline='', encoding='utf-8') as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 80)
        with (self.directory / 'full_game_log.csv').open(newline='', encoding='utf-8') as source:
            moves = list(csv.DictReader(source))
        self.assertEqual(len(moves), sum(g['game_length'] for g in state['games']))
        for game, row in zip(state['games'], rows):
            self.assertEqual(json.loads(row['move_sequence']), [m['column'] for m in game['moves']])
            self.assertEqual(json.loads(row['final_board']), game['final_board'])
        for s in summary_rows(state):
            group = [g for g in state['games'] if (g['algorithm'], g['heuristic']) == (s['algorithm'], s['heuristic'])
                     and (s['starting_depth'] == 'ALL' or g['starting_depth'] == s['starting_depth'])]
            self.assertEqual(s['games'], len(group))
            self.assertEqual(s['depth8_wins'], sum(g['winning_depth'] == 8 for g in group))
            self.assertEqual(s['depth4_wins'], sum(g['winning_depth'] == 4 for g in group))
            self.assertEqual(s['draws'], sum(g['winner'] == 'DRAW' for g in group))
            self.assertEqual(s['games'], s['depth8_wins'] + s['depth4_wins'] + s['draws'])
            self.assertEqual(s['average_game_length'], sum(g['game_length'] for g in group) / len(group))

    def test_resume_reproducibility_and_no_repeat_searches(self):
        with tempfile.TemporaryDirectory() as directory:
            with redirect_stdout(io.StringIO()):
                partial = run_study(directory, searches=FAKES, stop_after_moves=3)
                self.assertEqual(len(partial['games'][0]['moves']), 3)
                resumed = run_study(directory, searches=FAKES)
            self.assertEqual(ignore_times(resumed), ignore_times(self.state))

            def forbidden(*args, **kwargs):
                raise AssertionError('Completed games were searched again.')

            with redirect_stdout(io.StringIO()):
                again = run_study(directory, searches={name: forbidden for name in SEARCHES})
            self.assertEqual(again, resumed)

    def test_wrong_depth_illegal_move_and_false_winner_rejected(self):
        for field, value in (('column', 8), ('player', 'MIN'), ('depth', 4), ('nodes_visited', 0)):
            state = copy.deepcopy(self.state)
            state['games'][0]['moves'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_state(state, complete=True)
        state = copy.deepcopy(self.state)
        state['games'][0]['winner'] = 'DRAW'
        with self.assertRaises(ValueError):
            validate_state(state, complete=True)

    def test_draw_path_and_no_moves_after_terminal(self):
        columns = [6,5,6,5,3,5,1,3,4,1,3,6,0,6,0,1,0,6,1,1,3,3,4,1,5,3,4,5,5,2,2,2,2,4,6,2,2,0,0,0,4,4]
        game = dict(schedule()[0], moves=[])
        for i, column in enumerate(columns):
            game['moves'].append({'ply': i + 1, 'player': 'MAX' if i % 2 == 0 else 'MIN',
                                 'depth': 8 if i % 2 == 0 else 4, 'column': column + 1,
                                 'search_value': 0, 'nodes_expanded': 1, 'nodes_visited': 2,
                                 'cutoffs': 0, 'elapsed_seconds': 0.0})
        board = replay(game)
        finish(game, board)
        self.assertEqual(game['winner'], 'DRAW')
        self.assertIsNone(game['winning_depth'])
        validate_state({'metadata': provenance(True), 'games': [game]})
        game['moves'].append(dict(game['moves'][-1], ply=43))
        with self.assertRaisesRegex(ValueError, 'after game ended'):
            replay(game)

    def test_min_win_maps_to_second_players_depth(self):
        game = dict(schedule()[0], moves=[])
        for i, column in enumerate([0, 6, 1, 6, 0, 6, 1, 6]):
            game['moves'].append({'ply': i + 1, 'player': 'MAX' if i % 2 == 0 else 'MIN',
                                 'depth': 8 if i % 2 == 0 else 4, 'column': column + 1,
                                 'search_value': 0, 'nodes_expanded': 1, 'nodes_visited': 2,
                                 'cutoffs': 0, 'elapsed_seconds': 0.0})
        finish(game, replay(game))
        self.assertEqual(game['winner'], 'MIN')
        self.assertEqual(game['winning_symbol'], 'O')
        self.assertEqual(game['winning_depth'], 4)
        validate_state({'metadata': provenance(True), 'games': [game]})

    def test_mutating_or_illegal_search_rejected(self):
        def mutate(board, depth, player, evaluate):
            board[0][0] = MAX
            return fake_search(board, depth, player, evaluate)

        def illegal(*args, **kwargs):
            return SearchResult(7, 0, SearchStats(2, 1, 0))

        for search in (mutate, illegal):
            with tempfile.TemporaryDirectory() as directory:
                with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    run_study(directory, searches={name: search for name in SEARCHES})

    def test_mode_and_fingerprint_guards(self):
        with self.assertRaisesRegex(ValueError, 'mode changed'):
            validate_outputs(self.directory, measured=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'match_checkpoint.json'
            state = copy.deepcopy(self.state)
            state['metadata']['source_sha256'] = 'changed'
            path.write_text(json.dumps(state), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'checkpoint preserved'):
                run_study(directory, searches=FAKES)

    def test_missing_game_and_tampered_export_rejected(self):
        state = copy.deepcopy(self.state)
        state['games'].pop()
        with self.assertRaises(ValueError):
            validate_state(state, complete=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'match_checkpoint.json').write_text(json.dumps(self.state), encoding='utf-8')
            for name, content in artifacts(self.state).items():
                (path / name).write_text(content, encoding='utf-8', newline='')
            (path / 'match_summary.txt').write_text('incorrect totals', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'does not match checkpoint'):
                validate_outputs(path, measured=False)

    def test_real_search_interfaces_on_last_move(self):
        columns = [6,5,6,5,3,5,1,3,4,1,3,6,0,6,0,1,0,6,1,1,3,3,4,1,5,3,4,5,5,2,2,2,2,4,6,2,2,0,0,0,4]
        board = create_board()
        for i, column in enumerate(columns):
            apply_move(board, column, MAX if i % 2 == 0 else MIN)
        for search in SEARCHES.values():
            for evaluate in HEURISTICS.values():
                for depth in (4, 8):
                    result = search(board, depth, MIN, evaluate=evaluate)
                    self.assertEqual((result.move, result.value), (4, 0))


class SavedMatchResultsTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / 'results' / 'match_checkpoint.json').exists(), 'Real 80-game study has not been run yet.')
    def test_actual_measured_study(self):
        validate_outputs(ROOT / 'results', measured=True)


if __name__ == '__main__':
    unittest.main()
