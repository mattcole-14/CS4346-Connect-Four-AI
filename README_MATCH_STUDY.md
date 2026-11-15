# Match study commands

Place `match_runner.py` and `test_match_runner.py` beside the existing
`connect_four.py`, `search.py`, and `heuristics.py`. No existing sources or
controlled-search results need to change.

## Test the orchestration

```powershell
py -m unittest -v test_match_runner.MatchRunnerTests
```

These tests run simulated games in disposable temporary folders. Their
measurements are not study results. One additional test exercises the real
search interfaces on a near-full board.

## Execute the measured study

```powershell
py match_runner.py
```

Or run a manageable batch:

```powershell
py match_runner.py --max-new-games 1
```

Rerun either command to resume. A completed study is validated without any
repeated searches. Run only one copy at a time. Keep the source files,
Python version, and computer unchanged while resuming.

After every returned move, the authoritative `results/match_checkpoint.json`
is replaced atomically. Derived CSV/text outputs are replaced atomically
afterward. If the process is interrupted during a search, only that unfinished
search must be repeated. The original 48-run outputs are never opened for writing.

All 80 games are searched independently. There is no caching across games,
random opening, random tie-breaking, baseline substitution, or reduced depth.
The schedule is Minimax/H1, Minimax/H2, Alpha-beta/H1, Alpha-beta/H2, with
20 games per pairing. Odd games within each pairing assign depth 8 to MAX/X;
even games assign depth 4 to MAX/X. Every game starts empty with MAX/X moving
first. Deterministic repetitions are expected. Elapsed time is not deterministic.

## Files

- `match_results.csv`: completed game records, move sequence, final board,
  winner, winning depth and aggregate search counts/time.
- `full_game_log.csv`: one row per completed move, with depth, player, column,
  returned value, nodes, cutoffs and elapsed search seconds. It also includes
  saved moves of the current unfinished game.
- `match_summary.csv`: overall and starting-depth splits for each pairing.
- `match_summary.txt`: the same summary in readable form, with provenance.
- `match_checkpoint.json`: complete progress and source/environment identity.

Move sequences and columns use 1-7. Final board JSON lists the bottom row
first; cells use MAX=1, MIN=-1, EMPTY=0. `winning_depth` is blank/null for a draw.
Node counters cover recursive search, excluding heuristic-internal work;
cutoffs count bound-trigger events. Timing covers the search call only.

`INCOMPLETE` summaries are provisional. An 80-game `COMPLETE` summary is
required before reporting final totals.

## Validate and save final test evidence

```powershell
py match_runner.py --validate-only
cmd /c "py -m unittest -v test_connect_four test_search test_heuristics test_alphabeta test_named_positions test_experiments test_match_runner > results\match_experiment_tests.txt 2>&1"
Get-Content results\match_experiment_tests.txt
Get-Content results\match_summary.txt
```

The saved-study test is skipped before a checkpoint exists. Once a study is
started, that test fails until all 80 measured games are complete and their
exports agree with the checkpoint. Final validation replays every recorded
move; it does not rerun searches. It checks the source/environment fingerprint,
game schedule, balanced starting depths, terminal outcomes, game lengths,
instrumentation, all exports and summary totals.

Preserve the checkpoint with the logs so the provenance and final-results
tests remain reproducible. Do not edit it manually.

## Commit after final validation

```powershell
git add match_runner.py test_match_runner.py README_MATCH_STUDY.md results/match_checkpoint.json results/match_results.csv results/full_game_log.csv results/match_summary.csv results/match_summary.txt results/match_experiment_tests.txt
git commit -m "Add and validate 80-game computer match study"
git push
```
