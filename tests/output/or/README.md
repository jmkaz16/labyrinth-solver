# Operational requirements - test evidence

Script: `tests/test_or.py`. Reads the run logs of `main.py` (FR-8.002, `logs/run_*.csv`), so it needs real runs with the camera and the platform; skipped if there are no logs.
- `python tests/test_or.py -v`: every log in `logs/`.
- `python tests/test_or.py -v --logs <folder or CSV files>`: other logs.

| Req. | Method | Evidence |
|---|---|---|
| OR-001 Detection in 100 % of the frames | T | `or_results.png` (left) + console |
| OR-002 ≥ 80 % success, ≥ 5 runs per start | T | `or_results.png` (right) + console |

## OR-001

**Measure.** Frames with the marble found (`found` = 1) / all frames while playing (states PLAYING and RETURN), from the logs. Event rows are not counted.
**Pass.** 100 %. If not met, the measured rate is printed (total and per log) with the times of the first missed frames.

## OR-002

**Measure.** One game = from the event `-> PLAYING: leg 1/N` to `END_GAME`. Start = start door of the first maze leg. Success = `route done`; `aborted`, `cancelled` or a game not finished when the log ends = failure.
**Pass.** ≥ 5 games from each start (a, b, c; ≥ 15 in total) and success rate ≥ 80 %. Rate per start and failure causes are printed.

## Picture `or_results.png`

Left: detection rate per log. Right: success rate per start (number of games in brackets). Green = meets the criterion, red = not; red line = criterion.

## Code check (simulated logs, not evidence)

Logs made with `main.Game` (6 games a, b, c, a, b, c with 3 frames without marble each, 1 game aborted with ESC): OR-001 99.31 % (18 frames missed) → FAIL with the rate shown; OR-002 6/7 = 86 %, a 2/3, b 2/2, c 2/2 → FAIL (fewer than 5 games per start).
