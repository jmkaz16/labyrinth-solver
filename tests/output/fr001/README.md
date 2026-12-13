# FR-001 Run set-up and start/goal definition - test evidence

Script: `tests/test_fr001.py` (`python tests/test_fr001.py -v`). Simulation only; hardware and camera runs to follow.

| Req. | Method | Evidence |
|---|---|---|
| FR-1.001 Goal known | I + D | No test (inspection and demonstration) |
| FR-1.002 Start identification | T | `fr1002_start_identification.png` |
| FR-1.003 | Removed | - |
| FR-1.004 Level at power-up / each run | I | No test (inspection) |

## FR-1.002 - `fr1002_start_identification.png`

**Setup.** 3 real photos of the empty board (2026-12-07), rectified as in `main.py`. A synthetic marble (round, colour inside `hsv_ranges.ball_green`) is drawn at each position. `main.Game` runs in tour mode without Arduino (`DryRunBridge`): marble shown for 15 frames, then SPACE. The real tracker of the repo is used.

**Cases.** One route per start: a→d, b→d, c→d.
- Should start: marble on the start of the route, and 20 px out of its gap.
- Should not start: marble on the other two starts, on the exit d, in the maze centre, in the maze 60 px from the start, on the return lane.

**Trials.** 5 per case (photo and ±3 px placement change), 120 in total.

**Pass criterion.** Every trial: the game starts and the message names the right start when the marble is on it; the game does not start anywhere else.

**Picture.** One panel per route (photo 14:23:21). Green circle: the game started in all trials. Red X: it never started. Yellow circle: start tolerance (`game.start_tolerance_px` = 40 px). Header green = PASS, red = FAIL, with trials passed.

**Result (13/12/2026).** PASS, 120/120 trials.

**Notes.**
- Applies to tour mode. In select mode the game starts with the marble anywhere: an approach leg first takes it to the chosen entrance (design choice in `main.py`).
- The test fails if the start tolerance is too wide (checked with 300 px: 7 cases fail).
