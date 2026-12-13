# FR-004 Route determination - test evidence

Script: `tests/test_fr004.py` (`python tests/test_fr004.py -v`). Simulation on the real maze (`experiments/board_raw_20261207_142321.png` rectified). Route checks reused from `tests/test_astar.py`; rejection checks as in `tests/test_main.py`.

| Req. | Method | Evidence |
|---|---|---|
| FR-4.001 Internal or external route | D | No test (demonstration) |
| FR-4.002 Graph search < 5 s | T | Console output |
| FR-4.003 Ordered waypoints | A/T | `fr4003_waypoints.png` |
| FR-4.004 Reject invalid routes, tell the user | T | `fr4004_invalid_routes.png` |

Routes tested: a, b, c → d through the maze and d → a, b, c along the return lane (`astar.plan_route`).

## FR-4.002

**Test.** Each route planned 10 times; time of `plan_route` (A* on the 132×128 grid).
**Pass.** Every run < 5 s.
**Result (13/12/2026).** PASS. Maze: 8.6–11.4 ms mean, 12.8 ms max. Return: 2.8–3.7 ms mean, 4.5 ms max.

## FR-4.003 - `fr4003_waypoints.png`

**Test.** For each route: every waypoint on a free cell (`all_free`); consecutive waypoints are 8-neighbours with no wall corner cut, i.e. an ordered, continuous list (`continuity_errors`); first and last waypoints at the start and goal gaps (`ends_ok`); maze routes inside the maze, return routes outside it (`zone_errors`).
**Pass.** All checks, all routes.
**Picture.** Left: maze routes (magenta). Right: return routes (orange). Grey: blocked in both grids.
**Result (13/12/2026).** PASS. 154–260 waypoints per route, 0 errors.

## FR-4.004 - `fr4004_invalid_routes.png`

**Test.** Invalid routes given to `main.Game.set_route`:
- wrong door lists: unknown door (`a, x`), same door twice (`a, a`), one door only (`a`);
- impossible routes, made with an extra wall drawn on the real maze: exit d closed (`a-d`, `b-d`, `c-d`), start a closed (`a-d`), return lane cut (`a-d-b`, `c-d-a`).

**Pass.** 100 % rejected: `set_route` returns False, the game stays in SELECT, the message `route rejected: ...` is shown (HUD) and logged. Control: the same routes on the clean board are accepted.
**Picture.** One panel per blocked board. Yellow: the extra wall (red inside the maze, blue across the return lane).
**Result (13/12/2026).** PASS, 9/9 rejected with message; controls accepted.
**Note.** The system takes a route as a list of doors and plans the path itself, so a route "crossing a wall" cannot be given directly; the test makes routes impossible by adding walls instead.
