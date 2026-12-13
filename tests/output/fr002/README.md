# FR-002 Labyrinth perception - test evidence

Script: `tests/test_fr002.py`.
- `python tests/test_fr002.py -v`: FR-2.002, FR-2.003, FR-2.004 (simulation). FR-2.001 is skipped.
- `python tests/test_fr002.py -v --live [--camera N] [--seconds S]`: also FR-2.001 with the camera.

**Simulated board = the real maze.** `experiments/board_raw_20261207_142321.png` (empty board) is rectified once and used as the texture of the board plane in every simulated camera scene.

| Req. | Method | Evidence |
|---|---|---|
| FR-2.001 Colour image, whole board, 30 fps | I + T (camera) | `fr2001_camera.png` (created by the `--live` run) |
| FR-2.002 Image → board calibration | T (simulation) | `fr2002_calibration.png` |
| FR-2.003 Grid: corridors vs walls | T (simulation) | `fr2003_grid.png` |
| FR-2.004 Mapping valid over the tilt range | T (simulation) | `fr2004_tilt.png` |

## FR-2.001 - `fr2001_camera.png`

**Test.** 30 warm-up frames, then 10 s of frames from `utils.open_camera`, with a timestamp per frame.
**Pass.** Mean fps ≥ 30; every frame is a 1280×720 colour image; the 4 red maze corners are found at least 5 px inside the image (whole board in view).
**Picture.** Left: last frame with the red maze corners (green). Right: fps of every frame; red line = 30 fps.

## FR-2.002 - `fr2002_calibration.png`

**Test.** Camera views of `tests/test_homography.py` with a known camera→board transform, applied to the real maze: base view, camera turned 90°, board turned 35°, platform tilted, board shifted. Known points: a 20 mm grid over the red maze square (132 points). Each point goes to the camera image with the true transform and back to the board with the H of `homography.compute_homography`.
**Pass.** Max reprojection error ≤ 1.0 mm in every scene (proposed limit).
**Picture.** One panel per scene, rectified with the computed H. Dot: known point (green ≤ limit, red > limit). Magenta line: error vector ×20.
**Result (13/12/2026).** PASS. Max 0.27–0.77 mm, mean 0.11–0.37 mm.

## FR-2.003 - `fr2003_grid.png`

**Test.** Reuses `tests/test_map_builder.py`.
- Real maze seen by the level camera of FR-2.004 → `compute_homography` → `warp_board` → `map_builder`. Reference: the red walls of the texture. Every red wall pixel must fall on an obstacle cell, and every cell on the centre line of the corridors (medial axis of the floor, > 9 mm from the walls; 651 cells) must be free.
- 3 real photos (2026-12-07): `check_map` checks 4–8 (maze square, 4 gaps, grid format and free floor, maze/return separation, gaps connected).

**Pass.** 100 % walls and 100 % centre line. Real photos: all checks.
**Picture.** Green: free maze cell. Orange: free return-lane cell. Grey: obstacle (inflated walls). Letters: gaps found.
**Result (13/12/2026).** Real maze via the camera: PASS (100 % / 100 %). Photos 13:18:59 and 14:23:21: PASS (5/5). Photo 13:19:03: FAIL (3/5), wrong rectification since the homography update of 13/12 (commit 2dc4b6a), which adds 2 false gaps on the right wall and breaks the return lane. Not a map_builder fault.
**Note.** A pale pink fringe of some walls (saturation ~66, `wall_inner_red.s_min` = 65) is sometimes taken as wall, which makes that wall up to ~7 px wider in the grid. The corridor centre lines stay free.

## FR-2.004 - `fr2004_tilt.png`

**Test.** The real maze is tilted in 3D in front of a fixed pinhole camera (`camera.camera_matrix`, 240 mm above the board, as in `docs/architecture.md`). Sequence: level → pitch +15° → level → pitch −15° → roll +15° → roll −15° (`control.max_tilt_deg`), one frame per degree, `compute_homography` on every frame (tracking, as in `main.py`). Control points: the 30 strongest corners and tips of the red walls (top of the walls = homography plane), not the 4 outer corners. At each extreme they are measured on the rectified image by sub-pixel template matching of a 25×25 px patch of the texture, and compared with their position in the texture.
**Pass.** Max error ≤ 1.0 mm at every pose (proposed limit: half of the 2 mm clearance per side between a 16 mm marble and a 20 mm corridor). The tilted poses must come from tracking (H recomputed every frame).
**Picture.** One panel per pose, rectified with the H of that frame. Green ring: real position. Magenta: measured position. Line: error ×20.
**Result (13/12/2026).** PASS. Max 0.27–0.52 mm, mean 0.12–0.36 mm.
**Limits of the simulation.** The board is a flat picture (the photo already shows the walls in perspective; no real wall height, floor parallax or lens distortion). Rotation about the board centre (`PIVOT_BELOW_MM` = 0). Camera height 240 mm (`CAMERA_HEIGHT_MM`); the requirement says 20 cm.

## Checks that the tests can fail

- FR-2.001 (fake camera): 24 fps → fps check fails; grey frames → colour and board-in-view checks fail.
- FR-2.002: H with one corner moved 5 px → max error 2.2–2.6 mm, all scenes fail.
- FR-2.003: wall inflation 25 px → 95.9 % of the centre line free; 30 px → 27.5 %; both fail.
- FR-2.004: H of the level board kept for every frame (not recomputed) → mean error 3.7–4.4 mm at the tilted poses, some points not found, fails.
