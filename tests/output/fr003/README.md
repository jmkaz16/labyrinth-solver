# FR-003 Marble detection and tracking - test evidence

Script: `tests/test_fr003.py`.
- `python tests/test_fr003.py -v`: FR-3.002 (simulation). FR-3.003 is skipped.
- `python tests/test_fr003.py -v --live [--camera N] [--seconds S]`: also FR-3.003 with the camera.

| Req. | Method | Evidence |
|---|---|---|
| FR-3.001 HSV detection + shape/size filter | I / A | No test (code review; detection rate in OR-001) |
| FR-3.002 Marble centre in board coordinates | T (simulation) | `fr3002_position.png` |
| FR-3.003 Tracking with noise filtering | T (camera) | `fr3003_static.png` (created by the `--live` run) |

## FR-3.002 - `fr3002_position.png`

**Test.** Real maze (photo `experiments/board_raw_20261207_142321.png` rectified) as the board plane, with the fixed camera and tilts of FR-2.004 (`tests/test_fr002.py`, camera 240 mm above the board). A 3D marble (16 mm) is drawn with its centre 12 mm below the homography plane (top of the walls), so the camera sees it shifted (parallax). 46 known positions spread over the corridors (whole marble on the floor, at least 20 mm apart), at 5 poses: level, pitch ±15°, roll ±15°. Real pipeline: `compute_homography` (tracked through the tilt), `warp_board`, `track_ball` with parallax correction, 8 frames per position.
**Pass.** Marble found at every position; mean error ≤ 1.0 mm and max error ≤ 2.0 mm at every pose (proposed limits: 2 mm = clearance per side, 16 mm marble in a 20 mm corridor).
**Picture.** One panel per pose. Green ring: real centre. Magenta: estimated centre. Line: error ×10.
**Result (13/12/2026).** Level: PASS (mean 0.16 mm, max 0.33 mm). Pitch/roll ±15°: FAIL (mean 2.9–3.1 mm, max 3.2–3.3 mm), same direction everywhere. Marble found at 46/46 positions in every pose.
**Cause (found with this test).** `ball_tracker.camera_geometry()` takes the nadir as the point where the camera optical axis meets the board plane. That is the foot of the perpendicular from the camera only when the board is level. With the board tilted 15° the two points are ~64 mm apart, and the parallax correction (marble centre 12 mm below the plane, camera 240 mm away) is off by ~64 × 12 / 240 ≈ 3.2 mm. With the exact nadir and height given to the tracker, the error drops to 0.15–0.25 mm mean at every pose (checked on the synthetic board). The error grows with the tilt (about 1 mm at 5°).

## FR-3.003 - `fr3003_static.png`

**Test.** Platform level, marble at rest in a corridor, no hands (5 s to get ready). 30 warm-up frames, then 10 s through the real pipeline (`apply_calibration`, `compute_homography`, `warp_board`, `track_ball`). Position without filter: `get_debug()["measured_px"]` (after parallax, before the alpha-beta filter). With filter: `track_ball` output.
**Pass.** Marble tracked; std of the filtered position ≤ 0.5 mm (proposed limit) and not higher than without filter.
**Picture.** Left: last rectified frame. Right: positions around their mean (±2 mm), grey without filter, blue with filter; red circle = limit.
**Code check (fake camera, not evidence).** Marble with 0.3 px jitter: std 0.165 mm without filter, 0.123 mm with filter → PASS.

## Checks that the tests can fail

- FR-3.002: detects the parallax error under tilt of the current tracker (see Cause); passes when the tracker gets the exact nadir and height.
- FR-3.003: pending the camera run.
