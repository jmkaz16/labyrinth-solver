# Robotic Labyrinth — System Architecture & Interface Contract

"PC" refers to the host running `solver/` (a laptop or a Raspberry Pi). "Arduino" refers to the Arduino UNO + PCA9685 running `firmware/`.

## Overview

```
USB camera (1280x720)
   │  apply_calibration ─ compute_homography (4 red maze corners) ─ warp_board
   ▼
rectified canvas 640x661 px
   ├─ INIT, empty board ─► map_builder: maze grid + return grid ─► door_selector: doors a–d
   ├─ SELECT ───────────► door_selector (finger pointing) or game.tour ─► A* route (legs)
   └─ PLAYING / RETURN, 30 Hz:
        track_ball ─► get_next_target (A* path) ─► compute_tilt ─► SerialBridge.send_tilt
                                                                          │ "<pitch,roll>\n" (integer units)
                                                                          ▼
                                              Arduino: tiltSmooth on 6 servos, replies "K", 250 ms watchdog
```

All positions exchanged between PC modules are **pixels `(x, y)` of the rectified canvas**. Every call from `main.py` to another module goes through the small "Interfaces" section of `main.py`, so a signature change only needs to be fixed there.

---

## Coordinate System, Units & Sign Conventions

- **Board orientation reference** (canonical top-down camera view):

  ![Labyrinth Orientation](imgs/labyrinth.jpeg)

  - The **canvas top is the platform FRONT**: the side of the red maze with the 3 entrances.
  - **Forward (`-Y`, top edge):** a forward tilt lowers the top edge (`pitch > 0`) and rolls the marble toward `-Y`. Lowering the bottom (rear) edge rolls it toward `+Y` (`pitch < 0`).
  - **Left / Right (`-X` / `+X`):** lowering the left edge (`roll < 0`) rolls the marble toward `-X`; lowering the right edge (`roll > 0`) rolls it toward `+X`.

- **Rectified canvas (post-homography):** origin `(0, 0)` at the top-left corner, `+X` right (`0`–`640 px`), `+Y` down (`0`–`661 px`), scale `2.6915 px/mm`.

- **Doors.** The red maze frame has 4 gaps, the only possible entrances and exits, named in canvas order (top to bottom, left to right):

  | Door | Side | Approx. position (px) |
  | :--- | :--- | :--- |
  | `a` | front (top), left | `(130, 83)` |
  | `b` | front (top), centre | `(345, 83)` |
  | `c` | front (top), right | `(548, 83)` |
  | `d` | back (bottom) | `(355, 578)` |

  `config doors.positions_px` holds the nominal positions. At INIT they are snapped to the gaps that `map_builder.find_openings` really finds (within `doors.match_px`). `astar.plan_route` names the same gaps `A`–`D`, case-insensitive.

- **Actuation units.**
  - The **PC control side** (`pid.compute_tilt`) works in **real board tilt degrees** (`float`), clamped to `[-control.max_tilt_deg, +max_tilt_deg]` (15°).
  - The **serial frames** carry **integer platform units in `[-90, +90]`**. `SerialBridge` converts them as `units = round(deg × serial.units_per_deg)`, clamped, with the pitch sign flipped (see below). `units_per_deg` must be measured on the real platform. In the firmware, ±90 units equal `MAX_TILT` (40°) of servo deflection.

- **Physical sign mapping (image ↔ platform):** *(checked on the platform, 2026-12-13)*
  - Toward `+X` (right) → `roll > 0`; toward `-X` → `roll < 0`.
  - Toward `+Y` (down / rear) → `pitch < 0`; toward `-Y` (up / front) → `pitch > 0`.
  - The firmware uses the opposite pitch sign (`pitch < 0` lowers the front, the 3 entrances), so `SerialBridge.send_tilt` flips the pitch. Roll is not changed.

---

## Physical Layout (Fixed External Camera Rig)

- The USB camera is fixed to the central column of a tripod, pointing straight down at the centre of the labyrinth, about **24 cm** above the board. The tripod legs stay out of the field of view.
- The camera does not move with the platform, so the homography is **recomputed every frame** from features of the board itself. No ArUco or other fiducial markers are used.
- The field of view must keep the 4 outer corners of the red maze visible at every tilt.
- `solver/vision/board_guide.py` is an optional tool for placing the board. It draws the target position on the live image and tells how to move or rotate the board. Run it on its own (`python solver/vision/board_guide.py`) or with `main.py --guide`.

---

## Board Geometry & Vision

### Board

- Outer board: **`222.92 mm × 230.87 mm`** (X × Y), `20 mm` corridors, `5 mm` walls (`board.wall_thickness_mm`), walls `20 mm` high (`tracker.wall_height_mm`).
- **Inner maze (A\*):** red walls (`wall_inner_red`). **Outer return lane:** white or grey floor between the red maze square and the dark blue outer walls (`wall_outer_blue`).
- **Marble:** **Ø 16 mm, green and glossy** (`hsv_ranges.ball_green`), radius `board.ball_radius_px: 22` on the canvas.

### Homography (`solver/vision/homography.py`)

- **Camera capture:** `1280 × 720 px` at 30 fps. On Windows `open_camera` uses Media Foundation: with DirectShow this camera ignores MJPG and sends YUY2, which is only 10 fps at this size. `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` (set before importing cv2) makes it open in about 1 s instead of 19 s. Lens distortion is removed with `camera.camera_matrix` and `camera.dist_coeffs` (from `tools/calibrate_lens.py`).
- **Plane:** the **top of the red maze walls**. Its 4 points are the **4 outer corners of the red maze rectangle**, found in the image and mapped to `board.red_corner_dst_px` (clockwise from top-left, from the STL):

  | Corner | Canvas px |
  | :--- | :--- |
  | TL | `(79.2, 78.5)` |
  | TR | `(620.0, 78.5)` |
  | BR | `(620.0, 581.8)` |
  | BL | `(79.2, 581.8)` |

  `board.aruco_dst_pts` (`(20,20)`–`(620,641)`) is no longer a homography target. It only defines the board outline on the canvas (valid region, optional `aruco_mask`).
- **Corner search:**
  1. Red mask: keep the large red blobs (`homography.min_blob_ratio`), plus small red blobs close to them (glare can split a wall).
  2. Take the convex hull and its 4 extreme corners.
  3. Refine each corner from the hull edges.
  4. Apply `homography.corner_rotation` (multiples of 90°) to fix the board orientation.
- **Tracking:** once found, each corner is searched only in a `homography.search_window_px` window around its last position (status `tracked`). If that fails, a full search is run (`full`). If both fail, the last `H` is kept (`held`).
- **Parallax:** because the plane is the top of the walls, the marble (whose top is lower) appears shifted toward the camera nadir. `ball_tracker` corrects this when `tracker.parallax_correction` is true.

### Occupancy grids (`solver/vision/map_builder.py`)

Built **once in INIT** from the rectified image of the **empty board**: no marble and no hands. `main.py` averages `game.reference_frames` frames.

- **Cells:** `5 × 5 px` (`grid_cell_px`), shape **`(132, 128)`**, indexed `grid[row_y, col_x]`. `0` = free, `1` = obstacle (already inflated).
- **Maze grid** (`build_occupancy_grid`): only the red maze square is free. Walls are inflated by `board.wall_inflation_px` (**20 px**), and everything outside the maze square is an obstacle, so A\* never cuts through the return lane.
- **Return grid** (`build_return_grid`): only the outer lane plus the door gaps of the red frame are free.
  - The lane floor must be white or grey: saturation of `floor_white`, brightness `≥ board.return_floor_v_min` (80).
  - Walls are inflated by `board.return_inflation_px` (**15 px**). The lane is only about 35–43 px wide at its narrowest, so 20 px would close it.
  - The outer limit is the convex envelope of the red and blue walls.
  - The outer wall is also drawn from its known position (`board.outer_wall_px`), because strong light hides parts of the blue line and the lane was cut there.
- **Openings** (`find_openings`): gaps of the red frame at least one marble wide, ordered top to bottom and left to right.

### Marble tracking (`solver/vision/ball_tracker.py`)

Runs at 30 Hz in WAIT_START, PLAYING and RETURN, only inside `valid_mask` (`default_valid_mask(config)` is the board outline).

1. **Mask:** HSV `ball_green`, but the V minimum is lowered to `min(v_min, tracker.shadow_v_min)` (**60**). The marble keeps its hue and saturation in the shadow of a wall or a hand, while its brightness drops a lot.
2. **Candidates:** the minimum enclosing circle of each contour's convex hull, with these checks:
   - radius within `±radius_tolerance` of `ball_radius_px`;
   - `min_hull_fill` and `min_area_ratio` (gloss leaves holes in the green mask).
3. **Choice:** the candidate closest to the prediction. Jumps larger than `max_jump_px` are rejected. The track is dropped after `max_lost_frames` lost frames.
4. **Parallax correction**, then an **alpha-beta filter** (`alpha`, `beta`) for position and velocity.

### Door selection by pointing (`solver/vision/door_selector.py`)

Used in SELECT for `--mode select`. The user points at a door with a finger and holds it for `doors.dwell_s`: the first door is the **entrance**, the second the **exit**.

- **Hand mask:** compares the current frame with the empty-board reference.
  - A pixel is "hand" when its **chromaticity** changes by more than `doors.chroma_threshold` and it is brighter than `doors.min_brightness`.
  - Soft bluish shadows are rejected (shadows change brightness and lean blue, skin does not). A pixel that got brighter also counts as hand.
  - Holes are closed with a 21 px kernel, so dark skin over the pale-pink walls stays one blob.
  - Blobs smaller than `doors.min_hand_area_px` are ignored.
- **Fingertip:** the point of the hand blob farthest into the board from where the arm enters. It snaps to a door within `doors.snap_px`.
- **Window:** `run_door_selection` shows the doors, the fingertip and the dwell progress. Key **M** shows the hand mask.

---

## UART Communication Protocol (PC ↔ Arduino)

- **Port:** `115200 bps`, `8N1`, no flow control. Opening the port resets the UNO, which takes about 2 s to boot. Frames sent meanwhile are lost and retried.
- **Control rate:** `30 Hz`.
- **PC → Arduino, control frame:** `<pitch,roll>\n` with **integer units in `[-90, 90]`** (e.g. `<25,-8>\n`). It is applied with `tiltSmooth` and the watchdog is on. `<0,0>\n` levels the platform.
- **Arduino → PC:**

  | Reply | Meaning |
  | :--- | :--- |
  | `K\n` | Frame or command done |
  | `E,<reason>\n` | Error (bad format, unknown command) |
  | `# ...\n` | Information (boot, help, watchdog) |
  | `@...\n` | Gamepad report, 20 per second with `G1` and 50 with `G2` (fields in `firmware/include/gamepad.h`) |

- **Flow control (PC):** stop-and-wait. The next frame is sent when `K` arrives or after `serial.timeout_comm` (50 ms). The port is opened with `timeout=0`, so nothing blocks the loop.
- **Watchdog (Arduino):** if no control frame arrives for `WATCHDOG_TIMEOUT_MS` (250 ms), the platform ramps to flat in `WATCHDOG_RAMP_STEPS × WATCHDOG_RAMP_MS` (10 × 20 ms). The ramp is non-blocking.
- **Manual commands** (Serial Monitor, `tools/stewart_gui.py`): these put the Arduino in MANUAL, with **no watchdog**.

  | Command | Action |
  | :--- | :--- |
  | `I<p>,<r>` | `tiltSmooth` |
  | `M<p>,<r>` | `moveSmooth`: displaces x/y, does not tilt |
  | `P<x>,<y>` | `movePlatform` (`0..180`) |
  | `J<n>,<angle>` | Move a single servo |
  | `X` | Release all servos |
  | `G1` / `G0` | PS3 gamepad on / off (ESP32 only) |
  | `G2` | The gamepad only reports and moves nothing, also while `<p,r>` frames arrive; `G0` ends it |
  | `?` | State and help |
  | Single letters | Original moves: `H` home, `f`/`b`/`l`/`r` tilt, `F`/`B`/`L`/`R` move, sequences… |

- There is **no start button** on the Arduino. `main.py` still accepts a `BTN_START` line as an alternative to SPACE, in case one is added.

### Firmware state machine (`firmware/src/main.cpp`)

The PC is the master. The Arduino does not know the game state, only how it is being driven:

| State | Entered when | Behaviour |
| :--- | :--- | :--- |
| `IDLE` | boot, or `X` | servos limp until a command |
| `MANUAL` | letter, `I`, `M`, `P` or `J` command | executes it; no watchdog |
| `GAMEPAD` | `G1` (ESP32 only) | the PS3 gamepad moves the platform (`firmware/src/gamepad.cpp`) until `G0` or any other command |
| `STREAMING` | a `<p,r>` frame | `tiltSmooth` and `K`; watchdog on |
| `LEVELING` | `<0,0>` while the board is tilted | non-blocking ramp to flat, then back to `STREAMING`; any other frame cancels it |
| `FAILSAFE` | 250 ms without frames in `STREAMING` or `LEVELING` | ramp to flat, `# watchdog ...`, wait; the next frame goes back to `STREAMING` |

---

## Game State Machine (`solver/main.py`)

### Game modes (`game.mode`, or `--mode`)

Legs are either **maze** legs (through the red maze, on the maze grid) or **return** legs (along the outer lane, on the return grid).

- **`select`:**
  - The user points at **2 doors**: the entrance and the exit.
  - The marble may be anywhere. If it is not at the entrance, a first **approach leg** takes it there. The approach goes along the return lane, also if the marble has rolled a little into the maze through a door (up to `game.lane_door_px` of corridor). It goes through the maze only if the marble is further inside.
  - Then the entrance → exit leg runs through the maze. The game ends at the exit.
  - `R` starts a new selection; the marble then goes from the old exit to the new entrance first.
- **`tour`:**
  - Follows the fixed route `game.tour`, by default `a, d, b, d, c, d, a`.
  - The legs alternate: `a→d` maze, `d→b` return, `b→d` maze, `d→c` return, `c→d` maze, `d→a` return.
  - The marble starts at the first door.

### States

| State | Entry | PC action | Arduino |
| :--- | :--- | :--- | :--- |
| `INIT` | Program start | Opens serial (or the dry-run bridge) and sends `<0,0>`. Optional `--guide`. Waits for **SPACE** with the **empty board**, averages the reference frames, builds the maze grid, return grid and doors, and saves the board PNG. | `STREAMING` / flat |
| `SELECT` | After INIT, or `R` in select mode | `select`: finger pointing (or `--doors b,d` for tests). `tour`: `game.tour`. Every leg is planned with A\*. If one has no path, the route is rejected and SELECT starts again. | Level heartbeats |
| `WAIT_START` | Route accepted | Sends `<0,0>` heartbeats. `tour`: the marble must be within `game.start_tolerance_px` of the first door. `select`: anywhere, with an approach leg if needed. **SPACE** starts. | Flat |
| `PLAYING` | Maze leg starts | 30 Hz loop: `warp` → `track_ball` → `get_next_target` → `compute_tilt` → `send_tilt`. Replans from the marble when it leaves the path, at most every `game.replan_interval_s`. | `tiltSmooth`, `K` |
| `RETURN` | Return leg starts | Same loop on the return grid. | `tiltSmooth`, `K` |
| `END_GAME` | Last leg done, or `ESC` | Sends `<0,0>` and shows the time of each leg. **R**: `select` goes to SELECT, `tour` to WAIT_START. **Q**: quit. | `LEVELING` → flat |

**End of a leg.** The next leg starts (or END_GAME) when the marble:
- stays within `game.door_radius_px` (35 px) of the goal door for `game.goal_hold_s` (0.3 s), **or**
- has already crossed the goal door into the zone of the next leg (out of the maze square after a maze leg, into it after a return leg) **and** the goal door is the closest door.

**Each leg is planned from where the marble is**, not from the door, so a marble that overshoots does not have to come back.

**Marble lost:** the platform is levelled until the marble is seen again.

**Keys:**

| Key | Action |
| :--- | :--- |
| `SPACE` | Confirm empty board / start |
| `ESC` | End the game |
| `N` | Next leg (testing) |
| `R` | Play again |
| `Q` | Quit (levels the platform first) |

**CLI:**

```
python solver/main.py [--mode select|tour] [--dry-run] [--camera ID] [--port COMx] [--doors a,d,...] [--guide]
```

Everything can also be done from the graphical interface, `python solver/gui.py` (see [gui.md](gui.md)), which runs this same `Game` class.

**Logs:** every run writes `logs/run_<stamp>_<mode>.csv` (time, state, leg, marble, target, tilt, event) and `logs/run_<stamp>_<mode>_board.png`, the empty-board reference. `logs/` is gitignored.

---

## Configuration & Data Persistence

No magic numbers in the modules: everything lives in two files.

| File | Written by | Read by | Contents |
| :--- | :--- | :--- | :--- |
| `config/settings.yaml` | `tools/calibrate_lens.py` (camera), `tools/colors_tuner.py` (HSV), otherwise by hand | `load_config()` once at start; passed as `config: dict` | Camera, board geometry, homography, HSV ranges, tracker, planning, PID, serial, doors, game |
| `firmware/include/config.h` | By hand, before flashing | All firmware files | `BAUD_RATE`, PCA9685 address and frequency, servo channels, pulse limits and offsets, `MAX_TILT` (40), `WATCHDOG_TIMEOUT_MS` (250), watchdog ramp |

### Canonical `config/settings.yaml`

Values as of this version. Camera matrices are omitted.

```yaml
camera:
  id: 1
  width: 1280
  height: 720
  rms_error: 0.1305
  camera_matrix: [...]      # tools/calibrate_lens.py (3x3)
  dist_coeffs: [...]        # tools/calibrate_lens.py

board:
  width_mm: 222.92
  height_mm: 230.87
  canvas_width: 640
  canvas_height: 661
  grid_cell_px: 5
  ball_radius_px: 22
  wall_inflation_px: 20      # maze grid
  return_inflation_px: 15    # return grid (narrow lane)
  return_floor_v_min: 80     # return lane floor: white or grey, at least this bright
  wall_thickness_mm: 5.0
  aruco_mask: false
  aruco_ids: [0, 1, 2, 3]    # legacy, unused
  aruco_dst_pts: [[20, 20], [620, 20], [620, 641], [20, 641]]   # board outline on the canvas
  red_corner_dst_px: [[79.2, 78.5], [620.0, 78.5], [620.0, 581.8], [79.2, 581.8]]  # H targets
  outer_wall_px: [[560, 31], [32, 31], [32, 629], [390, 629]]   # blue outer wall on the canvas

homography:
  search_window_px: 40
  min_blob_ratio: 0.05
  corner_rotation: 0         # 0..3, quarter turns
  guide_px_per_mm: 2.5       # board_guide reference size on the camera image
  guide_scale_min: 0.7       # board size accepted, compared with guide_px_per_mm (camera height)
  guide_scale_max: 1.3
  guide_center_px: [640, 360]
  guide_tolerance_px: 20

hsv_ranges:                  # tools/colors_tuner.py
  floor_white:     {h_min: 0,   s_min: 0,  v_min: 180, h_max: 179, s_max: 60,  v_max: 255}
  ball_dark:       {h_min: 0,   s_min: 0,  v_min: 0,   h_max: 179, s_max: 255, v_max: 75}   # legacy, unused
  wall_inner_red:  {h_min: 170, s_min: 65, v_min: 80,  h_max: 10,  s_max: 255, v_max: 255}
  wall_outer_blue: {h_min: 100, s_min: 50, v_min: 40,  h_max: 130, s_max: 255, v_max: 180}
  ball_green:      {h_min: 66,  s_min: 66, v_min: 168, h_max: 85,  s_max: 255, v_max: 255}

tracker:
  radius_tolerance: 0.25
  min_hull_fill: 0.55
  min_area_ratio: 0.15
  max_jump_px: 120
  max_lost_frames: 10
  alpha: 0.7
  beta: 0.25
  parallax_correction: true
  wall_height_mm: 20.0
  ball_diameter_mm: 16.0
  shadow_v_min: 60           # ball_green v_min is lowered to this (shadows)

planning:
  waypoints_px: []
  replan_threshold_px: 25.0
  lookahead_px: 35.0
  goal_tolerance_px: 15.0
  # speed along the path: the waypoints are never stops
  clearance_px: 35.0         # the path keeps this far from obstacles when it can (middle of the corridors)
  cruise_speed_px_s: 130.0   # straights
  corner_speed_px_s: 45.0    # 90 deg turns
  goal_speed_px_s: 60.0      # at the goal door
  brake_px_s2: 200.0         # planned braking before a corner or the goal

control:
  loop_hz: 30
  max_tilt_deg: 5.0
  mode: lqr                  # lqr | velocity (PI on the speed) | position (legacy PID)
  # --- path following (lqr and velocity), see docs/architecture.md
  kv: 0.0055                 # velocity mode: deg of tilt per px/s of speed error
  disturbance_gain: 0.8      # how much of the estimated floor slope is corrected (velocity: 1.0 is better)
  rolling_max_tilt_deg: 2.0  # limit while the marble rolls; only the push of a stuck one goes to max_tilt_deg
  breakaway_rate_deg_s: 3.0  # stuck marble: extra tilt grows this fast until it leaves
  stuck_speed_px_s: 15.0     # slower than this (average) counts as stuck
  lqr:                       # deviation and speed error that cost as much as effort_deg of tilt
    pos_tol_px: 110.0
    vel_tol_px_s: 180.0
    effort_deg: 0.8
  estimator:                 # model measured on the platform
    accel_px_s2_per_deg: 330.0
    delay_s: 0.17            # tilt command -> seen in the image
    bandwidth_rad_s: 6.0
    max_disturbance_deg: 1.5
  output_tau_s: 0.0          # smoothing: low-pass of the tilt (s)
  max_rate_deg_s: 30.0       #   max tilt increase per second (1 deg per command at 30 Hz)
  fast_release: true         #   reducing or reversing the tilt is immediate
  min_tilt_deg: 1.5          # position mode only
  deadband_px: 15.0
  pid_x: {kp: 0.012, ki: 0.0, kd: 0.012}   # position mode: outputs roll
  pid_y: {kp: 0.012, ki: 0.0, kd: 0.012}   # position mode: outputs pitch

serial:
  port: COM4                 # /dev/ttyACM0 on Linux
  baud_rate: 115200
  timeout_comm: 50           # ms
  units_per_deg: 8.6         # firmware units per board degree (fallback)
  units_per_deg_pitch: 10.0  # measured: 90 units -> 9.0 deg
  units_per_deg_roll: 7.2    # measured: 90 units -> 12.5 deg

doors:
  positions_px: [[130, 83], [345, 83], [548, 83], [355, 578]]   # a, b, c, d
  match_px: 30               # snap to a gap found by find_openings
  snap_px: 45                # fingertip -> door
  dwell_s: 1.0
  chroma_threshold: 0.035
  min_brightness: 50.0
  min_hand_area_px: 1500
  entry_max_px: 40
  reference_frames: 10

game:
  mode: select               # select | tour
  tour: [a, d, b, d, c, d, a]
  start_tolerance_px: 40.0
  door_radius_px: 35.0
  lane_door_px: 100.0        # select: this close to a door, the approach uses the return lane
  goal_hold_s: 0.3
  replan_interval_s: 0.3
  reference_frames: 10
  log_dir: logs
```

---

## Module Interfaces & Function Signatures

### Shared utilities (`solver/utils.py`)

```python
def load_config(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict: ...
def save_config_section(section: str, updates: dict, settings_path: Path = DEFAULT_SETTINGS_PATH) -> None: ...
def open_camera(config: dict, camera_id_override: int | None = None) -> cv2.VideoCapture:
    """1280x720, MJPG, autofocus off (V4L2 on Linux, DirectShow on Windows)."""
def build_hsv_mask(hsv_img: np.ndarray, hsv_range: dict) -> np.ndarray:
    """Binary mask; supports hue ranges that wrap around 0/179."""
```

### Homography (`solver/vision/homography.py`)

```python
def apply_calibration(frame: np.ndarray, config: dict) -> np.ndarray:      # undistorted 1280x720 BGR
def compute_homography(frame: np.ndarray, config: dict) -> np.ndarray:     # 3x3 H, image -> canvas
def warp_board(frame: np.ndarray, H: np.ndarray, config: dict | None = None) -> np.ndarray:  # (661, 640, 3)
def reset_homography() -> None:                     # forget the tracked corners
def get_last_corners() -> np.ndarray | None:        # last 4 image corners (TL, TR, BR, BL)
def get_status() -> str:                            # 'tracked' | 'full' | 'held'
```

### Board placement guide (`solver/vision/board_guide.py`)

```python
def target_layout(config: dict, frame_size=(1280, 720)) -> dict:
def check_placement(frame: np.ndarray, config: dict, with_orientation: bool = True) -> dict:
    """Corners, errors, orientation (side with 3 doors at the canvas top) and hints."""
def run_board_guide(cap, config: dict, still=None, window="board guide") -> bool:  # True on ENTER
```

### Maps (`solver/vision/map_builder.py`)

```python
def build_occupancy_grid(warped_frame, config) -> np.ndarray:
    """(132, 128) grid with only the maze square free (goals are the doors, no marker)."""
def build_return_grid(warped_frame, config) -> np.ndarray:
    """(132, 128) grid with only the outer lane and the door gaps free."""
def find_openings(warped_frame, config) -> list[tuple[int, int]]:
    """Gaps of the red frame, top to bottom then left to right."""
```

### Door selection (`solver/vision/door_selector.py`)

```python
DOOR_LABELS = ("a", "b", "c", "d")
def door_positions(warped_empty, config) -> list[tuple[int, int]]:   # always 4, in a..d order
def hand_mask(warped, reference, config) -> np.ndarray:              # bool
def find_fingertip(mask, config) -> tuple[float, float] | None:
class DoorSelection:          # entrance_px, exit_px, new_entrance_px, maze_leg, return_leg
class DoorSelector:           # DoorSelector(reference, config, n=2); .update(warped, t) -> dict; .done; .chosen_labels
def run_door_selection(cap, config, n=2, window="door selection", ...) -> DoorSelection | None
```

### Marble tracking (`solver/vision/ball_tracker.py`)

```python
def track_ball(warped_frame, valid_mask: np.ndarray | None, config: dict, t: float | None = None
               ) -> tuple[bool, tuple[float, float], tuple[float, float]]:
    """(found, (xc, yc) px, (vx, vy) px/s); t = frame time (default time.monotonic())."""
def default_valid_mask(config: dict) -> np.ndarray:   # board outline region
def reset_tracker() -> None:                          # new game
def get_debug() -> dict:                              # last mask, candidates, raw position
```

### Path planning (`solver/planning/astar.py`)

8-connected A\* with an octile heuristic and no diagonal corner-cutting. If the marble, a waypoint or the goal falls in an inflated cell, a BFS moves it to the nearest free cell.

```python
def plan_path(grid, start_px, goal_px, waypoints_px=None) -> list[tuple[int, int]]:   # [] if no path
def opening_letters(openings) -> dict[str, tuple[int, int]]:                        # {"A": (x, y), ...}
def plan_route(grid, openings, start_letter: str, end_letter: str, waypoints_px=None) -> list[tuple[int, int]]:
    """Gap to gap ("A".."D", any case). [] if no path; ValueError if a letter is unknown or both are equal."""
def get_next_target(path_px, current_pos_px, lookahead_px=35.0, replan_threshold_px=25.0
                    ) -> tuple[tuple[int, int], bool]:   # (target_px, needs_replan)
def path_reference(path_px, current_pos_px, config) -> tuple[dict, bool]:
    """get_next_target plus the path point next to the marble, the direction and the speed."""
```

**Speed along the path.** The waypoints are never stops. `path_reference` gives a speed for each point of the path: `cruise_speed_px_s` on the straights, `corner_speed_px_s` in 90° turns, `goal_speed_px_s` at the goal, braking in advance at `brake_px_s2`. With `clearance_px` the A\* keeps the path in the middle of the corridors, away from the wall ends.

**Marble on the wrong side of the wall.** `main.plan_from_marble` goes through a door first: the start door in a maze leg, the one with the shortest path in a return leg.

`main.py` calls `plan_route` with the 4 doors of `door_selector.door_positions`, in order a–d, so the letters A–D are the doors a–d. Replanning from the marble uses `plan_path`.

### Tilt controller (`solver/control/pid.py`)

`control.mode` selects the control law. `main.py` passes the path reference, and then `velocity` and `lqr` share everything except the feedback law:

- **Model** (measured on the platform): a tilt of 1° accelerates the marble about 330 px/s² on both axes, and the effect shows in the image about 0.17 s later.
- **Estimator** (`solver/control/estimator.py`): predicts where the marble is now from the tilts already sent, and estimates the slope of the floor (board not level, uneven floor), which is subtracted from the tilt (`disturbance_gain`).
- **Push**: while the marble goes nowhere (velocity averaged over 0.3 s below `stuck_speed_px_s`), an extra tilt toward the target grows at `breakaway_rate_deg_s`. It is dropped as soon as the marble leaves. Static friction goes from 1° to 3° depending on the place.
- **`velocity`**: `tilt = kv × (path speed − speed)`, aiming at the lookahead point.
- **`lqr`** (`solver/control/lqr.py`): `tilt = −K × [deviation from the path, speed error]`. `K` comes from the Riccati equation with the weights in `control.lqr`. It is computed once and does not adapt while running.

Without a path reference (`compute_tilt` called with only a target):

**`velocity`.** The target is a **range**, not a point. The marble is asked for a gentle speed toward the target, `min(cruise_speed_px_s, approach_gain × (d − target_radius_px))`, and zero inside `target_radius_px`. The tilt is `kv × (desired velocity − measured velocity)` per axis.
- Far from the target the marble rolls at cruise speed instead of accelerating at full tilt.
- Near the target it slows down. Inside the radius it is only braked.
- **Breakaway:** a stopped marble does not roll with a small tilt, because of static friction. While it is stopped (slower than `stuck_speed_px_s`) outside the radius, an extra tilt toward the target grows at `breakaway_rate_deg_s`. It is dropped as soon as the marble rolls. No friction value has to be known.

**`position` (legacy).** Two decoupled PIDs on the position error: `X → roll` and `Y → pitch`. The D term uses the measured velocity. A stopped marble farther than `deadband_px` gets at least `min_tilt_deg` on each axis.

**Output smoothing (both modes).** A first-order low-pass filter (`output_tau_s`) and a limit on how fast the tilt grows (`max_rate_deg_s`). With `fast_release`, only tilting *more* is smoothed: reducing or reversing the tilt is immediate, so a marble that has just broken free is not pushed further.
- `reset_pid()` is called at every leg. It does not reset the smoothing, so a new leg starts from the current tilt.
- `reset_output()` resets the smoothing. `main.py` calls it whenever it levels the platform with `<0,0>`.
- When the marble is lost, the platform goes back to flat through the same smoothing.

**Loop rate matters.** The loop rate is shown on the HUD. The plant is fast (1° of tilt ≈ 300 px/s² of marble acceleration), so the gain that stays stable depends on latency. With ~300 ms of latency (10 Hz) `kv` must stay around 0.01 or lower. `tests/test_pid.py` simulates the loop with latency and static friction.

```python
def compute_tilt(current_pos_px, current_vel_px_s, target_px, dt: float, config: dict, ref: dict | None = None) -> tuple[float, float]:
    """(pitch, roll) in board degrees, clamped to ±control.max_tilt_deg and smoothed."""
def desired_velocity(pos, target, control: dict) -> tuple[float, float]:   # velocity mode
def smooth_output(pitch, roll, dt: float, config: dict) -> tuple[float, float]:   # also used to level slowly
def reset_pid() -> None:                          # integrators and breakaway
def reset_output(pitch=0.0, roll=0.0) -> None:    # smoothing memory (platform levelled)
```

### Serial bridge (`solver/comms/serial_bridge.py`)

```python
class SerialBridge:
    def __init__(self, port: str, baud_rate: int = 115200, timeout_comm: float = 50.0,
                 *, units_per_deg: float, units_per_deg_pitch: float | None = None,
                 units_per_deg_roll: float | None = None) -> None: ...   # per-axis factors override
    def poll_rx(self) -> list[str]:                     # non-blocking; updates the ACK state
    def deg_to_units(self, deg: float) -> int:          # round(deg * units_per_deg), clamped to ±90
    def send_tilt(self, pitch: float, roll: float) -> bool:   # "<p,r>\n" if ACK received or timeout elapsed
    def close(self) -> None: ...
```

### Orchestration (`solver/main.py`)

- **Interfaces:** `build_maps`, `maze_box`, `plan_leg` (raises `RouteError` when there is no route), `plan`, `next_target`, `tilt`, `track`, `new_game_reset`.
- **Route:** `Leg` (start, goal, kind maze/return, path), `build_route(labels, maps)`, `approach_leg(pos, goal, maps, config)`.
- **Game:** `Game(config, mode, bridge, maps, log)` with `step(canvas, t, key, rx)`, a pure state machine that is fully unit-tested, and `draw(canvas)` for the HUD (path, target, marble, goal-door circle, state and tilt).
- **Live side:** `Camera`, `run_guide`, `wait_empty_board`, `select_route`, `run`. `DryRunBridge` replaces the serial port in `--dry-run` mode.

### Offline tools (`tools/`)

- **`calibrate_lens.py`:** computes the intrinsics from a 9×6 checkerboard at 1280×720 and saves `camera.camera_matrix`, `dist_coeffs` and `rms_error`.
- **`colors_tuner.py`:** pick ROIs on the warped canvas and preview the masks. It saves `hsv_ranges` with **G**.

  | Key | Range |
  | :--- | :--- |
  | `F` | floor |
  | `B` | green marble (`ball_green`) |
  | `M` | dark marble (legacy) |
  | `O` | goal |
  | `R` | red walls |
  | `U` | blue walls |
  | `Q` / `ESC` | quit |

- **`stewart_gui.py`:** manual control GUI for every firmware command (buttons, sliders, keyboard). It uses the MANUAL state, so there is no watchdog. Options: `--port`, `--connect`, `--dry-run`. The Platform screen of `solver/gui.py` does the same with a 3D view.
- **`build_platform_glb.py`:** builds the 3D model of the GUI from the CAD files. Only needed if the CAD changes.
- **`build_sim_records.py`:** records the machine in the simulation of the Versus screen. Run it again if the control changes.

---

## Embedded Firmware (`firmware/`)

| File | Contents |
| :--- | :--- |
| `include/config.h` | Hardware settings (see above) |
| `include/serial.h`, `src/serial.cpp` | Non-blocking line reader (48-char buffer) and replies |
| `include/stewart.h`, `src/stewart.cpp` | `PcaServo` (servo on a PCA9685 channel) and `Stewart` (moves) |
| `include/imu.h`, `src/imu.cpp` | Placeholder, empty for now |
| `src/main.cpp` | Command parsing, state machine, watchdog and leveling ramp |

```cpp
// serial.h
void serialInit(long baudRate);
bool serialReadLine(char *&line);                                  // true when a full line is ready
uint8_t serialParseNumbers(const char *s, int *out, uint8_t maxN); // comma-separated numbers
void serialSendAck();                                              // "K\n"
void serialSendError(const __FlashStringHelper *msg);              // "E,<msg>\n"

// stewart.h
class Stewart {
  public:
    void init(int maxTilt = MAX_TILT);
    void tiltSmooth(int pitch, int roll);   // tilts the board (-90..90); used by <p,r> and I
    void moveSmooth(int pitch, int roll);   // displaces x/y (-90..90); used by M
    void movePlatform(int x, int y);        // 0..180
    void writeServo(int n, int angle);      // single servo 1-6
    void off();                             // all servos limp
    int  readServo(int n);
    void HomePosition(); void UpPosition(); void DownPosition();
    // + original moves: Tilt*, Move*, Turn*, Rotate*, Quadrant*, sequences
};
```

---

## Tests (`tests/`)

Run from the repository root with `python -m unittest discover -s tests` (170 tests). The real-capture tests read images from `experiments/` and are skipped if the image is missing.

| File | Covers |
| :--- | :--- |
| `test_homography.py` | Red-corner detection, tracking, warp |
| `test_board_guide.py` | Placement and orientation checks |
| `test_map_builder.py`, `test_return_path.py` | Maze and return grids, openings, real captures |
| `test_ball_tracker.py` | Detection, filter, parallax, shadows |
| `test_door_selector.py` | Hand mask (shadows, skin tones), fingertip, dwell selection |
| `test_astar.py` | Paths, `plan_route` |
| `test_pid.py` | Signs, clamping, reset, velocity mode, output smoothing, friction, closed loop with latency and friction |
| `test_serial_bridge.py`, `test_serial_link.py`, `test_units_per_deg.py` | Frames, ACK/timeout, unit conversion |
| `test_ui.py` | GUI: servo model against the firmware, shared serial link, settings, past runs, demo game, STOP, web server |
| `test_versus.py` | Versus screen: attempt rules, records of the machine, simulation that does not move the platform, gamepad |
| `test_network.py` | GUI from another computer: allowed addresses, images on a slow network, stop without browser, no screen, Linux camera |
| `test_main.py` | Routes, start, legs, full tour, select approach legs, lost marble, keys, HUD |
