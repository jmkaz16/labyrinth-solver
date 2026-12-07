# Robotic Labyrinth — System Architecture & Interface Contract

"PC" refers to the host running `solver/` (a Raspberry Pi or a laptop). "Arduino" refers to the microcontroller running `firmware/`.

## Coordinate System, Units & Sign Conventions

All modules reading or writing positions and tilt commands must adhere to these definitions:

- **Board Orientation Reference:** The labyrinth must be mounted on the Stewart platform following the canonical top-down camera view shown below:

  ![Labyrinth Orientation](imgs/labyrinth.jpeg)

  - **Forward / Front (`-Y` in image / Top edge):** Commanding a **forward** tilt lowers the **top edge** of the labyrinth image (`pitch > 0`), rolling the marble toward `-Y` (up in the image). Conversely, lowering the **bottom edge** (rear) tilts toward `+Y` (`pitch < 0`).
  - **Left / Right (`-X` / `+X` in image):** Commanding a **left** tilt lowers the **left edge** of the labyrinth image (`roll < 0`), rolling the marble toward `-X`. Commanding a **right** tilt lowers the **right edge** (`roll > 0`), rolling the marble toward `+X`.

- **Image Coordinate System (Post-Homography):**
  - **Origin `(0, 0)`:** Top-left corner of the rectified canvas.
  - **`+X` Axis:** Right (`0` to `640 px`).
  - **`+Y` Axis:** Down (`0` to `661 px`).
- **Actuation Units (`pitch`, `roll`):**
  - **Data type:** `float`, expressed in **real board tilt degrees**.
  - **Allowed range:** `[-max_tilt_deg, +max_tilt_deg]` (`±15.0°`, defined in `settings.yaml` and `config.h`).
- **Physical Sign Mapping (Image ↔ Platform):** *(Verify polarity on first hardware power-up)*
  - **X Axis (`roll`):** Moving the marble toward **`+X` (right)** lowers the right side of the board $\rightarrow$ **`roll > 0`**. (Toward `-X` / left $\rightarrow$ `roll < 0`).
  - **Y Axis (`pitch`):** Moving the marble toward **`+Y` (down in image / rear)** lowers the bottom side of the board $\rightarrow$ **`pitch < 0`**. (Toward `-Y` / up in image / front $\rightarrow$ `pitch > 0`).

---

## Physical Layout Setup (Fixed External Camera Rig)

- **Camera Mounting Rig:** The USB camera is rigidly attached to the **central column of a tripod** (with three lateral legs spread outward outside the camera's field of view), pointing straight down (nadir view) at the center of the labyrinth.
- **Camera-to-Labyrinth Vertical Distance (Lens Height):** `24 cm` from the camera lens directly down to the flat labyrinth surface.
- **Static Camera Calibration Constraint:** Because the camera is mounted on a **stationary external tripod** rather than attached to the moving platform:
  1. Intrinsic lens calibration and perspective homography (`H`) rely on **markerless visual feature extraction** to detect the **4 outer corners of the rectangular board frame** (`[TL, TR, BR, BL]` in clockwise order), without physical fiducial stickers.
  2. Initial calibration (`0: INIT`) must be captured while the platform is level at `homePosition()` (`0.0°, 0.0°`) against a high-contrast background so the outer rectangular perimeter is cleanly segmented.
  3. The camera's field of view at `24 cm` must retain sufficient outer margin around the board so all 4 frame corners remain visible and sharp throughout dynamic board tilts (`±15°`).

---

## Board Geometry & Vision Parameters

The board has a **rectangular outer frame of `222.92 mm × 230.87 mm`** (vertical orientation: `222.92 mm` along X, `230.87 mm` along Y), with **`20.00 mm` corridors**, **`5.00 mm` walls**, and a **Ø `16 mm` dark matte marble**. The inner $A^*$ labyrinth uses **red walls** (`wall_inner_red`), and the outer return lane uses **dark blue walls** (`wall_outer_blue`).

- **Camera Capture Resolution:** **`1280 × 720 px`** (fixed for intrinsic calibration and runtime).
- **Metric Scale (Post-Homography):** `2.6915 px/mm` + `20 px` safety margin on all four sides.
- **Rectified Canvas Size:** **`640 × 661 px`** (`canvas_width = 640`, `canvas_height = 661`).
- **Homography Destination Points (`board_dst_pts`):**
  - Obtained by extracting and ordering the **4 outer corners of the rectangular board frame** via feature extraction in clockwise order `[TL, TR, BR, BL]`, mapped onto the rectified canvas with a `20 px` perimeter margin:
    1. Top-Left (`TL`): `(20, 20)`
    2. Top-Right (`TR`): `(620, 20)`
    3. Bottom-Right (`BR`): `(620, 641)`
    4. Bottom-Left (`BL`): `(20, 641)`
- **Discrete Occupancy Grid ($A^*$):**
  - **Cell resolution:** `5 × 5 px` per cell (~11 cells per `20 mm` corridor).
  - **Matrix dimensions:** **`128 × 132` cells** (`shape = (132, 128)`, indexed as `grid[row_y, col_x]`).
  - **Cell encoding:** `0` = traversable white floor; `1` = obstacle (red inner walls, dark blue outer walls, and frame exterior).
  - **Obstacle inflation:** Dilate `1` cells by **`18 px`** (`~4 cells`) to account for the `16 px` marble radius plus clearance.

---

## UART Communication Protocol (PC ↔ Arduino)

- **Serial Port Settings:** `115200 bps` (`baud_rate`), `8N1`, no hardware flow control (`RTS/CTS = False`).
- **Control Loop Frequency:** `30 Hz` (`~33 ms` per cycle).
- **PC $\rightarrow$ Arduino Frames:**
  - **Tilt command:** `<pitch,roll>\n` (ASCII, 2 decimal places, `<` and `>` delimiters required; e.g., `<4.25,-1.80>\n`).
  - **Explicit leveling (`INIT` / `END_GAME`):** `<0.00,0.00>\n`.
- **Arduino $\rightarrow$ PC Frames:**
  - **Execution ACK:** `K\n` (transmitted immediately after updating servo pulses).
  - **Optional hardware start trigger:** `BTN_START\n` (if a physical start button is wired to the Arduino).
- **Synchronization & Safety Rules:**
  - **Stop-and-Wait Flow Control (PC):** After sending a frame, the PC waits for `K\n` before transmitting the next command, bounded by a non-blocking timeout of `timeout_comm` (`50 ms`).
  - **Watchdog Failsafe (Arduino):** If no valid `<pitch,roll>\n` frame arrives within `WATCHDOG_TIMEOUT_MS` (`250 ms`), the Arduino enters `FAILSAFE` and ramps smoothly back to `(0.0, 0.0)`.
  - **Slew-Rate & Angle Limiter (`safety_limiter`):** Clamps target angles to `[-15.0°, +15.0°]` and limits angular change to **`1.5°` per `33 ms` cycle** (`~45°/s`).

---

## Synchronized State Machine

| State | Entry Trigger | PC Action | Arduino Action |
| :--- | :--- | :--- | :--- |
| **`0: INIT`** | Program start (`solver/main.py`). Board **without marble**. | Undistorts lens (`apply_calibration`), detects 4 ArUcos, warps canvas (`640×661`), segments floor/goal, builds `132×128` grid, and displays preview. | Moves servos to `homePosition()` (`0.0°, 0.0°`). |
| **`1: WAIT_START`** | Map validated and marble placed at start. | Updates homography at `30 Hz`, sends `<0.00,0.00>\n` heartbeats, waits for `SPACE` key (or `BTN_START\n`), and verifies `ball_tracker` detects the marble on a free cell (`0`). | Holds `homePosition()` and replies `K\n`. |
| **`2: PLAYING`** | Marble detected after start trigger. | `30 Hz` loop: `apply_calibration` $\rightarrow$ `compute_homography` + `warp_board` $\rightarrow$ `track_ball` $\rightarrow$ `get_next_target` ($A^*$) $\rightarrow$ `compute_tilt` (PID) $\rightarrow$ sends `<pitch,roll>\n`. | Parses frame $\rightarrow$ `safety_limiter` $\rightarrow$ `stewart.moveSmooth` $\rightarrow$ replies `K\n`. |
| **`3: END_GAME`** | Marble centroid inside goal tolerance for `≥ 0.5 s` or `ESC` pressed. | Sends `<0.00,0.00>\n`, displays elapsed time, and waits for `R` (return to `WAIT_START` without rebuilding map) or `Q` (quit). | Ramps smoothly to `homePosition()`. |

---

## Configuration & Data Persistence Rules

Hardcoded magic numbers are prohibited across all modules. All parameters are centralized in two files:

| File | Write Access | Read Access | Stored Data |
| :--- | :--- | :--- | :--- |
| `config/settings.yaml` | **Only** offline calibration tools (`calibrate_lens.py` and `colors_tuner.py`) | Loaded once at startup by `main.py` and passed in-memory as `config: dict` to all PC modules | Camera intrinsics & RMS error, ArUco IDs & destination points, 5 HSV thresholds, PID gains, grid parameters, and serial settings |
| `firmware/include/config.h` | Edited manually prior to flashing | Included by all firmware `.cpp` files | `BAUD_RATE` (`115200`), `MAX_TILT_DEG` (`15.0f`), `MAX_STEP_DEG` (`1.5f`), `WATCHDOG_TIMEOUT_MS` (`250`), and PWM pins |

### Canonical `config/settings.yaml`

```yaml
camera:
  id: 1
  width: 1280
  height: 720
  rms_error: null       # Populated by tools/calibrate_lens.py
  camera_matrix: []     # Populated by tools/calibrate_lens.py (3x3)
  dist_coeffs: []       # Populated by tools/calibrate_lens.py (5 coeffs)

board:
  width_mm: 222.92
  height_mm: 230.87
  canvas_width: 640
  canvas_height: 661
  grid_cell_px: 5
  ball_radius_px: 16
  wall_inflation_px: 18
  aruco_ids: [0, 1, 2, 3]          # Clockwise order: [TL, TR, BR, BL]
  aruco_dst_pts: [[20, 20], [620, 20], [620, 641], [20, 641]]

hsv_ranges:
  floor_white:     {h_min: 0,   s_min: 0,   v_min: 180, h_max: 179, s_max: 60,  v_max: 255}
  goal_green:      {h_min: 40,  s_min: 70,  v_min: 70,  h_max: 85,  s_max: 255, v_max: 255}
  ball_dark:       {h_min: 0,   s_min: 0,   v_min: 0,   h_max: 179, s_max: 255, v_max: 75}
  wall_inner_red:  {h_min: 170, s_min: 100, v_min: 80,  h_max: 10,  s_max: 255, v_max: 255}
  wall_outer_blue: {h_min: 100, s_min: 100, v_min: 40,  h_max: 130, s_max: 255, v_max: 180}

planning:
  waypoints_px: []    # Optional list of [[x1, y1], [x2, y2]]
  replan_threshold_px: 25.0
  lookahead_px: 35.0
  goal_tolerance_px: 15.0

control:
  loop_hz: 30
  max_tilt_deg: 15.0
  pid_x: {kp: 0.08, ki: 0.005, kd: 0.04} # Outputs Roll
  pid_y: {kp: 0.08, ki: 0.005, kd: 0.04} # Outputs Pitch

serial:
  port: "/dev/ttyACM0"  # e.g. "COM3" on Windows
  baud_rate: 115200
  timeout_comm: 50

```

---

## Module Interfaces & Function Signatures

### Solver (`solver/`)

#### Shared Utilities (`solver/utils.py`)

*Cross-cutting helpers imported by `main.py`, `vision/`, and `tools/`. Must not contain domain-specific logic.*

```python
def load_config(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict:
    """Loads settings.yaml safely regardless of the current working directory."""

def save_config_section(section: str, updates: dict, settings_path: Path = DEFAULT_SETTINGS_PATH) -> None:
    """Updates a specific top-level section in settings.yaml without overwriting other keys."""

def open_camera(config: dict, camera_id_override: int | None = None) -> cv2.VideoCapture:
    """Opens the USB camera at 1280x720 with MJPG codec and autofocus=0 (V4L2 on Linux, DirectShow on Windows)."""

def build_hsv_mask(hsv_img: np.ndarray, hsv_range: dict) -> np.ndarray:
    """Returns a binary uint8 mask supporting Hue ranges that wrap around 0/179."""

```

#### Offline Calibration Tools (`tools/`)

*Run prior to gameplay; persist calibrated values directly to `settings.yaml`.*

* **`tools/calibrate_lens.py`** — Computes intrinsic matrix and distortion coefficients at `1280×720` from a `9×6` inner-corner checkerboard and saves `camera.camera_matrix`, `camera.dist_coeffs`, and `camera.rms_error`.

```python
def calibrate_camera(
    camera_id: int,
    pattern_size: tuple[int, int] = (9, 6),
    square_size_mm: float = 25.0
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (camera_matrix, dist_coeffs) and persists them to settings.yaml."""

```

* **`tools/colors_tuner.py`** — Interactive ROI selector and live mask previewer on the warped canvas; writes all 5 entries in `hsv_ranges` to `settings.yaml`.

```python
def save_hsv_ranges(settings_path: str, hsv_ranges: dict) -> None:
    """Writes calibrated HSV dictionaries into settings.yaml."""

```

#### Static Vision & Homography (`solver/vision/`)

* **`vision/calibration.py`** — Removes radial lens distortion (`1280×720`), detects the 4 outer rectangular corner ArUco markers (`[0, 1, 2, 3]`) at `30 Hz`, and warps the frame into the `640 × 661 px` top-down canvas. Caches `_LAST_H` in memory as fallback.

```python
def apply_calibration(frame: np.ndarray, config: dict) -> np.ndarray:
    """Returns undistorted 1280x720 BGR frame using camera_matrix and dist_coeffs from config."""

def compute_homography(frame: np.ndarray, config: dict) -> np.ndarray:
    """Detects the 4 ArUco markers [0, 1, 2, 3] and returns 3x3 float64 perspective matrix H."""

def warp_board(frame: np.ndarray, H: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Returns rectified top-down BGR image of shape (661, 640, 3) uint8."""

```

* **`vision/map_builder.py`** — Runs **once during `STATE 0: INIT`** on an empty board (no marble). Segments walkable white floor (`0`) vs. red inner walls, dark blue outer walls, and masked ArUco corners (`1`), locates the green goal centroid, and dilates obstacles by `wall_inflation_px` (`18 px`).

```python
def build_occupancy_grid(
    warped_frame: np.ndarray,
    config: dict
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Returns:
        grid: 2D uint8 array of shape (132, 128) indexed as grid[row_y, col_x]
              (0 = free floor, 1 = pre-dilated obstacle).
        goal_px: Goal center (xg, yg) in integer pixels.
    """

```

#### Dynamic Ball Tracking (`solver/vision/ball_tracker.py`)

*Runs at `30 Hz` during `WAIT_START` and `PLAYING`. Searches exclusively inside `valid_mask` (excluding dark blue outer walls and ArUco markers) using HSV + area/circularity filtering.*

```python
def track_ball(
    warped_frame: np.ndarray,
    valid_mask: np.ndarray,
    config: dict
) -> tuple[bool, tuple[float, float], tuple[float, float]]:
    """
    Returns:
        found: True if a valid circular marble contour is detected.
        pos_px: Sub-pixel centroid (xc, yc) in pixels ((0.0, 0.0) if not found).
        vel_px_s: Filtered velocity (vx, vy) in px/s ((0.0, 0.0) if not found).
    """

```

#### Path Planning (`solver/planning/astar.py`)

*Computes an 8-connected $A^*$ path (no corner-cutting) through ordered `waypoints_px` to `goal_px`, includes BFS nearest-free-cell recovery if inertia pushes the marble into an inflated cell, and flags replanning when deviation exceeds `replan_threshold_px`.*

```python
def plan_path(
    grid: np.ndarray,
    start_px: tuple[float, float],
    goal_px: tuple[int, int],
    waypoints_px: list[tuple[int, int]] | None = None
) -> list[tuple[int, int]]:
    """Returns ordered list of cell-center waypoints [(x0, y0), ...] in pixels, or [] if no path exists."""

def get_next_target(
    path_px: list[tuple[int, int]],
    current_pos_px: tuple[float, float],
    lookahead_px: float = 35.0,
    replan_threshold_px: float = 25.0
) -> tuple[tuple[int, int], bool]:
    """Returns (target_px, needs_replan) where needs_replan is True if deviation > replan_threshold_px."""

```

#### Tilt PID Controller (`solver/control/pid.py`)

*Runs two decoupled PID loops (`X -> roll`, `Y -> pitch`) obeying the physical sign conventions (`+X -> roll > 0`, `+Y -> pitch < 0`) and clamping outputs to `[-max_tilt_deg, +max_tilt_deg]`.*

```python
def compute_tilt(
    current_pos_px: tuple[float, float],
    current_vel_px_s: tuple[float, float],
    target_px: tuple[int, int],
    dt: float,
    config: dict
) -> tuple[float, float]:
    """Returns (pitch, roll) in real tilt degrees (float) clamped within [-15.0, +15.0]."""

def reset_pid() -> None:
    """Resets integral accumulators and derivative memory to 0.0 on game start/reset."""

```

#### Non-Blocking UART Bridge (`solver/comms/serial_bridge.py`)

*Manages asynchronous serial I/O (`timeout=0`), parses incoming `K\n` ACKs or `BTN_START\n` triggers, and transmits `<pitch,roll>\n` using stop-and-wait flow control bounded by `timeout_comm` (`50 ms`).*

```python
class SerialBridge:
    def __init__(self, port: str, baud_rate: int = 115200, timeout_comm: float = 50.0) -> None: ...

    def poll_rx(self) -> list[str]:
        """Reads available bytes without blocking; updates ACK state and returns complete lines."""

    def send_tilt(self, pitch: float, roll: float) -> bool:
        """Formats '<pitch,roll>\\n' (2 decimals) and sends if ACK received or timeout_comm elapsed."""

    def close(self) -> None:
        """Safely closes the serial port."""

```

#### Orchestration (`solver/main.py`)

* **`main.py`:** Executes the synchronized state machine at `30 Hz` and renders the live telemetry HUD (rectified board, $A^*$ path, marble centroid, lookahead target, and commanded angles).

---

### Embedded Firmware (`firmware/`)

* **`firmware/include/uart_link.h` / `firmware/src/uart_link.cpp`** — Non-blocking byte-by-byte state machine parser for `<pitch,roll>\n` and `K\n` ACK emitter.

```cpp
void serialInit(long baudRate);
bool serialReadTilt(float &pitch, float &roll); // Returns true only on the exact cycle '<pitch,roll>\n' completes
void serialSendAck();                           // Transmits "K\n"

```

* **`firmware/include/stewart.h` / `firmware/src/stewart.cpp`** — Linearly mixes real `(pitch, roll)` degrees into 6 microsecond servo pulses (`writeMicroseconds`).

```cpp
class Stewart {
  public:
    void init(int p1, int p2, int p3, int p4, int p5, int p6);
    void moveSmooth(float pitch, float roll); // pitch < 0 tilts board forward (+Y in image)
    void homePosition();                      // Sets all 6 servos to 1500 us (0.0°, 0.0°)
};

```

* **`firmware/src/main.cpp`** — Orchestrates the real-time loop: initializes `Stewart` at `homePosition()`, reads `serialReadTilt()`, filters commands through `safetyLimiterUpdate()`, actuates `moveSmooth()`, replies `serialSendAck()`, and enforces the **`250 ms` failsafe watchdog** (ramping smoothly back to `(0.0, 0.0)` if PC frames stop arriving).
