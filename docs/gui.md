# Graphical interface

```
pip install -r requirements.txt
python solver/gui.py            # or double click on labyrinth.bat
python solver/gui.py --demo     # simulated camera, marble and Arduino
```

It opens in its own window (Edge or Chrome in app mode, otherwise the default browser). It is a web
page served only to this computer (`127.0.0.1:8770`), and it works without internet. Closing the
window levels the platform and ends the program.

Nothing is connected until the camera and the port are chosen in the top bar. Without an Arduino the
interface uses a simulated one and says so. `solver/main.py` and `tools/stewart_gui.py` still work,
but only one program can use the port and the camera at a time.

## Screens

| Screen | What it does |
|---|---|
| **Play** | Select (finger or click) and Tour. Live board with the marble, route and doors, leg times, 3D twin and charts. |
| **Setup** | Connect, board guide, orientation, map and pre-flight check, in order. |
| **Platform** | Manual control with the 3D model: tilt, shift, turn, positions, sequences, sliders, single servos, console. |
| **Lab** | Pre-flight check, tests, tools, settings, past runs with replay and CSV. |

Keys: `Esc` STOP (all screens); Play: `Space` start, `N` next leg; Platform: arrows tilt, `WASD`
shift, `Space` home, `X` release.

## Things to know

- **STOP** ends the game, forgets the waiting commands and levels the platform. A firmware sequence
  that is already running (up to ~2.5 s) finishes first: the Arduino does not read commands during it.
- The game and the manual control never move the platform at the same time. Going to Platform ends
  the game, and entering or leaving it levels the platform.
- The 3D view shows the pose **commanded**, not measured: the servos have no position feedback. The
  readouts use the measured units per degree; the model uses approximate horn and rod sizes, so its
  angles are only indicative.
- Settings changed in Lab are saved in `config/ui_settings.json` (not in git) and only affect this
  interface. `settings.yaml` is not written, except by the colour and lens tools.
- Every game writes `logs/run_*.csv`, like `main.py`. Demo games are `demo_*.csv` and do not count
  for the best times.
- If the camera stops for 0.6 s during a game, the game ends and the platform is levelled.

## Code (`solver/ui/`)

| File | Role |
|---|---|
| `engine.py` | The only loop: camera images, `main.Game`, serial link. Requests from the page run between two frames. |
| `link.py` | Serial port shared by the game (`SerialBridge`) and the manual commands; reply time. |
| `firmware_model.py` | Servo angles of each command, same mixing as `firmware/src/stewart.cpp`. **Change both together.** |
| `demo.py` | Simulated camera, board and marble. |
| `options.py`, `history.py`, `jobs.py` | Settings, past runs, tests launched from Lab. |
| `server.py` | FastAPI: page, commands and a websocket with state and image. |
| `web/` | The page (plain JavaScript, three.js, fonts; nothing to build). |

The 3D model is made from the CAD with `tools/build_platform_glb.py`. Stewart platform parts by
JorgeMDN (Thingiverse 4806642); servos, horns and rods are simplified. Third party files: three.js
(MIT), Fraunces, Figtree and DM Mono (SIL Open Font License).

Tests: `python tests/test_ui.py`.
