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

## PS3 gamepad

Only with the ESP32 (the Arduino UNO has no Bluetooth and answers with an error). Controls: see the
[README](../README.md#ps3-gamepad), or **Show the controls** in Platform.

- **Connect the gamepad** sends `G1`. The button says "Press the PS button" until the controller answers.
  Then the 3D view follows the platform and the drawing lights up what is pressed.
- While it is on, the controls of the screen are blocked. Press the button again, `STOP` or leave Platform
  to send `G0`: the platform goes flat and the screen has the control again.
- If the controller is switched off or lost, the platform goes flat and waits for it.
- It always starts with the gentle sensitivity (a third of the range). Changes are limited to
  `GAMEPAD_RATE` units per second, and the servos never pass `MAX_TILT`, except in the sequences, which use
  the same fixed poses as the buttons of the screen: better without the marble.
- In demo mode a simulated gamepad moves by itself.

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
