# Graphical interface

```
pip install -r requirements.txt
python solver/gui.py            # or double click on labyrinth.bat
python solver/gui.py --demo     # simulated camera, marble and Arduino
```

It opens in its own window (Edge or Chrome in app mode, otherwise the default browser). It is a web
page served only to this computer (`127.0.0.1:8770`), and it works without internet. Closing the
window levels the platform and ends the program. To use it from another computer, see
[raspberry-pi.md](raspberry-pi.md).

Nothing is connected until the camera and the port are chosen in the top bar. Without an Arduino the
interface uses a simulated one and says so. `solver/main.py` and `tools/stewart_gui.py` still work,
but only one program can use the port and the camera at a time.

## Screens

| Screen | What it does |
|---|---|
| **Play** | Select (finger or click) and Tour. Live board with the marble, route and doors, leg times, 3D twin and charts. |
| **Setup** | Connect, board guide, orientation, map and pre-flight check, in order. Optional, in the corner: calibrate the colours (same tool as in Lab). |
| **Versus** | A person against the time of the machine, on the real platform or in the simulation. |
| **Platform** | Manual control with the 3D model: tilt, shift, turn, positions, sequences, sliders, single servos, console. |
| **Lab** | Pre-flight check, tests, tools, settings, past runs with replay and CSV. |

Keys: `Esc` STOP (all screens); Play: `Space` start, `N` next leg; Versus: arrows tilt, `Space` start; Platform: arrows tilt, `WASD`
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

## Versus

The person chooses the tour or an entrance and an exit, where to play and the control (arrow keys or PS3
gamepad), and tries to beat the **record** of the machine. The screen says the next door, never the route.

| Where | What happens | Time to beat |
| :--- | :--- | :--- |
| **Simulation** | The digital twin with a simulated marble. Camera and board are not needed, and if they are connected the platform does not move. | The machine in the same simulation (`solver/ui/machine_sim.json`) |
| **Real platform** | The person looks at the board and the camera only checks the doors. Needs the map of Setup and the port. | Best game in `logs/`, without demo games or legs ended by hand |

- The clock starts after 3, 2, 1 with the marble at the first door. The legs end with the same rule as the
  ones of the machine, in order. Going around the maze instead of through it does not count.
- The platform does not answer to the arrows until then. Frames without the marble do not cancel the
  countdown unless they last 1 s.
- The person only tilts, up to `control.max_tilt_deg`, the same limit as the machine.
- If the camera does not see the marble for more than 2 s the attempt is not valid.
- "The machine has not done it yet" is shown when there is no time. Playing that challenge in **Play** adds it.
- In the simulation, the marble of the machine can be shown as a ghost. It is off by default because it
  gives the route away.
- Nothing is saved: the results do not go to `logs/`.
- The gamepad is connected to the ESP32, so it needs the board also in the simulation. `G2` makes it report
  without moving anything.

The times of the simulation come from `python tools/build_sim_records.py` (about a minute): the real game,
with the marble of `solver/ui/demo.py`. Run it again after changing the control.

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
| `versus.py`, `machine_sim.json` | Attempt of a person, and times of the machine in the simulation. |
| `options.py`, `history.py`, `jobs.py` | Settings, past runs, tests launched from Lab. |
| `server.py` | FastAPI: page, commands and a websocket with state and image. |
| `web/` | The page (plain JavaScript, three.js, fonts; nothing to build). |

The 3D model is made from the CAD with `tools/build_platform_glb.py`. Stewart platform parts by
JorgeMDN (Thingiverse 4806642); servos, horns and rods are simplified. Third party files: three.js
(MIT), Fraunces, Figtree and DM Mono (SIL Open Font License).

Tests: `python tests/test_ui.py` and `python tests/test_versus.py`.
