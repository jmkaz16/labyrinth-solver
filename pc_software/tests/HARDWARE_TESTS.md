# Hardware test guide: platform, Arduino and PC link

Step-by-step checklist to test the platform code on the real hardware and to
collect the parameters the rest of the system needs. Follow it in order:
each step assumes the previous one passed. Expected time: about 45 minutes.

What is being tested (all on the `devel` branch):

| Piece | File |
| --- | --- |
| Firmware (PCA9685, moves, state machine, watchdog) | `arduino_firmware/` |
| PC <-> Arduino bridge | `pc_software/comms/serial_bridge.py` |
| PID controller (no hardware test yet: it needs the ball tracker) | `pc_software/control/pid.py` |

Write every value you measure in the **results sheet** at the end of this file.

---

## 0. Before you start

**Hardware**
- Stewart platform with the 6 MG996R servos on the PCA9685.
- Arduino UNO + USB cable.
- External servo power supply, 5-6 V (never power the servos from the Arduino).
- A phone with a level / inclinometer app (any free one that shows degrees).

**Software**
- Arduino IDE 2 with the library **"Adafruit PWM Servo Driver Library"**
  (Library Manager).
- Python 3.10+ with `pyserial`, `pyyaml`, `opencv-python` and `numpy`:
  ```
  pip install pyserial pyyaml opencv-python numpy
  ```
- The repo on `devel`, up to date:
  ```
  git switch devel
  git pull origin devel
  ```
  Do **not** merge `main` into `devel`: `main` has a commit that removes the
  firmware and the PC code.

**Safety**
- Keep fingers away from the arms and rods while a test is running.
- If something hits or makes noise, unplug the servo power supply. From the
  Serial Monitor, `X` releases all servos.
- Leave the marble off the board during these tests.

---

## 1. Wiring check

| PCA9685 | Arduino UNO |
| --- | --- |
| VCC | 5V |
| GND | GND |
| SDA | A4 |
| SCL | A5 |
| V+ (screw terminal) | external 5-6 V supply (+), supply (-) to GND |

Servo 1 ... servo 6 go to PCA9685 channels **1 ... 6** by default
(`SERVO_CH` in `arduino_firmware/settings.h`).

---

## 2. Flash the firmware

1. Open `arduino_firmware/arduino_firmware.ino` in the Arduino IDE.
2. Board: **Arduino UNO**. Port: the one that appears when you plug in the
   Arduino. Write it down (**COM port** in the results sheet).
3. Upload. It must compile without errors.

---

## 3. Smoke test with the Serial Monitor

Open the Serial Monitor at **115200 baud**, line ending **Newline**.
After a reset you should see `# Stewart ready (PCA9685). ...`

| Send | Expected |
| --- | --- |
| `?` | `# state=IDLE`, `# servos=90/90/90/90/90/90`, help, `K` |
| `H` (servo power ON) | all arms go to the home position, board flat, `K` |
| `f` / `b` / `l` / `r` | board tilts forward / back / left / right |
| `H` | back to flat |
| `I30,0` then `I0,30` | small tilt on pitch, then on roll (no watchdog with `I`) |
| `?` | `# state=MANUAL` |
| `X` | servos released (limp), `# state=IDLE` on the next `?` |

Things to fix and note **here**, before going on:

- **A servo does not move, or the wrong one moves**: the channels may start
  at 0. Change `SERVO_CH` in `settings.h` to `{0, 1, 2, 3, 4, 5}`, upload
  again and note it.
- **An arm is not horizontal after `H`**: find the angle that makes it
  horizontal with `J<n>,<angle>` (for example `J3,94`), then set
  `SERVO_OFFSET_US[n-1] = (angle - 90) * 11` in `settings.h`
  (`J3,94` gives +44 for servo 3). Note every offset.
- **A rod hits something on `f/b/l/r`**: note which move. `MAX_TILT` in
  `settings.h` may have to go down from 45.

**Close the Serial Monitor before step 5**: the port can only be open in one
program at a time.

---

## 4. Unit tests (no hardware)

From `pc_software/`:
```
python -m unittest tests.test_pid tests.test_serial_bridge tests.test_units_per_deg tests.test_serial_link -v
```
Expected: `OK` (42 tests). If anything fails, stop and report it.

---

## 5. Set the COM port

In `pc_software/config/settings.yaml`, section `serial`, set `port` to the COM
port from step 2 (for example `"COM5"`). Every test reads it from there; you
can also pass `--port COM5` to each command.

---

## 6. Serial link and firmware state machine: `test_serial_link.py`

Run it **twice**: first with only the USB cable (servo power OFF), then with
the servo power ON so you can see the board move and level itself.

From `pc_software/`:
```
python tests/test_serial_link.py
```

It takes about 10 s and prints `[PASS]` / `[FAIL]` for each check:

| Part | What it checks |
| --- | --- |
| 0. Boot | firmware starts in `IDLE` |
| 1. Handshake | 30 frames/s for 3 s; one `K` per frame; every `K` within 50 ms; state `STREAMING` |
| 2. Smooth leveling | `<0,0>` while tilted gives `LEVELING` (smooth ramp), then flat in `STREAMING` |
| 3. Watchdog | frames stop; `# watchdog` arrives 250-600 ms later; state `FAILSAFE`, board flat |
| 4. Bad frame | `<1,abc>` gets `E,...` and no `K` |
| 5. Manual mode | `H` gives `MANUAL`, no watchdog |

Expected last line: `RESULT: ALL CHECKS PASSED`.

Copy into the results sheet the line
`round trip mean=... p95=... max=...` and the watchdog delay
(`watchdog message after ... ms`).

Optional: a longer run, `python tests/test_serial_link.py --seconds 30`.

| Problem | Likely cause |
| --- | --- |
| `could not open port` / `Access denied` | Serial Monitor (or another program) still has the port open |
| `Arduino boot message received` FAIL | wrong port, or the firmware was not uploaded |
| `K` missing or late | note the numbers; try another USB port / cable |
| A state check FAILS | report the exact output to Belén (firmware state machine) |

---

## 7. Measure `units_per_deg` and check the tilt signs: `test_units_per_deg.py`

This gives the conversion factor between the PID output (real board degrees)
and the firmware units, and checks that each axis tilts the right way.

**Orientation**: "front" is the side of the board that appears at the
**bottom of the camera image**, "right" is the right side of the image.
Agree on it with the vision team before starting (put a sticker on the front
edge if it helps).

1. Servo power ON. Phone lying flat in the centre of the board.
2. From `pc_software/`:
   ```
   python tests/test_units_per_deg.py
   ```
3. With the board flat, zero the phone level (or write down its reading)
   and press Enter.
4. For each of the 4 poses (pitch +, pitch -, roll +, roll -) the script holds
   the tilt; type the angle the phone shows (positive number, `5.2` or `5,2`)
   and which side went **down** (`f`, `b`, `l`, `r`).
5. At the end it prints `units_per_deg` for pitch, for roll and the value
   for `settings.yaml`, the real maximum tilt, and whether the signs match
   the SPEC:
   - roll > 0 lowers the **right** side; pitch < 0 lowers the **front**.

Then:
- Put the printed value in `pc_software/config/settings.yaml` ->
  `serial.units_per_deg` (replace the provisional `10.0`).
- If it warns that **+ and - differ** by more than 15 %, an arm is probably
  not centred: go back to the `SERVO_OFFSET_US` step.
- If it warns that **pitch and roll differ**, note both values: we may need
  one factor per axis.
- If it says **WRONG SIGNS**, do not change the code: note which axis and
  direction, and tell Belén.

Optional: repeat with `--units 90` to measure the real maximum tilt and check
that nothing collides at full travel.

---

## 8. Save the results

1. Fill in the results sheet below.
2. Commit the measured values on `devel` (only the files you changed), with
   an English, imperative commit message, for example:
   ```
   git add pc_software/config/settings.yaml arduino_firmware/settings.h
   git commit -m "Set measured units_per_deg and servo offsets"
   git push origin devel
   ```
3. Send the filled-in sheet to Belén (or paste it in a GitHub issue).

---

## Results sheet

Date: ............  Testers: ............................

| Parameter | Where it goes | Value |
| --- | --- | --- |
| COM port | `settings.yaml` -> `serial.port` | |
| Servo channels (1..6 or 0..5) | `settings.h` -> `SERVO_CH` | |
| Offsets servo 1..6 (us) | `settings.h` -> `SERVO_OFFSET_US` | ` / / / / / ` |
| Moves that collide (if any) | `settings.h` -> `MAX_TILT` | |
| Smoke test (step 3) OK? | - | |
| Unit tests (step 4) OK? | - | |
| `test_serial_link` USB only: all PASS? | - | |
| `test_serial_link` with power: all PASS? | - | |
| Round trip mean / p95 / max (ms) | must be < 50 ms (`serial.timeout_comm`) | ` / / ` |
| Watchdog delay (ms) | expected 250-600 | |
| Pitch: + deg / - deg / units_per_deg | - | ` / / ` |
| Roll: + deg / - deg / units_per_deg | - | ` / / ` |
| `units_per_deg` (mean) | `settings.yaml` -> `serial.units_per_deg` | |
| Real max tilt with 90 units (deg) | compare with `control.max_tilt_deg` (15) | |
| Signs match the SPEC? | if not: which axis / direction | |
| Notes (noises, jitter, anything odd) | - | |
