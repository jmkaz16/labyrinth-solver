# Raspberry Pi 5 without screen

The program runs on the Raspberry Pi (Raspberry Pi OS Lite, 64-bit), with the USB camera and the board
connected to it. The interface is opened from the browser of a laptop in the same Wi-Fi or hotspot.

## Install

```
python3 -m venv .venv
.venv/bin/pip install -r requirements-pi.txt      # not requirements.txt: that OpenCV needs graphical libraries
sudo usermod -aG dialout,video $USER              # serial port and camera without sudo; log in again
```

## Run

```
.venv/bin/python solver/gui.py --host 0.0.0.0            # add --demo to try it without hardware
```

It prints the addresses to open in the laptop, for example `http://stewart.local:8770` (`stewart` is the
name of the Raspberry Pi) or `http://192.168.1.40:8770`. Then choose the camera and the port in the top bar:
the board is usually `/dev/ttyUSB0` (ESP32, CH340) or `/dev/ttyACM0` (Arduino UNO).

What changes with `--host`:

- The page is accepted from private addresses and from the names `*.local` and the one of the Raspberry Pi.
  Without `--host` only the own computer can open it.
- **If no browser answers for 3 s, everything that is moving stops and the platform goes flat**: nobody could
  press STOP. This includes a game of the machine and the PS3 gamepad. The program stays on, and the page
  reconnects by itself.
- Closing the page does not end the program.
- **There is no password**: anybody in the same network can move the platform. Use your own hotspot, not a
  public network.

Images are only sent when the laptop has received the previous ones. With a slow Wi-Fi there are fewer images,
not old ones; the control of the marble runs in the Raspberry Pi and does not wait for the network.

## Start when it is switched on

`tools/labyrinth.service` is for the user `pi` and the folder `/home/pi/labyrinth-solver`; edit it if yours
are different.

```
sudo cp tools/labyrinth.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now labyrinth
journalctl -u labyrinth -f                        # messages
```

`sudo systemctl stop labyrinth` levels the platform and frees the camera and the port. Switch off with
`sudo poweroff`, not by unplugging.

## What needs a PC

`solver/main.py`, `tools/stewart_gui.py`, the live tests with windows and the tools of Lab that open a window
(finger selector, marble tracker, colour ranges, lens calibration) need a screen. In Lab and Setup they are disabled.
Calibrate colours and lens on a PC with the same camera and copy `config/settings.yaml`.

## If something fails

| Problem | Check |
|---|---|
| `stewart.local` does not open | Use the IP. Some hotspots isolate their devices from each other. |
| The camera does not open | `v4l2-ctl --list-devices` (package `v4l-utils`): a USB camera has several `/dev/video*` and only the first one gives images. The number is the one of the top bar. |
| Less than 30 fps | Light first: many cameras slow down in the dark. Setup shows the rate and asks for 24. |
| The port does not open | The user must be in the group `dialout`, and no other program can use the port. |
| Wrong dates in `logs/` | Without internet the clock of the Raspberry Pi may be wrong. The times of the games are right. |
