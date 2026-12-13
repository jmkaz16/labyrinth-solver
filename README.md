# Labyrinth Solver

Design and implementation of a computer vision-based system to guide a marble through a motorized tilting maze using exclusively classical computer vision techniques.

Project for the course *Visión por Computador*, Master's in Automatics and Robotics (ETSII, UPM).

## Repository layout

- `docs/`: project documentation.
- `experiments/`: data recorded in test runs.
- `firmware/`: code running on the microcontroller.
- `hardware/`: physical design files and assembly information.
- `solver/`: software running on the host.
- `config/`: system configuration files.
- `tests/`: automated tests.
- `tools/`: utility scripts run by hand.

## Quick start

```
pip install -r requirements.txt
python solver/gui.py            # graphical interface, or double click on labyrinth.bat
python solver/gui.py --demo     # the same without camera or Arduino
```

In the **Versus** screen a person can try to beat the machine, on the real platform or in the simulation.

On a Raspberry Pi without screen, used from the browser of a laptop: [docs/raspberry-pi.md](docs/raspberry-pi.md).

See [docs/gui.md](docs/gui.md). `python solver/main.py` plays without the interface.

## PS3 gamepad

With the ESP32 the platform can also be moved by hand with a PS3 controller, over Bluetooth.

![Controls of the PS3 gamepad](solver/ui/web/img/gamepad.svg)

| Control | Action |
| :--- | :--- |
| Left stick | Tilt; released, the platform goes back to flat |
| Right stick | Shift |
| L2 / R2 | Turn left / right, proportional |
| L1 / R1 | Lower / raise while pressed |
| D-pad | Fine tilt |
| ✕ ○ □ △ | Sequences: cross, circle, square, tilt around |
| L3 / R3 (press the stick) | Less / more sensitivity: gentle, normal, full |
| START | Flat and centred; it also powers released servos |
| SELECT (hold 1 s) | Release the servos |

1. Upload the firmware to the ESP32: `pio run -d firmware -e esp32dev -t upload`.
2. Open the interface, choose the port and go to **Platform**.
3. Press **Connect the gamepad** and then the PS button of the controller.

If the button is not pressed, everything works as always. The controller looks for the Bluetooth address
`GAMEPAD_MAC` of [gamepad.h](firmware/include/gamepad.h); another controller has to be paired to it once by
USB with SixaxisPairTool. More in [docs/gui.md](docs/gui.md#ps3-gamepad).

## Team Members

- **Catalina Morán** – Project Manager ([@keta-mc](https://github.com/keta-mc))
- **Luis Gómez** – Integration Manager (Vision) ([@luisgetino03](https://github.com/luisgetino03))
- **Belén Corvillo** – Integration Manager (Robotics) ([@belencorvillo](https://github.com/belencorvillo))
- **Juan Martínez** – Documentation Manager ([@jmkaz16](https://github.com/jmkaz16))
- **Alejandro Castro** – Programming Manager ([@acastrog-13](https://github.com/acastrog-13))
- **Marta Barroso** – Validation & Testing Manager ([@martabarrosoinfante](https://github.com/martabarrosoinfante))