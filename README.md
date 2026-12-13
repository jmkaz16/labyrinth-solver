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

See [docs/gui.md](docs/gui.md). `python solver/main.py` plays without the interface.

## Team Members

- **Catalina Morán** – Project Manager ([@keta-mc](https://github.com/keta-mc))
- **Luis Gómez** – Integration Manager (Vision) ([@luisgetino03](https://github.com/luisgetino03))
- **Belén Corvillo** – Integration Manager (Robotics) ([@belencorvillo](https://github.com/belencorvillo))
- **Juan Martínez** – Documentation Manager ([@jmkaz16](https://github.com/jmkaz16))
- **Alejandro Castro** – Programming Manager ([@acastrog-13](https://github.com/acastrog-13))
- **Marta Barroso** – Validation & Testing Manager ([@martabarrosoinfante](https://github.com/martabarrosoinfante))