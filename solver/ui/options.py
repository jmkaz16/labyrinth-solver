"""Settings that can be changed from the GUI.

They are kept in config/ui_settings.json (not in git) and applied on top of settings.yaml, which
is never written: "Restore defaults" only deletes that file. The rest of the programs ignore it.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "config" / "ui_settings.json"

OPTIONS = [                  # key, label, type/range, help
    dict(key="control.mode", label="Controller", choices=["lqr", "velocity"], names=["LQR", "PI"]),
    dict(key="control.max_tilt_deg", label="Max tilt", unit="°", min=1, max=8, step=0.5),
    dict(key="control.rolling_max_tilt_deg", label="Max tilt while rolling", unit="°", min=0.5, max=5, step=0.1),
    dict(key="planning.cruise_speed_px_s", label="Cruise speed", unit="px/s", min=40, max=250, step=5),
    dict(key="planning.corner_speed_px_s", label="Corner speed", unit="px/s", min=20, max=150, step=5),
    dict(key="planning.clearance_px", label="Distance to walls", unit="px", min=0, max=45, step=1),
    dict(key="control.disturbance_gain", label="Slope correction", unit="", min=0, max=1.2, step=0.05),
    dict(key="serial.units_per_deg_pitch", label="Pitch calibration", unit="u/°", min=3, max=20, step=0.1),
    dict(key="serial.units_per_deg_roll", label="Roll calibration", unit="u/°", min=3, max=20, step=0.1),
]
_BY_KEY = {o["key"]: o for o in OPTIONS}


def get(config: dict, key: str):
    section, name = key.split(".")
    return config[section][name]


def check(key: str, value):
    o = _BY_KEY.get(key)
    if o is None:
        raise ValueError(f"unknown setting {key}")
    if "choices" in o:
        if value not in o["choices"]:
            raise ValueError(f"{key}: {value!r} is not valid")
        return value
    value = float(value)
    if not o["min"] <= value <= o["max"]:
        raise ValueError(f"{o['label']} must be between {o['min']} and {o['max']}")
    return value


def load_overrides(path: Path | None = None) -> dict:
    try:
        raw = json.loads((path or PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for k, v in raw.items() if isinstance(raw, dict) else ():
        try:
            out[k] = check(k, v)
        except (ValueError, TypeError):
            pass
    return out


def save_overrides(values: dict, path: Path | None = None) -> None:
    path = path or PATH
    if values:
        path.write_text(json.dumps(values, indent=2), encoding="utf-8")
    else:
        path.unlink(missing_ok=True)


def apply(config: dict, values: dict) -> dict:
    out = copy.deepcopy(config)
    for k, v in values.items():
        section, name = k.split(".")
        out[section][name] = v
    return out


def describe(defaults: dict, config: dict) -> list[dict]:
    return [dict(o, value=get(config, o["key"]), default=get(defaults, o["key"])) for o in OPTIONS]
