"""Persistent settings shared by the simulator and the Nav2 bridge."""
import json
import math
from pathlib import Path

PATH = Path(__file__).with_name("drive_settings.json")
MAX_FORWARD_SPEED = 1.0
FRONT_SLOWDOWN_M = .50
OBSTACLE_STOP_M = .30
FRONT_SLOWDOWN_RATIO = .40
CORRIDOR_INFLATION = {
    "inflation_layer.inflation_radius": 1.65,
    "inflation_layer.cost_scaling_factor": 2.5,
}
NARROW_INFLATION = {
    "inflation_layer.inflation_radius": .70,
    "inflation_layer.cost_scaling_factor": 3.0,
}
FIELDS = {
    "forward": ("Forward (m/s)", MAX_FORWARD_SPEED, .03, MAX_FORWARD_SPEED),
    "reverse": ("Reverse (m/s)", .15, .03, .15),
    "turn": ("Turn (rad/s)", 1., .1, 1.),
    "narrow_speed": ("Narrow speed (m/s)", .12, .03, .12),
    "narrow_turn": ("Narrow turn (rad/s)", .65, .1, .65),
    "jog_speed": ("Jog speed (m/s)", .12, .03, .35),
    "jog_turn": ("Jog turn (rad/s)", .4, .1, 1.),
    "goal_xy": ("Goal position tolerance (m)", .25, .03, .75),
    "goal_yaw_deg": ("Goal heading tolerance (deg)", 14.324, 2., 50.),
}
DEFAULTS = {key: spec[1] for key, spec in FIELDS.items()}


def validate(values):
    return {key: bounded(values.get(key), default, minimum, maximum)
            for key, (_, default, minimum, maximum) in FIELDS.items()}


def bounded(value, default, minimum, maximum):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return max(minimum, min(maximum, float(value)))


def load():
    try:
        return validate(json.loads(PATH.read_text(encoding="utf8")))
    except (OSError, ValueError, AttributeError):
        return DEFAULTS.copy()


def save(values):
    settings = validate(values)
    staging = PATH.with_suffix(".tmp")
    staging.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf8")
    staging.replace(PATH)
    return settings


def limits(values, narrow):
    if narrow:
        return min(values["forward"], values["narrow_speed"]), min(values["reverse"], values["narrow_speed"]), min(values["turn"], values["narrow_turn"])
    return values["forward"], values["reverse"], values["turn"]
