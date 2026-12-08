"""M20 charging station geometry and simulation-only docking state."""

import math

import numpy as np

from drive_settings import OBSTACLE_STOP_M


DOCK_SIZE = (.480, .185, .150)
DOCK_BODY_OFFSET = .13
REFLECTOR_RADIUS = .045
REFLECTOR_HEIGHT = .527
STAGING_DISTANCE = 1.20
DEFAULT_POSE = (7.15, -2.35, math.pi / 2)


class ChargingDock:
    def __init__(self):
        self.pose = DEFAULT_POSE
        self.state = "ready"
        self.battery = .65
        self.deadline = 0.
        self.stationary_since = None

    @property
    def axis(self):
        return np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])

    @property
    def staging(self):
        return np.asarray(self.pose[:2]) - STAGING_DISTANCE * self.axis

    @property
    def center(self):
        return np.asarray(self.pose[:2]) + DOCK_BODY_OFFSET * self.axis

    @property
    def attached(self):
        return self.state in {"seating", "charging", "full", "standing_up", "undocking"}

    @property
    def seated(self):
        return self.state in {"seating", "charging", "full"}

    def move(self, state, now):
        self.state = state
        self.deadline = now + (10. if state in {"seating", "standing_up"} else 45.)
        self.stationary_since = None

    def update(self, position, yaw, motion, hits, extents, now, dt, contact, standing):
        if self.state in {"charging", "full"}:
            if contact:
                self.battery = min(1., self.battery + .015 * dt)
                self.state = "full" if self.battery >= 1. else "charging"
            else:
                self.state = "blocked"
        elif abs(motion[0]) > .02:
            self.battery = max(0., self.battery - .00035 * dt)
        if self.state == "seating":
            if now >= self.deadline or np.linalg.norm(position - self.center) > .09:
                self.state = "blocked"
            elif not contact:
                self.stationary_since = None
            elif self.stationary_since is None:
                self.stationary_since = now
            elif now - self.stationary_since >= .4:
                self.state = "charging"
            return 0., 0.
        if self.state == "standing_up":
            if standing and not contact:
                self.move("undocking", now)
            elif now >= self.deadline:
                self.state = "blocked"
            return 0., 0.
        if self.state not in {"docking", "undocking"}:
            return 0., 0.

        axis = self.axis
        normal = np.array([-axis[1], axis[0]])
        endpoint = self.staging if self.state == "undocking" else self.center
        remaining = endpoint - position
        along, cross = float(remaining @ axis), float(remaining @ normal)
        error = math.remainder(self.pose[2] - yaw, 2 * math.pi)
        reverse = self.state == "undocking"
        if (now >= self.deadline or abs(cross) > .17
                or (along > .08 if reverse else along < -.08)):
            self.state = "blocked"
            return 0., 0.
        if abs(along) <= .035 and abs(cross) <= .065 and abs(error) <= math.radians(5.):
            if abs(motion[0]) <= .025 and abs(motion[1]) <= .06:
                if self.stationary_since is None:
                    self.stationary_since = now
                elif now - self.stationary_since >= .45:
                    if reverse:
                        self.state = "ready"
                    else:
                        self.move("seating", now)
            return 0., 0.
        self.stationary_since = None

        half_length, half_width = extents
        body_axis = np.array([math.cos(yaw), math.sin(yaw)])
        relative = hits - position
        front = relative @ body_axis
        side = np.abs(relative @ [-body_axis[1], body_axis[0]])
        left_right = (side <= half_width + OBSTACLE_STOP_M) & (abs(front) <= half_length)
        ahead = ((-front if reverse else front) >= 0.) & (side <= half_width)
        blocked = left_right.any() or (np.abs(front[ahead]) <= half_length + OBSTACLE_STOP_M).any()
        if blocked:
            self.state = "blocked"
            return 0., 0.
        correction = math.atan2(cross, max(.30, abs(along)))
        steering = error - correction if reverse else error + correction
        angular = float(np.clip(1.6 * steering, -.18, .18))
        speed = min(.09, max(.035, .7 * abs(along))) if abs(steering) < .22 else 0.
        return (-speed if reverse else speed), angular
