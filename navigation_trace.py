"""Structured, bounded diagnostics for the Isaac Sim and ROS navigation bridge."""

from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import time
import uuid


TRACE_DIR = Path(os.environ.get("S20_TRACE_DIR") or Path(__file__).resolve().parent / "nav-traces")


def json_value(value):
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    return value


def ros_values(msg):
    if msg is None or isinstance(msg, (str, int, float, bool)):
        return msg
    if hasattr(msg, "poses"):
        poses = msg.poses
        return {"frame": msg.header.frame_id, "count": len(poses),
                "start": ros_values(poses[0].pose.position) if poses else None,
                "end": ros_values(poses[-1].pose.position) if poses else None}
    if isinstance(msg, (list, tuple)):
        return [ros_values(item) for item in msg[:16]]
    if hasattr(msg, "get_fields_and_field_types"):
        return {name: ros_values(getattr(msg, name)) for name in msg.get_fields_and_field_types()
                if name not in {"ranges", "intensities", "covariance"}}
    if hasattr(msg, "__len__"):
        return {"count": len(msg)}
    return str(msg)


class NavigationTrace:
    def __init__(self, component, robot):
        self.component = component
        self.robot = robot
        self.session = uuid.uuid4().hex[:12]
        self.last_sample = {}
        self.logger = logging.Logger(f"s20.trace.{component}", logging.INFO)
        self.handler = None
        try:
            TRACE_DIR.mkdir(parents=True, exist_ok=True)
            self.path = TRACE_DIR / f"{component}.jsonl"
            self.handler = RotatingFileHandler(self.path, maxBytes=8_000_000, backupCount=4, encoding="utf-8")
            self.logger.addHandler(self.handler)
        except OSError as error:
            print(f"Navigation trace unavailable: {error}", flush=True)

    def emit(self, event, *, route_id=None, every=0., sample=None, **fields):
        if self.handler is None:
            return
        now = time.monotonic()
        if every:
            key = event, sample
            if now - self.last_sample.get(key, -math.inf) < every:
                return
            self.last_sample[key] = now
        record = {"time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                  "component": self.component, "session": self.session, "robot": self.robot,
                  "route_id": route_id, "event": event, **fields}
        try:
            line = json.dumps(json_value(record), ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            self.logger.error(json.dumps({"event": "trace_encoding_error", "original_event": event,
                                          "session": self.session, "error": str(error)}))
        else:
            self.logger.info(line)

    def close(self):
        if self.handler is not None:
            self.logger.removeHandler(self.handler)
            self.handler.close()
            self.handler = None
