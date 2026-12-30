"""Local occupancy grid built from the ultrasonic sensor ("miniature lidar").

Each sonar reading is a cone (~15 deg wide). Cells inside the cone closer
than the echo become more likely free; cells at the echo range become more
likely occupied (classic sonar inverse sensor model, log-odds form - Elfes,
"Using occupancy grids for mobile robot perception and navigation",
Computer 22(6), 1989; Thrun et al., "Probabilistic Robotics", ch. 9).

The sonar bearing is the car heading (the sensor faces forward on the
chassis), so the map fills in as the car drives. If the sensor were moved onto
the camera pan servo, adding the pan angle to the bearing would let a standing
scan sweep the beam like a lidar; there is no setting for that yet. The pose
comes from the EKF (fusion.py); indoors that is dead reckoning, which drifts -
the map is a short-term local map.
"""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np

L_OCC = 0.9           # log-odds added at the echo
L_FREE = -0.35        # log-odds added in front of the echo
L_MIN, L_MAX = -4.0, 4.0
CONE_DEG = 15.0
SONAR_OFFSET = 0.10   # m, sensor ahead of the car's reference point
MAX_RANGE = 2.5       # m, beyond this readings are unreliable
NO_ECHO_FREE = 1.0    # m, treat "no echo" as free this far (weakly)


class OccupancyGrid:
    def __init__(self, size_m: float = 8.0, res: float = 0.05) -> None:
        self.res = res
        self.n = int(round(size_m / res))
        self.size_m = self.n * res
        self.lock = threading.Lock()
        self.clear()

    def clear(self) -> None:
        with self.lock:
            self.L = np.zeros((self.n, self.n), np.float32)
            self.cx = self.cy = 0.0         # world coordinates of the grid centre
            self.updates = 0

    # ------------------------------------------------------------ geometry
    def _idx(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World (east, north) -> (row, col); row 0 is the north edge."""
        half = self.size_m / 2
        col = np.floor((x - self.cx + half) / self.res).astype(int)
        row = np.floor((self.cy + half - y) / self.res).astype(int)
        return row, col

    def _recentre(self, x: float, y: float) -> None:
        """Shift the window when the car nears an edge, keeping what overlaps."""
        margin = self.size_m / 2 - 1.5
        if abs(x - self.cx) < margin and abs(y - self.cy) < margin:
            return
        dc = int(round((x - self.cx) / self.res))
        dr = int(round((self.cy - y) / self.res))
        new = np.zeros_like(self.L)
        if abs(dr) >= self.n or abs(dc) >= self.n:
            # nothing overlaps (a pose jump, e.g. the EKF re-anchoring). The slicing below would
            # wrap around with a negative stop index and fail to broadcast.
            self.L = new
            self.cx += dc * self.res
            self.cy -= dr * self.res
            return
        src = self.L[max(0, dr):self.n + min(0, dr), max(0, dc):self.n + min(0, dc)]
        new[max(0, -dr):max(0, -dr) + src.shape[0], max(0, -dc):max(0, -dc) + src.shape[1]] = src
        self.L = new
        self.cx += dc * self.res
        self.cy -= dr * self.res

    # ------------------------------------------------------------ update
    def update(self, x: float, y: float, heading_deg: float, distance_cm: float | None) -> None:
        """Integrate one sonar reading taken at pose (x, y, heading)."""
        if not all(math.isfinite(v) for v in (x, y, heading_deg)):
            return                                 # a diverged pose must not poison the map
        if distance_cm is not None and not (math.isfinite(distance_cm) and distance_cm > 0):
            distance_cm = None
        with self.lock:
            self._recentre(x, y)
            b = math.radians(heading_deg)
            sx, sy = x + SONAR_OFFSET * math.sin(b), y + SONAR_OFFSET * math.cos(b)
            if distance_cm is None:
                rng, hit, w_free = NO_ECHO_FREE, False, 0.5
            else:
                r = distance_cm / 100.0
                if r > MAX_RANGE:
                    rng, hit, w_free = MAX_RANGE, False, 0.7
                else:
                    rng, hit, w_free = r, True, 1.0
            angles = np.radians(heading_deg + np.linspace(-CONE_DEG / 2, CONE_DEG / 2, 7))
            # free space: sample each ray up to just before the echo
            d = np.arange(self.res, max(self.res, rng - 2 * self.res), self.res * 0.7)
            if d.size:
                aa, dd = np.meshgrid(angles, d)
                self._add(sx + dd * np.sin(aa), sy + dd * np.cos(aa), L_FREE * w_free)
            if hit:
                arc = np.radians(heading_deg + np.linspace(-CONE_DEG / 2, CONE_DEG / 2, 9))
                self._add(sx + rng * np.sin(arc), sy + rng * np.cos(arc), L_OCC)
            self.updates += 1

    def _add(self, xs: np.ndarray, ys: np.ndarray, value: float) -> None:
        r, c = self._idx(xs.ravel(), ys.ravel())
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n)
        cells = np.unique(r[ok] * self.n + c[ok])        # each cell once per reading
        flat = self.L.reshape(-1)
        flat[cells] = np.clip(flat[cells] + value, L_MIN, L_MAX)

    # ------------------------------------------------------------ queries
    def probability(self, x: float, y: float) -> float:
        with self.lock:
            r, c = self._idx(np.array([x]), np.array([y]))
            if not (0 <= r[0] < self.n and 0 <= c[0] < self.n):
                return 0.5
            return float(1 / (1 + math.exp(-self.L[r[0], c[0]])))

    def free_distance(self, x: float, y: float, bearing_deg: float, max_r: float = 1.5) -> float | None:
        """Metres of known-free space along a bearing; None if that direction is unexplored."""
        with self.lock:
            b = math.radians(bearing_deg)
            d = np.arange(0.15, max_r, self.res)
            r, c = self._idx(x + d * math.sin(b), y + d * math.cos(b))
            ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n)
            if not ok.any():
                return None
            vals = np.where(ok, self.L[np.clip(r, 0, self.n - 1), np.clip(c, 0, self.n - 1)], 0.0)
            known = np.abs(vals) > 0.3
            if known.sum() < 3:
                return None
            blocked = np.nonzero(vals > 0.8)[0]
            return float(d[blocked[0]]) if blocked.size else float(max_r)

    def sector_summary(self, x: float, y: float, heading_deg: float) -> dict[str, float | None]:
        """Free space in 8 directions relative to the car (for the AI agent)."""
        names = ["ahead", "ahead-right", "right", "behind-right", "behind", "behind-left", "left", "ahead-left"]
        return {n: self.free_distance(x, y, heading_deg + i * 45, 2.0) for i, n in enumerate(names)}

    def to_png(self) -> bytes:
        """North-up image: free = light, occupied = dark, unknown = mid grey."""
        with self.lock:
            p = 1.0 / (1.0 + np.exp(-self.L))
        img = ((1.0 - p) * 255).astype(np.uint8)
        return cv2.imencode(".png", img)[1].tobytes()

    def meta(self) -> dict:
        with self.lock:
            known = int((np.abs(self.L) > 0.3).sum())
            return {"cx": round(self.cx, 3), "cy": round(self.cy, 3), "size_m": self.size_m,
                    "res": self.res, "cells": self.n, "known_cells": known, "updates": self.updates}
