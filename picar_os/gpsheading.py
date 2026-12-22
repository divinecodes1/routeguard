"""Heading from GPS alone (no compass): learned from how the car moves.

Two paths of the same drive are compared:
  * the dead-reckoned path, integrated from the commanded speed and steering
    (bicycle model). Its shape is good over a few metres, but its direction is unknown;
  * the GPS path: absolute, but every fix is metres off.
A least-squares 2-D rotation between the two (Procrustes / Kabsch) over the last few
metres of driving gives the angle between the dead-reckoned frame and north. The
heading is then  offset + dead-reckoned heading change, so it updates at the control
rate, survives stops and turns, and steering/speed calibration errors only matter
inside the sliding window.

Steering trim matters: a servo a fraction of a degree off centre makes a "straight" drive
curve (with the PiCar-X's short wheelbase, 1 deg off is a ~5 m circle) and bends the
dead-reckoned path. Navigate's closed loop absorbs this, but calibrate the steering first.
Learning the trim from the fit was tried and dropped: slow GPS drift looks just like a
curve, so it overfit and made results worse in simulation.

Why this works at walking pace where GPS course-over-ground does not: a cheap
module's error drifts slowly, so its displacement over a few metres is much better
than its absolute accuracy - but its Doppler speed/course below ~0.5 m/s is noise
(many modules report speed 0 there). The PiCar-X tops out around 0.45 m/s.

Rough numbers: with ~1.5 m of GPS scatter, 4 m of driving gives about +-20 deg,
10 m about +-7 deg.
"""
from __future__ import annotations

import collections
import math
import threading

EARTH_R = 6371008.8       # m (same as gps.py, which imports this module)
MAX_SPEED_MPS = 0.45      # m/s at 100 % (same assumption as the GPS sim and the EKF)
WHEELBASE = 0.095         # m
STEER_LIMIT = 30.0        # deg, Hardware.STEER_LIMIT
MIN_BASELINE_M = 4.0      # dead-reckoned path needed before the first estimate
WINDOW_M = 12.0           # fit over at most this much of the most recent path
MIN_GPS_SPAN_M = 2.5      # the GPS path must actually have moved this much
MIN_SAMPLES = 5
MAX_SAMPLES = 200
MIN_STEP_M = 0.1          # one sample per spot while parked (GPS jitter is not motion)
MAX_SIGMA_DEG = 35.0      # coarser estimates are discarded
SCALE_RANGE = (0.5, 2.0)  # GPS path length / dead-reckoned length; outside = stuck or slipping
MIN_FIT_R2 = 0.6          # share of the GPS path's spread the driven path must explain
HOLD_M = 25.0             # drop the heading after this much driving without a good fit
DRIFT_DEG_PER_M = 1.0     # how fast confidence decays between fits
GAP_RESET_S = 30.0        # GPS outage longer than this starts a fresh window
BLEND = 0.5               # weight of a new fit against the running offset


class GpsHeading:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.rel = 0.0                 # rad, dead-reckoned heading (compass convention)
            self.rx = self.ry = 0.0        # m, dead-reckoned position in that frame
            self.odo = 0.0                 # m, dead-reckoned path length (forward + reverse)
            self.samples: collections.deque = collections.deque()  # (odo, rx, ry, px, py)
            self.frame: tuple[float, float, float] | None = None  # lat0, lon0, cos(lat0)
            self.offset: float | None = None   # rad, north -> dead-reckoned frame
            self.sigma: float | None = None    # deg, at the last good fit
            self.scale: float | None = None    # GPS / dead-reckoned path length (true speed ratio)
            self.fit_odo = 0.0
            self.last_fix_t: float | None = None

    # ------------------------------------------------------------ inputs
    def step(self, speed_pct: float, steer_deg: float, dt: float) -> None:
        """Integrate one control tick of the command actually sent to the motors."""
        if not (dt > 0 and math.isfinite(dt) and math.isfinite(speed_pct) and math.isfinite(steer_deg)):
            return
        v = max(-100.0, min(100.0, speed_pct)) / 100.0 * MAX_SPEED_MPS
        steer_deg = max(-STEER_LIMIT, min(STEER_LIMIT, steer_deg))   # what the servo really does
        with self.lock:
            self.rx += v * math.sin(self.rel) * dt
            self.ry += v * math.cos(self.rel) * dt
            self.rel = (self.rel + v * math.tan(math.radians(steer_deg)) / WHEELBASE * dt
                        + math.pi) % (2 * math.pi) - math.pi
            self.odo += abs(v) * dt

    def add_fix(self, lat: float, lon: float, t: float) -> None:
        """Feed a GPS fix; ``t`` identifies it (the same fix is ignored on later ticks)."""
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return
        with self.lock:
            if t == self.last_fix_t:
                return
            gap = t - self.last_fix_t if self.last_fix_t is not None else 0.0
            self.last_fix_t = t
            if self.frame is None or gap > GAP_RESET_S:
                self.frame = (lat, lon, math.cos(math.radians(lat)))
                self.samples.clear()
            lat0, lon0, k = self.frame
            px = math.radians(lon - lon0) * EARTH_R * k
            py = math.radians(lat - lat0) * EARTH_R
            if math.hypot(px, py) > 2000:             # far from the anchor: start over here
                self.frame = None
                self.samples.clear()
                return
            if self.samples and self.odo - self.samples[-1][0] < MIN_STEP_M:
                return
            self.samples.append((self.odo, self.rx, self.ry, px, py))
            while len(self.samples) > MAX_SAMPLES or (
                    len(self.samples) > MIN_SAMPLES and self.odo - self.samples[1][0] >= WINDOW_M):
                self.samples.popleft()
            self._fit()

    # ------------------------------------------------------------ the fit
    @staticmethod
    def _procrustes(q: list, p: list) -> tuple[float, float, float, float] | None:
        """Best rotation q -> p: (heading offset rad, scale, sum of squared residuals, GPS spread)."""
        n = len(q)
        mqx = sum(a[0] for a in q) / n
        mqy = sum(a[1] for a in q) / n
        mpx = sum(a[0] for a in p) / n
        mpy = sum(a[1] for a in p) / n
        dot = cross = qq = pp = 0.0
        for (qx, qy), (px, py) in zip(q, p):
            qx, qy, px, py = qx - mqx, qy - mqy, px - mpx, py - mpy
            dot += qx * px + qy * py
            cross += qx * py - qy * px
            qq += qx * qx + qy * qy
            pp += px * px + py * py
        if qq <= 1e-9:
            return None
        norm = math.hypot(dot, cross)
        # a CCW rotation of the path is a clockwise (compass) heading offset
        return -math.atan2(cross, dot), norm / qq, max(0.0, pp - norm * norm / qq), pp

    def _fit(self) -> None:
        s = self.samples
        n = len(s)
        if n < MIN_SAMPLES or s[-1][0] - s[0][0] < MIN_BASELINE_M:
            return
        fit = self._procrustes([(a[1], a[2]) for a in s], [(a[3], a[4]) for a in s])
        if fit is None:
            return
        new, scale, sse, pp = fit
        # a straight line of length L has sum of squares n * L^2 / 12 about its centre
        if math.sqrt(12 * pp / n) < MIN_GPS_SPAN_M:
            return                                     # GPS says we did not really move
        if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            return                                     # wheels spinning, carried, or bad GPS
        if sse > (1 - MIN_FIT_R2) * pp:
            return                                     # GPS cloud doesn't look like the driven path
        resid = math.sqrt(sse / n)
        # least-squares angle error, doubled because GPS errors are correlated in time
        sigma = math.degrees(2 * max(resid, 1.0) / math.sqrt(pp))
        if sigma > MAX_SIGMA_DEG:
            return
        if self.offset is None or self.odo - self.fit_odo > HOLD_M:
            self.offset = new
        else:
            diff = (new - self.offset + math.pi) % (2 * math.pi) - math.pi
            self.offset = (self.offset + BLEND * diff + math.pi) % (2 * math.pi) - math.pi
        self.sigma, self.scale, self.fit_odo = sigma, scale, self.odo

    # ------------------------------------------------------------ outputs
    def heading(self) -> tuple[float, float] | None:
        """(heading deg clockwise from north, 1-sigma deg) or None while unknown."""
        with self.lock:
            if self.offset is None or self.odo - self.fit_odo > HOLD_M:
                return None
            sigma = (self.sigma or 0.0) + DRIFT_DEG_PER_M * (self.odo - self.fit_odo)
            return math.degrees(self.offset + self.rel) % 360, sigma

    def status(self) -> dict:
        with self.lock:
            window = self.samples[-1][0] - self.samples[0][0] if len(self.samples) > 1 else 0.0
            out = {"window_m": round(window, 1), "need_m": MIN_BASELINE_M, "samples": len(self.samples)}
            if self.scale is not None:
                out["speed_ratio"] = round(self.scale, 2)  # >1: the car is faster than assumed
        h = self.heading()
        out["known"] = h is not None
        if h is not None:
            out["sigma"] = round(h[1], 1)
        return out
