"""Heading from GPS alone (gpsheading.py), NMEA satellite/quality handling, and a closed-loop
Navigate drive to a waypoint 20 m away with a noisy, drifting GPS and no compass."""
import functools
import math
import random
import time
import unittest
from types import SimpleNamespace

from picar_os.gps import GpsService, Mission, destination, haversine, nmea_sentence, parse_nmea, wrap180
from picar_os.gpsheading import MAX_SPEED_MPS, WHEELBASE, GpsHeading
from picar_os.modes import NavigateMode, Sensors
from picar_os.settings import Settings

LAT0, LON0 = 52.5200, 13.4050


def nmea(body):
    cs = functools.reduce(lambda a, c: a ^ ord(c), body, 0)
    return f"${body}*{cs:02X}"


class TrueCar:
    """Ground truth that does NOT match the estimator's model exactly: the real car is
    slower than assumed and its steering servo is a little off centre."""

    def __init__(self, heading, speed_factor=0.8, steer_bias=0.5):
        self.lat, self.lon, self.heading = LAT0, LON0, heading
        self.speed_factor, self.steer_bias = speed_factor, steer_bias

    def step(self, speed_pct, steer_deg, dt):
        v = speed_pct / 100 * MAX_SPEED_MPS * self.speed_factor
        steer = max(-30, min(30, steer_deg)) + self.steer_bias
        self.heading = (self.heading + math.degrees(v / WHEELBASE * math.tan(math.radians(steer))) * dt) % 360
        if v:
            self.lat, self.lon = destination(self.lat, self.lon, self.heading if v > 0 else self.heading + 180,
                                             abs(v) * dt)


class CheapGps:
    """1 Hz fixes: a slowly wandering bias (~1.5 m, 30 s time constant) plus 0.7 m white noise."""

    def __init__(self, rng):
        self.rng, self.bx, self.by = rng, rng.gauss(0, 1.5), rng.gauss(0, 1.5)

    def read(self, car):
        a = math.exp(-1 / 30)
        b = 1.5 * math.sqrt(1 - a * a)
        self.bx = a * self.bx + self.rng.gauss(0, b)
        self.by = a * self.by + self.rng.gauss(0, b)
        ex, ey = self.bx + self.rng.gauss(0, 0.7), self.by + self.rng.gauss(0, 0.7)
        lat, lon = destination(car.lat, car.lon, 90, ex)
        return destination(lat, lon, 0, ey)


def drive(est, car, gps, speed, steer, seconds, t0):
    """Run the estimator against the truth at 20 Hz; returns the new time."""
    t = t0
    for i in range(int(seconds * 20)):
        car.step(speed, steer, 0.05)
        est.step(speed, steer, 0.05)
        t += 0.05
        if i % 20 == 19:
            est.add_fix(*gps.read(car), t)
    return t


class GpsHeadingTests(unittest.TestCase):
    def test_learns_heading_driving_straight(self):
        """Well-trimmed steering, car 20 % slower than assumed, 20 random starts."""
        errors_short, errors_long, unknown_short = [], [], 0
        for seed in range(20):
            rng = random.Random(seed)
            car, gps, est = TrueCar(rng.uniform(0, 360), steer_bias=0.0), CheapGps(rng), GpsHeading()
            t = drive(est, car, gps, 50, 0, 3, 0)          # < 1 m: far too short to know
            self.assertIsNone(est.heading())
            t = drive(est, car, gps, 50, 0, 40, t)         # ~7 m
            h = est.heading()
            if h is None:
                unknown_short += 1
            else:
                errors_short.append(abs(wrap180(h[0] - car.heading)))
            drive(est, car, gps, 50, 0, 50, t)             # ~16 m in total
            h = est.heading()
            self.assertIsNotNone(h, f"seed {seed}: still no heading after ~16 m")
            errors_long.append(abs(wrap180(h[0] - car.heading)))
        errors_short.sort(), errors_long.sort()
        self.assertLessEqual(unknown_short, 2)
        self.assertLess(errors_short[len(errors_short) // 2], 20)   # median
        self.assertLess(errors_long[len(errors_long) // 2], 15)
        self.assertLess(errors_long[-1], 30)                        # worst case

    def test_follows_turns_between_fits(self):
        rng = random.Random(7)
        car, gps, est = TrueCar(30.0, speed_factor=1.0, steer_bias=0.0), CheapGps(rng), GpsHeading()
        t = drive(est, car, gps, 50, 0, 90, 0)
        before = est.heading()[0]
        for _ in range(20):                                # 1 s hard right, no GPS at all
            car.step(50, 30, 0.05)
            est.step(50, 30, 0.05)
        turned = wrap180(est.heading()[0] - before)
        self.assertAlmostEqual(turned, wrap180(car.heading - 30.0), delta=5)
        self.assertGreater(turned, 60)

    def test_curvy_path_still_learns(self):
        rng = random.Random(3)
        # true speed = assumed: tests the geometry (a 20 % speed error over a long steady turn
        # mis-counts the turn itself; the closed-loop tests cover that case)
        car, gps, est = TrueCar(200.0, speed_factor=1.0, steer_bias=0.0), CheapGps(rng), GpsHeading()
        t = drive(est, car, gps, 60, 1.5, 30, 0)           # gentle curves (~3.6 m radius at 1.5 deg)
        t = drive(est, car, gps, 60, -1, 30, t)
        h = est.heading()
        self.assertIsNotNone(h)
        self.assertLess(abs(wrap180(h[0] - car.heading)), 30)

    def test_reverse_gives_the_car_heading_not_the_travel_direction(self):
        rng = random.Random(11)
        car, gps, est = TrueCar(120.0, speed_factor=1.0, steer_bias=0.0), CheapGps(rng), GpsHeading()
        drive(est, car, gps, -50, 0, 120, 0)
        h = est.heading()
        self.assertIsNotNone(h)
        self.assertLess(abs(wrap180(h[0] - 120.0)), 30)         # not ~300 (the travel direction)

    def test_parked_car_learns_nothing(self):
        rng = random.Random(5)
        car, gps, est = TrueCar(0.0), CheapGps(rng), GpsHeading()
        drive(est, car, gps, 0, 0, 300, 0)
        self.assertIsNone(est.heading())
        self.assertLessEqual(est.status()["samples"], 1)

    def test_stuck_wheels_learn_nothing(self):
        """Motors running but the car not moving (stuck in grass): GPS shows no travel."""
        fooled = 0
        for seed in range(10):
            rng = random.Random(seed)
            car, gps, est = TrueCar(0.0, speed_factor=0.0), CheapGps(rng), GpsHeading()
            drive(est, car, gps, 60, 0, 120, 0)
            fooled += est.heading() is not None
        self.assertLessEqual(fooled, 2)     # slow GPS drift can look like motion; rarely

    def test_heading_expires_after_long_dead_reckoning(self):
        rng = random.Random(2)
        car, gps, est = TrueCar(45.0), CheapGps(rng), GpsHeading()
        t = drive(est, car, gps, 50, 0, 90, 0)
        self.assertIsNotNone(est.heading())
        for _ in range(20 * 200):                          # ~18 m with no GPS at all
            est.step(100, 0, 0.05)
        self.assertIsNone(est.heading())

    def test_garbage_input_is_ignored(self):
        est = GpsHeading()
        est.step(math.nan, 0, 0.05)
        est.step(50, math.inf, 0.05)
        est.step(50, 0, -1)
        est.add_fix(math.nan, 13.4, 1.0)
        self.assertEqual(est.odo, 0.0)
        self.assertEqual(est.status()["samples"], 0)


class NmeaQualityTests(unittest.TestCase):
    def test_gsv_reports_satellites_in_view(self):
        self.assertEqual(parse_nmea(nmea("GPGSV,1,1,01,01,,,21,0")), {"talker": "GP", "in_view": 1})
        self.assertEqual(parse_nmea(nmea("BDGSV,1,1,00,0")), {"talker": "BD", "in_view": 0})

    def test_no_fix_gga_still_reports_sats_used(self):
        self.assertEqual(parse_nmea(nmea("GNGGA,,,,,,0,00,25.5,,,,,,")), {"valid": False, "sats": 0})

    def test_estimated_fixes_are_not_fixes(self):
        gga = "GNGGA,123519,4807.038,N,01131.000,E,6,04,1.0,545.4,M,46.9,M,,"
        self.assertFalse(parse_nmea(nmea(gga))["valid"])
        rmc = "GNRMC,123519,A,4807.038,N,01131.000,E,0.1,84.4,230394,,,E,V"
        self.assertEqual(parse_nmea(nmea(rmc)), {"valid": False})
        ok = parse_nmea(nmea("GNRMC,123519,A,4807.038,N,01131.000,E,0.1,84.4,230394,,,A,V"))
        self.assertTrue(ok["valid"])

    def test_real_module_output_while_searching(self):
        """Lines captured from the ATGM336H-type module on the Robot HAT UART, indoors."""
        g = GpsService(SimpleNamespace(s=Settings(gps_source="serial")))
        for line in ("$GNGGA,,,,,,0,00,25.5,,,,,,*64", "$GPGSV,1,1,01,01,,,21,0*66",
                     "$BDGSV,1,1,00,0*74", "$GNRMC,,V,,,,,,,,,,N,V*37", "$GPTXT,01,01,01,ANTENNA OK*35"):
            d = parse_nmea(line)
            if d is not None:
                g._note_nmea("/dev/ttyAMA0", 9600, d)
        self.assertEqual(g.serial_status, "/dev/ttyAMA0: searching for satellites (1 in view, 0 used)")
        st = g.status()
        self.assertEqual((st["sats"], st["sats_in_view"], st["fix"]), (0, 1, False))


class ClosedLoopNavigationTests(unittest.TestCase):
    """Navigate mode + GpsService, GPS module only (no compass), drives 20 m to a waypoint."""

    def run_mission(self, seed, start_heading, target_bearing, dist=20.0, limit_s=600, **truth):
        rng = random.Random(seed)
        cfg = Settings(gps_source="serial", phone_mounted=False, nav_speed=30, arrive_radius=4.0)
        gps = GpsService(SimpleNamespace(s=cfg))
        car, rx = TrueCar(start_heading, **truth), CheapGps(rng)
        tlat, tlon = destination(LAT0, LON0, target_bearing, dist)
        mission = Mission()
        mission.set([{"lat": tlat, "lon": tlon, "name": "goal"}])
        nav = NavigateMode(mission=mission)
        nav.enter(0.0)
        t, status = 0.0, ""
        for i in range(int(limit_s * 20)):
            if i % 20 == 0:
                lat, lon = rx.read(car)
                gps._merge_serial({"valid": True, "lat": lat, "lon": lon, "accuracy": 4.0})
                time.sleep(0.0001)                         # distinct fix timestamps
            s = Sensors(t, None, [500, 500, 500], [0, 0, 0], False, gps=gps.current(),
                        heading=gps.heading()[0])
            cmd = nav.step(s, cfg)
            status = cmd.status
            if status == "destination reached":
                break
            car.step(cmd.speed, cmd.steer, 0.05)
            gps.motion_step(cmd.speed, cmd.steer, 0.05)
            t += 0.05
        return status, haversine(car.lat, car.lon, tlat, tlon), t

    def test_reaches_a_waypoint_20_m_away_without_a_compass(self):
        self.check_missions(steer_bias=0.5)

    def test_reaches_it_with_a_badly_trimmed_servo(self):
        self.check_missions(steer_bias=-1.0, speed_factor=1.2)

    def check_missions(self, **truth):
        results = []
        for seed in range(12):
            rng = random.Random(100 + seed)
            status, miss, t = self.run_mission(seed, rng.uniform(0, 360), rng.uniform(0, 360), **truth)
            results.append((seed, status, round(miss, 1), round(t)))
        failures = [r for r in results if r[1] != "destination reached" or r[2] > 8.0]
        self.assertFalse(failures, f"missed: {failures}\nall: {results}")



class AutoSourceTests(unittest.TestCase):
    """gps_source=auto with the module connected: the phone fills in until the module has a fix."""

    def setUp(self):
        self.g = GpsService(SimpleNamespace(s=Settings(gps_source="auto")))
        self.g.serial_port = "/dev/ttyAMA0"          # module talking, but indoors: no fix

    def test_phone_position_used_while_module_has_no_fix(self):
        self.assertTrue(self.g.update_from_phone(LAT0, LON0, 20.0))
        self.assertEqual(self.g.current().source, "phone")
        self.assertEqual(self.g.source, "phone")
        self.assertTrue(self.g.status()["fix"])

    def test_module_fix_wins_and_phone_is_ignored_while_it_lasts(self):
        self.g.update_from_phone(LAT0, LON0, 20.0)
        self.g._merge_serial({"valid": True, "lat": LAT0 + 1e-4, "lon": LON0, "accuracy": 3.0})
        self.assertEqual((self.g.current().source, self.g.source), ("serial", "serial"))
        self.assertFalse(self.g.update_from_phone(LAT0, LON0, 20.0))
        self.assertEqual(self.g.current().source, "serial")
        self.g.fix.t -= GpsService.STALE_S + 1           # module loses its fix (went indoors)
        self.assertTrue(self.g.update_from_phone(LAT0, LON0, 20.0))
        self.assertEqual(self.g.current().source, "phone")

    def test_source_switch_resets_the_heading_learner(self):
        self.g.update_from_phone(LAT0, LON0, 20.0)
        self.g.track_heading.step(50, 0, 1.0)
        self.assertGreater(self.g.track_heading.odo, 0)
        self.g._merge_serial({"valid": True, "lat": LAT0, "lon": LON0, "accuracy": 3.0})
        self.assertEqual(self.g.track_heading.odo, 0.0)

    def test_explicit_sources_unchanged(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="serial")))
        self.assertFalse(g.update_from_phone(LAT0, LON0, 5.0))
        g = GpsService(SimpleNamespace(s=Settings(gps_source="phone")))
        g._merge_serial({"valid": True, "lat": LAT0, "lon": LON0})
        self.assertIsNone(g.current())
        g = GpsService(SimpleNamespace(s=Settings(gps_source="auto")), simulate=True)
        self.assertEqual(g.source, "sim")
        self.assertFalse(g.update_from_phone(LAT0, LON0, 5.0))



class SearchTests(unittest.TestCase):
    """The app's "Search GPS" button: rescan now, and satellites in view per constellation."""

    def test_search_cuts_the_wait_between_port_scans_short(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="auto")))
        self.assertFalse(g._wake.is_set())
        g.search()
        self.assertTrue(g._wake.is_set())

    def test_satellites_in_view_per_system(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="serial")))
        for line in ("$GPGSV,2,1,07,01,,,21,0", "$BDGSV,1,1,03,0", "$GLGSV,1,1,02,0", "$GXGSV,1,1,01,0"):
            g._note_nmea("/dev/ttyAMA0", 9600, parse_nmea(nmea(line[1:])))
        self.assertEqual(g.sats_by_system(), {"GPS": 7, "BeiDou": 3, "GLONASS": 2, "GX": 1})
        st = g.status()
        self.assertEqual((st["sats_in_view"], st["sats_by_system"]["GPS"]), (13, 7))
        g._in_view = {k: (n, t - 10) for k, (n, t) in g._in_view.items()}   # all older than 5 s
        self.assertEqual(g.sats_by_system(), {})
        self.assertNotIn("sats_by_system", g.status())


class SatelliteSystemTests(unittest.TestCase):
    """Asking the Air530Z / Air530 to track GLONASS (and Galileo where the chip has it)."""

    class FakeSerial:
        def __init__(self, fail=False):
            self.sent, self.fail = [], fail

        def write(self, data):
            if self.fail:
                raise OSError("write failed")
            self.sent.append(data)

    def test_sentences_match_the_module_manuals(self):
        # checksums from the manuals: $PCAS04,3*1A (Air530Z), $PGKC115,1,0,0,0*2B (Air530)
        self.assertEqual(nmea_sentence("PCAS04,3"), b"$PCAS04,3*1A\r\n")
        self.assertEqual(nmea_sentence("PGKC115,1,0,0,0"), b"$PGKC115,1,0,0,0*2B\r\n")
        self.assertEqual(nmea_sentence("PCAS04,7"), b"$PCAS04,7*1E\r\n")
        self.assertEqual(nmea_sentence("PGKC115,1,1,1,1"), b"$PGKC115,1,1,1,1*2A\r\n")

    def test_all_systems_by_default_and_module_default_when_switched_off(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="auto")))
        ser = self.FakeSerial()
        g._configure_systems(ser)
        self.assertEqual(ser.sent, [b"$PCAS04,7*1E\r\n", b"$PGKC115,1,1,1,1*2A\r\n"])
        self.assertIs(g._systems_applied, True)
        g.store.s.gps_all_systems = False
        ser.sent.clear()
        g._configure_systems(ser)
        self.assertEqual(ser.sent, [nmea_sentence("PCAS04,3"), nmea_sentence("PGKC115,1,0,1,0")])
        self.assertIs(g._systems_applied, False)

    def test_write_failure_does_not_raise_or_retry_every_line(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="auto")))
        with self.assertLogs("picar_os.gps", "WARNING"):
            g._configure_systems(self.FakeSerial(fail=True))
        self.assertIs(g._systems_applied, True)

    def test_glonass_counted_per_system(self):
        g = GpsService(SimpleNamespace(s=Settings(gps_source="serial")))
        g._note_nmea("/dev/ttyAMA0", 9600, parse_nmea(nmea("GLGSV,1,1,03,0")))
        self.assertEqual(g.sats_by_system(), {"GLONASS": 3})

if __name__ == "__main__":
    unittest.main()
