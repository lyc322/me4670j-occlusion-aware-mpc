"""Tests for the motor + battery model (no optional dependency)."""
from __future__ import annotations

import unittest

import numpy as np

from simulation.energy import BatteryPack, DriveModel, trace_energy


class TestDriveModel(unittest.TestCase):
    def setUp(self):
        self.drive = DriveModel()

    def test_power_grows_with_speed(self):
        powers = [self.drive.electrical_power(v, 0.0) for v in (0.1, 0.3, 0.6, 0.9)]
        self.assertTrue(all(b > a for a, b in zip(powers, powers[1:])))

    def test_climbing_costs_more_than_flat(self):
        flat = self.drive.electrical_power(0.4, 0.0, slope_deg=0.0)
        up = self.drive.electrical_power(0.4, 0.0, slope_deg=15.0)
        self.assertGreater(up, flat)

    def test_idle_draw_when_still(self):
        power = self.drive.electrical_power(0.0, 0.0)
        self.assertAlmostEqual(power, self.drive.idle_watts, places=6)

    def test_efficiency_stays_in_band(self):
        for speed in np.linspace(0.0, 1.0, 11):
            for omega in (-1.5, 0.0, 1.5):
                eta = self.drive.efficiency(speed, omega)
                self.assertGreaterEqual(eta, self.drive.motor_efficiency_floor)
                self.assertLessEqual(eta, self.drive.motor_efficiency_peak)

    def test_lift_energy_matches_potential_energy(self):
        wh = self.drive.climb_energy_wh(3.0, efficiency=0.5)
        # 5 kg * 9.81 * 3 m / 0.5 = 294 J = 0.0817 Wh
        self.assertAlmostEqual(wh, 0.0817, places=3)


class TestBatteryPack(unittest.TestCase):
    def setUp(self):
        self.pack = BatteryPack()

    def test_energy_capacity(self):
        self.assertAlmostEqual(self.pack.energy_wh, 3.0 * 3.6, places=6)

    def test_voltage_falls_with_state_of_charge(self):
        volts = [self.pack.voltage(soc) for soc in (1.0, 0.8, 0.5, 0.2, 0.05)]
        self.assertTrue(all(b <= a for a, b in zip(volts, volts[1:])))
        self.assertGreater(volts[0], 4.0)
        self.assertLess(volts[-1], 3.5)

    def test_more_current_at_low_state_of_charge(self):
        power = 8.0
        high = self.pack.current_for_power(power, 0.95)
        low = self.pack.current_for_power(power, 0.10)
        self.assertGreater(low, high)

    def test_discharge_reduces_state_of_charge_and_energy(self):
        soc, used = self.pack.discharge(5.0, 10.0, 1.0)
        self.assertLess(soc, 1.0)
        self.assertGreater(used, 0.0)
        self.assertAlmostEqual(used, 5.0 * 10.0 / 3600.0, places=9)


class TestEnergyTrace(unittest.TestCase):
    def test_trace_accumulates_and_reports_peak(self):
        controls = [(0.5, 0.0)] * 100
        trace = trace_energy(controls, dt=0.1)
        self.assertGreater(trace.energy_wh, 0.0)
        self.assertGreater(trace.soc_used, 0.0)
        self.assertGreaterEqual(trace.peak_watts, trace.mean_watts - 1e-9)
        self.assertEqual(trace.samples, 100)

    def test_standing_still_is_cheaper_than_driving(self):
        still = trace_energy([(0.0, 0.0)] * 100, dt=0.1)
        moving = trace_energy([(0.6, 0.0)] * 100, dt=0.1)
        self.assertLess(still.energy_wh, moving.energy_wh)


if __name__ == "__main__":
    unittest.main(verbosity=2)
