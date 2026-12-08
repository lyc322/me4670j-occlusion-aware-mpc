"""Motor and battery model: where the energy goes, in watt-hours.

Two layers, kept separate because they answer different questions:

* :class:`DriveModel` turns a (v, omega, accel, slope) operating point into
  *electrical* power at the battery terminals.  Rolling resistance, aerodynamic
  drag, the cost of climbing a slope and a small skid-steer turning term are
  mechanical; the motor and gearbox efficiency and the always-on electronics are
  what make it electrical.
* :class:`BatteryPack` is a one-cell lithium-ion 18650 (3.0 Ah, 10.8 Wh) with a
  real discharge curve and internal resistance.  The curve is the point: as state
  of charge falls, terminal voltage falls, so the same mechanical power costs
  more current and more energy.  That is why the same route costs more at 20 %
  than at 90 %, and why measuring energy in amp-hours alone is wrong.

Numbers are deliberately modest - a 5 kg robot at 0.5 m/s draws about 2.6 W, so a
full cell lasts around four hours - and every constant is a named parameter, so a
different platform is a different dataclass rather than a code change.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRAVITY = 9.81


@dataclass
class DriveModel:
    mass_kg: float = 5.0
    wheel_radius: float = 0.06
    rolling_coeff: float = 0.02          # dimensionless, rubber on a hard floor
    drag_area: float = 0.25              # Cd * A, m^2
    air_density: float = 1.20            # kg/m^3
    idle_watts: float = 2.0              # electronics, sensors, controller
    gear_efficiency: float = 0.80
    motor_efficiency_peak: float = 0.85
    motor_efficiency_floor: float = 0.45
    turn_cost_coeff: float = 0.12        # relative yaw-rate penalty

    def efficiency(self, speed: float, omega: float) -> float:
        """Motor efficiency against operating point (peaks at part load)."""
        load = min(1.5, abs(speed) / 0.6 + 0.15 * abs(omega) / 1.5)
        shape = 1.0 - ((load - 0.65) / 1.05) ** 2
        eta = self.motor_efficiency_peak * max(0.0, shape)
        return float(np.clip(eta, self.motor_efficiency_floor, self.motor_efficiency_peak))

    def mechanical_power(self, speed: float, omega: float, accel: float = 0.0,
                         slope_deg: float = 0.0) -> float:
        slope = np.deg2rad(slope_deg)
        force = (self.mass_kg * accel
                 + self.rolling_coeff * self.mass_kg * GRAVITY * np.cos(slope)
                 + self.mass_kg * GRAVITY * np.sin(slope)
                 + 0.5 * self.air_density * self.drag_area * speed * abs(speed))
        traction = max(force, 0.0) * abs(speed)
        turning = self.turn_cost_coeff * self.mass_kg * omega * omega * 0.05
        return float(traction + turning)

    def electrical_power(self, speed: float, omega: float, accel: float = 0.0,
                         slope_deg: float = 0.0) -> float:
        eta = self.efficiency(speed, omega) * self.gear_efficiency
        return float(self.idle_watts + self.mechanical_power(speed, omega, accel, slope_deg)
                     / max(eta, 1e-3))

    def climb_energy_wh(self, delta_height: float, efficiency: float = 0.6) -> float:
        """Energy for a vertical transfer (lift or ramp), charged separately."""
        joules = self.mass_kg * GRAVITY * abs(delta_height) / max(efficiency, 1e-3)
        return joules / 3600.0


@dataclass
class BatteryPack:
    """One 18650-type cell; series/parallel by ``cells`` and ``parallel``."""

    capacity_ah: float = 3.0
    nominal_v: float = 3.6
    cells: int = 1
    parallel: int = 1
    internal_resistance: float = 0.05        # ohm, per series cell
    # state of charge -> open-circuit voltage, from the datasheet shape
    curve: tuple = ((1.00, 4.15), (0.80, 3.95), (0.50, 3.80),
                    (0.20, 3.60), (0.05, 3.30), (0.00, 3.00))

    @property
    def energy_wh(self) -> float:
        return self.capacity_ah * self.parallel * self.nominal_v * self.cells

    def voltage(self, soc: float) -> float:
        soc = float(np.clip(soc, 0.0, 1.0))
        points = np.asarray(self.curve, dtype=float)
        return float(np.interp(soc, points[::-1, 0], points[::-1, 1]) * self.cells)

    def current_for_power(self, power_w: float, soc: float) -> float:
        """Current drawn for a load, solving V = Vocv - I R with P = V I."""
        if power_w <= 0.0:
            return 0.0
        vocv = self.voltage(soc)
        resistance = self.internal_resistance * self.cells
        discriminant = vocv * vocv - 4.0 * resistance * power_w
        if discriminant <= 0.0:                       # beyond the cell's short-circuit
            return vocv / (2.0 * max(resistance, 1e-6))
        return (vocv - np.sqrt(discriminant)) / (2.0 * resistance)

    def discharge(self, power_w: float, dt: float, soc: float):
        """Advance state of charge; returns (new soc, energy drawn in Wh)."""
        current = self.current_for_power(power_w, soc)
        charge_ah = current * dt / 3600.0
        new_soc = float(np.clip(soc - charge_ah / (self.capacity_ah * self.parallel), 0.0, 1.0))
        return new_soc, float(power_w * dt / 3600.0)


@dataclass
class EnergyTrace:
    energy_wh: float = 0.0
    soc_used: float = 0.0
    peak_watts: float = 0.0
    mean_watts: float = 0.0
    samples: int = 0

    def as_dict(self):
        return {"energy_wh": round(self.energy_wh, 4),
                "soc_used": round(self.soc_used, 4),
                "peak_w": round(self.peak_watts, 2),
                "mean_w": round(self.mean_watts, 2)}


def trace_energy(controls, dt: float, drive: DriveModel | None = None,
                 battery: BatteryPack | None = None, soc0: float = 1.0,
                 slope_deg: float = 0.0) -> EnergyTrace:
    """Integrate the pack over a recorded control sequence."""
    drive = drive or DriveModel()
    battery = battery or BatteryPack()
    soc = float(soc0)
    trace = EnergyTrace()
    powers = []
    for i, (v, omega) in enumerate(np.asarray(controls, dtype=float)):
        accel = 0.0
        if i > 0:
            accel = (v - float(np.asarray(controls, dtype=float)[i - 1][0])) / dt
        power = drive.electrical_power(float(v), float(omega), accel, slope_deg)
        soc, used = battery.discharge(power, dt, soc)
        trace.energy_wh += used
        trace.peak_watts = max(trace.peak_watts, power)
        powers.append(power)
    trace.soc_used = float(soc0 - soc)
    trace.samples = len(powers)
    trace.mean_watts = float(np.mean(powers)) if powers else 0.0
    return trace
