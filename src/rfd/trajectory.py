"""Planar spherical-Earth entry propagation for exploratory studies."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.integrate import solve_ivp

from rfd.aero_database import AeroThermalDatabase
from rfd.atmosphere import EARTH_MU_M3_S2, EARTH_RADIUS_M, G0_M_S2, atmosphere
from rfd.mission_config import EntryConfig


@dataclass(frozen=True)
class Trajectory:
    time_s: np.ndarray
    radius_m: np.ndarray
    longitude_angle_rad: np.ndarray
    velocity_m_s: np.ndarray
    flight_path_angle_rad: np.ndarray
    heat_load_j_m2: np.ndarray
    altitude_m: np.ndarray
    downrange_m: np.ndarray
    mach: np.ndarray
    dynamic_pressure_pa: np.ndarray
    load_factor_g: np.ndarray
    heat_flux_w_m2: np.ndarray
    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    constraint_exceeded: np.ndarray
    extrapolated_model: np.ndarray
    termination: str
    success: bool


def propagate_entry(
    config: EntryConfig,
    database: AeroThermalDatabase,
    *,
    aerodynamic_scale: float = 1.0,
    heating_scale: float = 1.0,
) -> Trajectory:
    """Propagate one constant-alpha, constant-bank illustrative entry."""

    vehicle, initial = config.vehicle, config.initial
    r0 = EARTH_RADIUS_M + initial.altitude_m
    y0 = np.array([r0, 0.0, initial.velocity_m_s, math.radians(initial.flight_path_angle_deg), 0.0])
    alpha, bank = config.guidance.angle_of_attack_deg, math.radians(config.guidance.bank_angle_deg)
    termination = "maximum_time"

    def quantities(state: np.ndarray) -> tuple[float, float, float, float, float, bool]:
        radius, _, velocity, _, _ = state
        altitude = radius - EARTH_RADIUS_M
        env = atmosphere(altitude)
        mach = velocity / env.speed_of_sound_m_s
        coefficients = database.evaluate(altitude, mach, alpha)
        q = 0.5 * env.density_kg_m3 * velocity**2
        drag = q * vehicle.reference_area_m2 * max(coefficients.cd * aerodynamic_scale, 0.0)
        lift = q * vehicle.reference_area_m2 * coefficients.cl * aerodynamic_scale
        heat = max(coefficients.peak_heat_flux_w_m2 * heating_scale, 0.0)
        return mach, q, drag, lift, heat, coefficients.extrapolated

    def derivatives(_: float, state: np.ndarray) -> np.ndarray:
        radius, _, velocity, gamma, _ = state
        mach, _, drag, lift, heat, _ = quantities(state)
        del mach
        mass = vehicle.mass_kg
        safe_velocity = max(velocity, 1.0)
        radius_rate = velocity * math.sin(gamma)
        angle_rate = velocity * math.cos(gamma) / radius
        velocity_rate = -drag / mass - EARTH_MU_M3_S2 * math.sin(gamma) / radius**2
        gamma_rate = lift * math.cos(bank) / (mass * safe_velocity) + (safe_velocity / radius - EARTH_MU_M3_S2 / (safe_velocity * radius**2)) * math.cos(gamma)
        return np.array([radius_rate, angle_rate, velocity_rate, gamma_rate, heat])

    def mach_event(_: float, state: np.ndarray) -> float:
        return quantities(state)[0] - config.terminal.mach

    def altitude_event(_: float, state: np.ndarray) -> float:
        return state[0] - EARTH_RADIUS_M - config.terminal.altitude_m

    def velocity_event(_: float, state: np.ndarray) -> float:
        return state[2] - config.terminal.velocity_m_s

    mach_event.terminal = altitude_event.terminal = velocity_event.terminal = True  # type: ignore[attr-defined]
    mach_event.direction = altitude_event.direction = velocity_event.direction = -1.0  # type: ignore[attr-defined]

    events = [mach_event, altitude_event, velocity_event]
    labels = ["mach_limit", "altitude_limit", "velocity_limit"]

    if config.constraints.hard_terminate:
        def constraint_event(_: float, state: np.ndarray) -> float:
            _, q, drag, lift, heat, _ = quantities(state)
            load = math.hypot(drag, lift) / (vehicle.mass_kg * G0_M_S2)
            return min(
                1.0 - q / config.constraints.dynamic_pressure_pa,
                1.0 - load / config.constraints.load_factor_g,
                1.0 - heat / config.constraints.heat_flux_w_m2,
            )
        constraint_event.terminal = True  # type: ignore[attr-defined]
        constraint_event.direction = -1.0  # type: ignore[attr-defined]
        events.append(constraint_event)
        labels.append("hard_constraint")

    def skip_event(_: float, state: np.ndarray) -> float:
        return state[0] - r0 - config.terminal.skip_margin_m

    skip_event.terminal = True  # type: ignore[attr-defined]
    skip_event.direction = 1.0  # type: ignore[attr-defined]
    events.append(skip_event)
    labels.append("atmospheric_skip_out")
    solution = solve_ivp(
        derivatives, (0.0, config.terminal.maximum_time_s), y0,
        method="RK45", rtol=2e-7, atol=np.array([1e-3, 1e-10, 1e-4, 1e-9, 1e-1]),
        max_step=1.0, events=events,
    )
    for label, times in zip(labels, solution.t_events):
        if len(times):
            termination = label
            break
    if not solution.success:
        termination = "numerical_failure"

    radius, angle, velocity, gamma, heat_load = solution.y
    altitude = radius - EARTH_RADIUS_M
    downrange = angle * EARTH_RADIUS_M
    mach, dynamic_pressure, load, heat, exceeded, extrapolated = [], [], [], [], [], []
    for state in solution.y.T:
        local_mach, q, drag, lift, local_heat, local_extrapolated = quantities(state)
        local_load = math.hypot(drag, lift) / (vehicle.mass_kg * G0_M_S2)
        violation = q > config.constraints.dynamic_pressure_pa or local_load > config.constraints.load_factor_g or local_heat > config.constraints.heat_flux_w_m2
        mach.append(local_mach); dynamic_pressure.append(q); load.append(local_load); heat.append(local_heat)
        exceeded.append(violation); extrapolated.append(local_extrapolated)
    latitude = np.full_like(angle, initial.latitude_deg)
    longitude = initial.longitude_deg + np.degrees(angle)
    return Trajectory(
        solution.t, radius, angle, velocity, gamma, heat_load, altitude, downrange,
        np.asarray(mach), np.asarray(dynamic_pressure), np.asarray(load), np.asarray(heat),
        latitude, longitude, np.asarray(exceeded), np.asarray(extrapolated), termination, bool(solution.success),
    )


@dataclass(frozen=True)
class CorridorCase:
    velocity_m_s: float
    flight_path_angle_deg: float
    angle_of_attack_deg: float
    mass_scale: float
    aerodynamic_scale: float
    heating_scale: float
    trajectory: Trajectory


def sweep_corridor(config: EntryConfig, database: AeroThermalDatabase) -> tuple[CorridorCase, ...]:
    """Run the configured Cartesian deterministic corridor sweep."""

    cases: list[CorridorCase] = []
    definition = config.corridor
    for velocity in definition.velocity_m_s:
        for gamma in definition.flight_path_angle_deg:
            for alpha in definition.angle_of_attack_deg:
                for mass_scale in definition.mass_scale:
                    for aero_scale in definition.aerodynamic_scale:
                        for heat_scale in definition.heating_scale:
                            varied = replace(
                                config,
                                initial=replace(config.initial, velocity_m_s=velocity, flight_path_angle_deg=gamma),
                                guidance=replace(config.guidance, angle_of_attack_deg=alpha),
                                vehicle=replace(config.vehicle, mass_kg=config.vehicle.mass_kg * mass_scale),
                            )
                            result = propagate_entry(varied, database, aerodynamic_scale=aero_scale, heating_scale=heat_scale)
                            cases.append(CorridorCase(velocity, gamma, alpha, mass_scale, aero_scale, heat_scale, result))
    return tuple(cases)
