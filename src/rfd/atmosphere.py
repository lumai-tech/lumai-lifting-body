"""Small 1976 Standard Atmosphere implementation for entry studies."""

from __future__ import annotations

from dataclasses import dataclass
import math


EARTH_RADIUS_M = 6_378_137.0
EARTH_MU_M3_S2 = 3.986004418e14
G0_M_S2 = 9.80665
R_AIR_J_KG_K = 287.05287
GAMMA_AIR = 1.4


@dataclass(frozen=True)
class AtmosphereState:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_m_s: float
    extrapolated: bool


# Geopotential base altitude, lapse rate, temperature and pressure.  Values
# follow the US Standard Atmosphere 1976 through 84.852 km geopotential.
_LAYERS = (
    (0.0, -0.0065, 288.15, 101325.0),
    (11_000.0, 0.0, 216.65, 22632.06),
    (20_000.0, 0.0010, 216.65, 5474.889),
    (32_000.0, 0.0028, 228.65, 868.0187),
    (47_000.0, 0.0, 270.65, 110.9063),
    (51_000.0, -0.0028, 270.65, 66.93887),
    (71_000.0, -0.0020, 214.65, 3.956420),
    (84_852.0, 0.0, 186.946, 0.3734),
)


def _standard_at_geopotential(height_m: float) -> tuple[float, float]:
    layer = _LAYERS[0]
    for candidate in _LAYERS:
        if height_m >= candidate[0]:
            layer = candidate
        else:
            break
    base_h, lapse, base_t, base_p = layer
    delta = height_m - base_h
    temperature = base_t + lapse * delta
    if lapse == 0.0:
        pressure = base_p * math.exp(-G0_M_S2 * delta / (R_AIR_J_KG_K * base_t))
    else:
        pressure = base_p * (base_t / temperature) ** (G0_M_S2 / (R_AIR_J_KG_K * lapse))
    return temperature, pressure


def atmosphere(altitude_m: float) -> AtmosphereState:
    """Evaluate atmosphere at geometric altitude.

    Above the tabulated atmosphere, density and pressure use a documented
    constant-temperature exponential continuation.  It prevents numerical
    discontinuities but is not an upper-atmosphere model.
    """

    altitude_m = max(float(altitude_m), 0.0)
    geopotential_m = EARTH_RADIUS_M * altitude_m / (EARTH_RADIUS_M + altitude_m)
    extrapolated = geopotential_m > _LAYERS[-1][0]
    if extrapolated:
        boundary_h = _LAYERS[-1][0]
        temperature, boundary_p = _standard_at_geopotential(boundary_h)
        pressure = boundary_p * math.exp(-G0_M_S2 * (geopotential_m - boundary_h) / (R_AIR_J_KG_K * temperature))
    else:
        temperature, pressure = _standard_at_geopotential(geopotential_m)
    density = pressure / (R_AIR_J_KG_K * temperature)
    return AtmosphereState(
        altitude_m, temperature, pressure, density,
        math.sqrt(GAMMA_AIR * R_AIR_J_KG_K * temperature), extrapolated,
    )


def gravity(altitude_m: float) -> float:
    """Spherical-Earth gravitational acceleration in m/s²."""

    return EARTH_MU_M3_S2 / (EARTH_RADIUS_M + altitude_m) ** 2
