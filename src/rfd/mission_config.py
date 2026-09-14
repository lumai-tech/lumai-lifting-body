"""Strict, versioned inputs for exploratory entry analysis.

Geometry is deliberately absent from these records.  It remains owned by
``configs/geometry.json`` and :mod:`rfd.geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping


class MissionConfigError(ValueError):
    """A mission-analysis configuration is incomplete or inconsistent."""


def _object(value: Any, name: str, keys: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MissionConfigError(f"{name} must be an object")
    missing, unexpected = keys - set(value), set(value) - keys
    if missing:
        raise MissionConfigError(f"{name} is missing: {', '.join(sorted(missing))}")
    if unexpected:
        raise MissionConfigError(f"{name} has unsupported fields: {', '.join(sorted(unexpected))}")
    return value


def _number(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MissionConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise MissionConfigError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise MissionConfigError(f"{name} must be positive")
    if nonnegative and result < 0.0:
        raise MissionConfigError(f"{name} must be non-negative")
    return result


def _numbers(value: Any, name: str, *, positive: bool = False) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise MissionConfigError(f"{name} must be a non-empty array")
    result = tuple(_number(item, f"{name}[{index}]", positive=positive) for index, item in enumerate(value))
    if tuple(sorted(set(result))) != result:
        raise MissionConfigError(f"{name} must be strictly increasing")
    return result


def _load(path: str | Path) -> Mapping[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MissionConfigError(f"cannot load {source}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise MissionConfigError("configuration must be an object")
    return value


@dataclass(frozen=True)
class MeshSettings:
    schema_version: int
    tess_u: int
    tess_w: int
    section_tess_u: int
    merge_tolerance_fraction: float
    degenerate_area_fraction: float
    max_panel_area_m2: float
    max_faces: int
    max_refinement_iterations: int
    visibility_epsilon_fraction: float
    curvature_neighbour_rings: int
    minimum_radius_m: float
    maximum_radius_m: float
    mesh_ball_edge_multiple: float


def load_mesh_config(path: str | Path) -> MeshSettings:
    raw = _object(
        _load(path), "mesh configuration",
        {"schema_version", "openvsp", "validation", "refinement", "visibility", "curvature"},
    )
    if raw["schema_version"] != 1:
        raise MissionConfigError("mesh schema_version must be 1")
    vsp = _object(raw["openvsp"], "openvsp", {"tess_u", "tess_w", "section_tess_u"})
    validation = _object(raw["validation"], "validation", {"merge_tolerance_fraction", "degenerate_area_fraction"})
    refinement = _object(raw["refinement"], "refinement", {"max_panel_area_m2", "max_faces", "max_iterations"})
    visibility = _object(raw["visibility"], "visibility", {"epsilon_fraction"})
    curvature = _object(raw["curvature"], "curvature", {"neighbour_rings", "minimum_radius_m", "maximum_radius_m", "mesh_ball_edge_multiple"})
    integers = {name: value for name, value in (
        ("openvsp.tess_u", vsp["tess_u"]), ("openvsp.tess_w", vsp["tess_w"]),
        ("openvsp.section_tess_u", vsp["section_tess_u"]), ("refinement.max_faces", refinement["max_faces"]),
        ("refinement.max_iterations", refinement["max_iterations"]), ("curvature.neighbour_rings", curvature["neighbour_rings"]),
    )}
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in integers.values()):
        raise MissionConfigError("mesh counts must be positive integers")
    settings = MeshSettings(
        1, vsp["tess_u"], vsp["tess_w"], vsp["section_tess_u"],
        _number(validation["merge_tolerance_fraction"], "validation.merge_tolerance_fraction", positive=True),
        _number(validation["degenerate_area_fraction"], "validation.degenerate_area_fraction", positive=True),
        _number(refinement["max_panel_area_m2"], "refinement.max_panel_area_m2", positive=True),
        refinement["max_faces"], refinement["max_iterations"],
        _number(visibility["epsilon_fraction"], "visibility.epsilon_fraction", positive=True),
        curvature["neighbour_rings"],
        _number(curvature["minimum_radius_m"], "curvature.minimum_radius_m", positive=True),
        _number(curvature["maximum_radius_m"], "curvature.maximum_radius_m", positive=True),
        _number(curvature["mesh_ball_edge_multiple"], "curvature.mesh_ball_edge_multiple", positive=True),
    )
    if settings.minimum_radius_m >= settings.maximum_radius_m:
        raise MissionConfigError("curvature minimum radius must be below maximum radius")
    return settings


@dataclass(frozen=True)
class Vehicle:
    mass_kg: float
    reference_area_m2: float
    reference_length_m: float
    centre_of_gravity_m: tuple[float, float, float]
    moment_reference_m: tuple[float, float, float]
    nose_radius_m: float


@dataclass(frozen=True)
class EntryInitialState:
    altitude_m: float
    velocity_m_s: float
    flight_path_angle_deg: float
    latitude_deg: float
    longitude_deg: float


@dataclass(frozen=True)
class Guidance:
    angle_of_attack_deg: float
    bank_angle_deg: float


@dataclass(frozen=True)
class Terminal:
    mach: float
    altitude_m: float
    velocity_m_s: float
    maximum_time_s: float
    skip_margin_m: float


@dataclass(frozen=True)
class Constraints:
    dynamic_pressure_pa: float
    load_factor_g: float
    heat_flux_w_m2: float
    hard_terminate: bool


@dataclass(frozen=True)
class CorridorDefinition:
    velocity_m_s: tuple[float, ...]
    flight_path_angle_deg: tuple[float, ...]
    angle_of_attack_deg: tuple[float, ...]
    mass_scale: tuple[float, ...]
    aerodynamic_scale: tuple[float, ...]
    heating_scale: tuple[float, ...]


@dataclass(frozen=True)
class EntryConfig:
    schema_version: int
    vehicle: Vehicle
    initial: EntryInitialState
    guidance: Guidance
    terminal: Terminal
    constraints: Constraints
    corridor: CorridorDefinition


def _vector3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise MissionConfigError(f"{name} must contain exactly three numbers")
    return tuple(_number(item, f"{name}[{index}]") for index, item in enumerate(value))  # type: ignore[return-value]


def load_entry_config(path: str | Path) -> EntryConfig:
    raw = _object(_load(path), "entry configuration", {"schema_version", "vehicle", "initial", "guidance", "terminal", "constraints", "corridor"})
    if raw["schema_version"] != 1:
        raise MissionConfigError("entry schema_version must be 1")
    vehicle = _object(raw["vehicle"], "vehicle", {"mass_kg", "reference_area_m2", "reference_length_m", "centre_of_gravity_m", "moment_reference_m", "nose_radius_m"})
    initial = _object(raw["initial"], "initial", {"altitude_m", "velocity_m_s", "flight_path_angle_deg", "latitude_deg", "longitude_deg"})
    guidance = _object(raw["guidance"], "guidance", {"angle_of_attack_deg", "bank_angle_deg"})
    terminal = _object(raw["terminal"], "terminal", {"mach", "altitude_m", "velocity_m_s", "maximum_time_s", "skip_margin_m"})
    constraints = _object(raw["constraints"], "constraints", {"dynamic_pressure_pa", "load_factor_g", "heat_flux_w_m2", "hard_terminate"})
    corridor = _object(raw["corridor"], "corridor", {"velocity_m_s", "flight_path_angle_deg", "angle_of_attack_deg", "mass_scale", "aerodynamic_scale", "heating_scale"})
    if not isinstance(constraints["hard_terminate"], bool):
        raise MissionConfigError("constraints.hard_terminate must be boolean")
    result = EntryConfig(
        1,
        Vehicle(
            _number(vehicle["mass_kg"], "vehicle.mass_kg", positive=True),
            _number(vehicle["reference_area_m2"], "vehicle.reference_area_m2", positive=True),
            _number(vehicle["reference_length_m"], "vehicle.reference_length_m", positive=True),
            _vector3(vehicle["centre_of_gravity_m"], "vehicle.centre_of_gravity_m"),
            _vector3(vehicle["moment_reference_m"], "vehicle.moment_reference_m"),
            _number(vehicle["nose_radius_m"], "vehicle.nose_radius_m", positive=True),
        ),
        EntryInitialState(*(_number(initial[name], f"initial.{name}") for name in ("altitude_m", "velocity_m_s", "flight_path_angle_deg", "latitude_deg", "longitude_deg"))),
        Guidance(_number(guidance["angle_of_attack_deg"], "guidance.angle_of_attack_deg"), _number(guidance["bank_angle_deg"], "guidance.bank_angle_deg")),
        Terminal(
            _number(terminal["mach"], "terminal.mach", positive=True),
            _number(terminal["altitude_m"], "terminal.altitude_m", nonnegative=True),
            _number(terminal["velocity_m_s"], "terminal.velocity_m_s", nonnegative=True),
            _number(terminal["maximum_time_s"], "terminal.maximum_time_s", positive=True),
            _number(terminal["skip_margin_m"], "terminal.skip_margin_m", positive=True),
        ),
        Constraints(
            _number(constraints["dynamic_pressure_pa"], "constraints.dynamic_pressure_pa", positive=True),
            _number(constraints["load_factor_g"], "constraints.load_factor_g", positive=True),
            _number(constraints["heat_flux_w_m2"], "constraints.heat_flux_w_m2", positive=True),
            constraints["hard_terminate"],
        ),
        CorridorDefinition(*(_numbers(corridor[name], f"corridor.{name}", positive=name not in {"flight_path_angle_deg", "angle_of_attack_deg"}) for name in ("velocity_m_s", "flight_path_angle_deg", "angle_of_attack_deg", "mass_scale", "aerodynamic_scale", "heating_scale"))),
    )
    if not 0.0 < result.initial.velocity_m_s or not -90.0 < result.initial.flight_path_angle_deg < 90.0:
        raise MissionConfigError("entry velocity must be positive and flight-path angle must lie between -90 and 90 degrees")
    return result


@dataclass(frozen=True)
class AeroCaseGrid:
    schema_version: int
    altitudes_m: tuple[float, ...]
    mach: tuple[float, ...]
    angle_of_attack_deg: tuple[float, ...]
    wall_temperature_k: float


def load_aero_cases(path: str | Path) -> AeroCaseGrid:
    raw = _object(_load(path), "aero cases", {"schema_version", "altitudes_m", "mach", "angle_of_attack_deg", "wall_temperature_k"})
    if raw["schema_version"] != 1:
        raise MissionConfigError("aero-case schema_version must be 1")
    return AeroCaseGrid(
        1, _numbers(raw["altitudes_m"], "altitudes_m", positive=True),
        _numbers(raw["mach"], "mach", positive=True),
        _numbers(raw["angle_of_attack_deg"], "angle_of_attack_deg"),
        _number(raw["wall_temperature_k"], "wall_temperature_k", positive=True),
    )
