"""Provenanced aerodynamic/aerothermal tables for trajectory runtime."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from rfd.aerodynamics import FlowState, evaluate_panel_aerodynamics, evaluate_panel_heating, flow_direction
from rfd.analysis_mesh import AnalysisMesh, RadiusEstimate, compute_visible_facets
from rfd.atmosphere import atmosphere
from rfd.mission_config import AeroCaseGrid, MeshSettings, Vehicle


# Version 2 takes local curvature from the exporter's analytic surface rather
# than from a fit to the tessellation, and withdraws a panel from stagnation
# heating only for a true pocket.  Heating values are not comparable with
# version 1, so a stale database must fail rather than interpolate quietly.
DATABASE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class AeroThermalPoint:
    cd: float
    cl: float
    cm: float
    peak_heat_flux_w_m2: float
    integrated_heat_rate_w: float
    sutton_graves_w_m2: float
    extrapolated: bool


@dataclass(frozen=True)
class AeroThermalDatabase:
    altitudes_m: np.ndarray
    mach: np.ndarray
    angle_of_attack_deg: np.ndarray
    cd: np.ndarray
    cl: np.ndarray
    cm: np.ndarray
    peak_heat_flux_w_m2: np.ndarray
    integrated_heat_rate_w: np.ndarray
    sutton_graves_w_m2: np.ndarray
    metadata: dict[str, Any]

    def evaluate(self, altitude_m: float, mach: float, angle_of_attack_deg: float) -> AeroThermalPoint:
        point = np.array([altitude_m, mach, angle_of_attack_deg], dtype=float)
        axes = (self.altitudes_m, self.mach, self.angle_of_attack_deg)
        outside = any(value < axis[0] or value > axis[-1] for value, axis in zip(point, axes))
        values = []
        for field in (self.cd, self.cl, self.cm, self.peak_heat_flux_w_m2, self.integrated_heat_rate_w, self.sutton_graves_w_m2):
            interpolator = RegularGridInterpolator(axes, field, bounds_error=False, fill_value=None)
            values.append(float(interpolator(point[None, :])[0]))
        return AeroThermalPoint(*values, extrapolated=outside or mach < 5.0)

    def assert_compatible(self, geometry_hash: str, vehicle: Vehicle) -> None:
        if self.metadata.get("geometry_sha256") != geometry_hash:
            raise ValueError("aerodynamic database geometry hash does not match geometry configuration")
        expected = self.metadata.get("reference", {})
        actual = {"area_m2": vehicle.reference_area_m2, "length_m": vehicle.reference_length_m}
        if any(abs(float(expected.get(key, -1.0)) - value) > 1e-12 for key, value in actual.items()):
            raise ValueError("aerodynamic database reference dimensions do not match vehicle configuration")


def build_aero_thermal_database(
    mesh: AnalysisMesh,
    radii: RadiusEstimate,
    cases: AeroCaseGrid,
    vehicle: Vehicle,
    mesh_settings: MeshSettings,
    geometry_hash: str,
    *,
    occlusion: bool = True,
    radius_source: str = "unspecified",
    resolvability: dict | None = None,
    mesh_source: dict | None = None,
) -> AeroThermalDatabase:
    shape = (len(cases.altitudes_m), len(cases.mach), len(cases.angle_of_attack_deg))
    fields = [np.zeros(shape) for _ in range(6)]
    # Visibility depends on the mesh, the direction and the settings only, never
    # on flow state, and the grid varies direction with angle of attack alone.
    # One ray pass per attitude therefore replaces one per grid point.  Extend
    # this table if a future axis (sideslip, say) also changes the direction.
    clamp_limited_cases = 0
    directions = [flow_direction(alpha) for alpha in cases.angle_of_attack_deg]
    visibility = [compute_visible_facets(mesh, direction, mesh_settings, occlusion=occlusion) for direction in directions]
    for i, altitude_m in enumerate(cases.altitudes_m):
        environment = atmosphere(altitude_m)
        for j, mach in enumerate(cases.mach):
            velocity = mach * environment.speed_of_sound_m_s
            flow = FlowState(environment.density_kg_m3, environment.pressure_pa, environment.temperature_k, velocity, mach)
            for k in range(len(cases.angle_of_attack_deg)):
                direction, visible = directions[k], visibility[k]
                aero = evaluate_panel_aerodynamics(mesh, flow, vehicle, direction, mesh_settings, occlusion=occlusion, visible=visible)
                heating = evaluate_panel_heating(mesh, radii, flow, vehicle, direction, mesh_settings, occlusion=occlusion, visible=visible)
                values = (aero.cd, aero.cl, aero.coefficient_moment_body[1], heating.peak_heat_flux_w_m2, heating.integrated_heat_rate_w, heating.sutton_graves_w_m2)
                for field, value in zip(fields, values):
                    field[i, j, k] = value
                clamp_limited_cases += int(heating.peak_is_clamp_limited)
    metadata = {
        "schema_version": DATABASE_SCHEMA_VERSION,
        "geometry_sha256": geometry_hash,
        "mesh_sha256": hashlib.sha256(mesh.vertices_m.tobytes() + mesh.faces.tobytes()).hexdigest(),
        "reference": {"area_m2": vehicle.reference_area_m2, "length_m": vehicle.reference_length_m},
        "coordinate_convention": "x nose-to-aft, y right, z up; metres",
        "method": "FOSTRAD-derived Modified Newtonian plus KRD/Lees; exploratory only",
        "supported_domain": "continuum hypersonic Mach >= 5; lower Mach entries are explicitly extrapolative",
        "wall_temperature_k": cases.wall_temperature_k,
        "mesh_source": mesh_source if mesh_source is not None else {},
        # Local heating scales as radius**-0.5, so the curvature conditioning
        # settings, not the geometry, can set the reported peak.  Record what the
        # conditioning did so a consumer can tell a design load from an artefact.
        "radius_conditioning": {
            "minimum_radius_m": mesh_settings.minimum_radius_m,
            "maximum_radius_m": mesh_settings.maximum_radius_m,
            "clamped_vertex_fraction": float(np.mean(radii.clamped_vertices)),
            "concave_vertex_fraction": float(np.mean(radii.concave_vertices)),
            "planar_vertex_fraction": float(np.mean(radii.planar_vertices)),
            "pocket_vertex_fraction": float(np.mean(radii.pocket_vertices)),
            "unresolved_vertex_fraction": float(np.mean(radii.unresolved_vertices)),
            "peak_clamp_limited_case_fraction": clamp_limited_cases / max(int(np.prod(shape)), 1),
            "peak_heat_flux_is_a_diagnostic": "sensitive to minimum_radius_m; integrated_heat_rate_w is not",
            "radius_source": radius_source,
            "resolvability": resolvability if resolvability is not None else {},
        },
    }
    return AeroThermalDatabase(np.array(cases.altitudes_m), np.array(cases.mach), np.array(cases.angle_of_attack_deg), *fields, metadata)


def save_database(database: AeroThermalDatabase, path: str | Path) -> tuple[Path, Path]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, altitudes_m=database.altitudes_m, mach=database.mach,
        angle_of_attack_deg=database.angle_of_attack_deg, cd=database.cd, cl=database.cl, cm=database.cm,
        peak_heat_flux_w_m2=database.peak_heat_flux_w_m2,
        integrated_heat_rate_w=database.integrated_heat_rate_w,
        sutton_graves_w_m2=database.sutton_graves_w_m2,
    )
    metadata_path = output.with_suffix(".json")
    metadata_path.write_text(json.dumps(database.metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output, metadata_path


def load_database(path: str | Path) -> AeroThermalDatabase:
    source = Path(path)
    metadata_path = source.with_suffix(".json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        arrays = np.load(source, allow_pickle=False)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"cannot load aerodynamic database: {exc}") from exc
    if metadata.get("schema_version") != DATABASE_SCHEMA_VERSION:
        raise ValueError("unsupported aerodynamic database schema")
    names = ("altitudes_m", "mach", "angle_of_attack_deg", "cd", "cl", "cm", "peak_heat_flux_w_m2", "integrated_heat_rate_w", "sutton_graves_w_m2")
    missing = set(names) - set(arrays.files)
    if missing:
        raise ValueError(f"aerodynamic database is missing: {', '.join(sorted(missing))}")
    return AeroThermalDatabase(*(arrays[name] for name in names), metadata)
