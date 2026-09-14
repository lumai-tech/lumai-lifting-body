"""Low-fidelity hypersonic panel aerodynamics and convective heating.

The Modified-Newtonian pressure integration and Kemp-Rose-Detra/Lees heating
decomposition are selectively adapted from FOSTRAD (University of
Strathclyde et al., 2021, MPL-2.0).  See ``NOTICE.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from rfd.analysis_mesh import AnalysisMesh, RadiusEstimate, compute_visible_facets
from rfd.mission_config import MeshSettings, Vehicle


@dataclass(frozen=True)
class FlowState:
    density_kg_m3: float
    pressure_pa: float
    temperature_k: float
    velocity_m_s: float
    mach: float
    gamma: float = 1.4


@dataclass(frozen=True)
class AerodynamicResult:
    force_n: np.ndarray
    moment_n_m: np.ndarray
    coefficient_force_body: np.ndarray
    coefficient_moment_body: np.ndarray
    cd: float
    cl: float
    cy: float
    centre_of_pressure_m: np.ndarray
    cp_max: float
    panel_cp: np.ndarray
    visible: np.ndarray


@dataclass(frozen=True)
class HeatingResult:
    local_heat_flux_w_m2: np.ndarray
    peak_heat_flux_w_m2: float
    integrated_heat_rate_w: float
    sutton_graves_w_m2: float
    peak_is_clamp_limited: bool


def _visible_mask(
    mesh: AnalysisMesh,
    direction: np.ndarray,
    mesh_settings: MeshSettings,
    occlusion: bool,
    visible: np.ndarray | None,
) -> np.ndarray:
    """Return the exposed-facet mask, reusing a caller-supplied one if given.

    Visibility depends on the mesh, the direction and the settings only, so a
    caller sweeping flow states at one attitude may compute it once and pass it
    in.  A supplied mask must come from ``compute_visible_facets`` for the same
    mesh, direction and settings; only its shape can be checked here.
    """

    if visible is None:
        return compute_visible_facets(mesh, direction, mesh_settings, occlusion=occlusion)
    mask = np.asarray(visible, dtype=bool)
    if mask.shape != (len(mesh.faces),):
        raise ValueError(f"visible mask needs one entry per face; got {mask.shape} for {len(mesh.faces)} faces")
    return mask


def flow_direction(angle_of_attack_deg: float, sideslip_deg: float = 0.0) -> np.ndarray:
    alpha, beta = math.radians(angle_of_attack_deg), math.radians(sideslip_deg)
    vector = np.array([math.cos(alpha) * math.cos(beta), math.sin(beta), math.sin(alpha) * math.cos(beta)])
    return vector / np.linalg.norm(vector)


def modified_newtonian_cp_max(mach: float, gamma: float = 1.4) -> float:
    """Perfect-gas stagnation pressure coefficient behind a normal shock."""

    if mach <= 1.0 or gamma <= 1.0:
        raise ValueError("Modified Newtonian flow requires Mach > 1 and gamma > 1")
    pressure_ratio = (
        (0.5 * (gamma + 1.0) * mach * mach) ** (gamma / (gamma - 1.0))
        * ((gamma + 1.0) / (2.0 * gamma * mach * mach - (gamma - 1.0))) ** (1.0 / (gamma - 1.0))
    )
    return 2.0 * (pressure_ratio - 1.0) / (gamma * mach * mach)


def evaluate_panel_aerodynamics(
    mesh: AnalysisMesh,
    flow: FlowState,
    vehicle: Vehicle,
    direction: np.ndarray,
    mesh_settings: MeshSettings,
    *,
    occlusion: bool = True,
    visible: np.ndarray | None = None,
) -> AerodynamicResult:
    """Integrate pressure forces and moments over exposed windward panels."""

    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    tri = mesh.trimesh()
    visible = _visible_mask(mesh, direction, mesh_settings, occlusion, visible)
    incidence = np.maximum(-(tri.face_normals @ direction), 0.0)
    cp_max = modified_newtonian_cp_max(flow.mach, flow.gamma)
    panel_cp = cp_max * incidence**2
    panel_cp[~visible] = 0.0
    dynamic_pressure = 0.5 * flow.density_kg_m3 * flow.velocity_m_s**2
    panel_force = dynamic_pressure * panel_cp[:, None] * tri.area_faces[:, None] * -tri.face_normals
    force = np.sum(panel_force, axis=0)
    reference = np.asarray(vehicle.moment_reference_m)
    panel_moment = np.cross(tri.triangles_center - reference, panel_force)
    moment = np.sum(panel_moment, axis=0)
    force_coefficient = force / (dynamic_pressure * vehicle.reference_area_m2)
    moment_coefficient = moment / (dynamic_pressure * vehicle.reference_area_m2 * vehicle.reference_length_m)
    drag_axis = direction
    lift_seed = np.array([0.0, 0.0, 1.0])
    lift_axis = lift_seed - np.dot(lift_seed, drag_axis) * drag_axis
    if np.linalg.norm(lift_axis) < 1e-10:
        lift_axis = np.array([-1.0, 0.0, 0.0])
    lift_axis /= np.linalg.norm(lift_axis)
    side_axis = np.cross(lift_axis, drag_axis)
    total_pressure_force = np.linalg.norm(force)
    if total_pressure_force > 0.0:
        # Minimum-norm point whose cross product with total force recreates
        # the moment about the selected reference point.
        centre_of_pressure = reference + np.cross(force, moment) / total_pressure_force**2
    else:
        centre_of_pressure = np.full(3, np.nan)
    return AerodynamicResult(
        force, moment, force_coefficient, moment_coefficient,
        float(np.dot(force_coefficient, drag_axis)),
        float(np.dot(force_coefficient, lift_axis)),
        float(np.dot(force_coefficient, side_axis)),
        centre_of_pressure, cp_max, panel_cp, visible,
    )


def kemp_rose_detra_heat_flux(density_kg_m3: float, velocity_m_s: float, radius_m: np.ndarray | float) -> np.ndarray:
    """FOSTRAD KRD super-catalytic stagnation correlation in SI units."""

    radius = np.asarray(radius_m, dtype=float)
    if density_kg_m3 < 0.0 or velocity_m_s < 0.0 or np.any(radius <= 0.0):
        raise ValueError("density and velocity must be non-negative and radius positive")
    return 110.34e6 / np.sqrt(radius) * math.sqrt(density_kg_m3 / 1.225) * (velocity_m_s / 7925.0) ** 3.15


def sutton_graves_heat_flux(density_kg_m3: float, velocity_m_s: float, radius_m: float, coefficient: float = 1.83e-4) -> float:
    """Earth-air stagnation heat-flux proxy in W/m²."""

    if density_kg_m3 < 0.0 or velocity_m_s < 0.0 or radius_m <= 0.0:
        raise ValueError("density and velocity must be non-negative and radius positive")
    return coefficient * math.sqrt(density_kg_m3 / radius_m) * velocity_m_s**3


def evaluate_panel_heating(
    mesh: AnalysisMesh,
    radii: RadiusEstimate,
    flow: FlowState,
    vehicle: Vehicle,
    direction: np.ndarray,
    mesh_settings: MeshSettings,
    *,
    occlusion: bool = True,
    visible: np.ndarray | None = None,
) -> HeatingResult:
    """Evaluate KRD stagnation heating with a simple Lees surface distribution."""

    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    tri = mesh.trimesh()
    visible = _visible_mask(mesh, direction, mesh_settings, occlusion, visible)
    incidence = np.maximum(-(tri.face_normals @ direction), 0.0)
    stagnation = kemp_rose_detra_heat_flux(flow.density_kg_m3, flow.velocity_m_s, radii.face_conditioned_m)
    local = stagnation * (0.1 + 0.9 * incidence)
    local[~visible] = 0.0
    active = ~mesh.closure_faces
    # KRD flux scales as radius**-0.5, so a face whose radius came from the
    # minimum_radius_m clamp rather than from the fit reports a peak set by that
    # setting, not by the geometry.  Say so instead of leaving it indistinguishable.
    peak_index = int(np.argmax(local)) if local.size else -1
    clamped_faces = radii.clamped_vertices[tri.faces].any(axis=1)
    peak_is_clamp_limited = bool(peak_index >= 0 and local[peak_index] > 0.0 and clamped_faces[peak_index])
    return HeatingResult(
        local, float(local.max(initial=0.0)), float(np.sum(local[active] * tri.area_faces[active])),
        sutton_graves_heat_flux(flow.density_kg_m3, flow.velocity_m_s, vehicle.nose_radius_m),
        peak_is_clamp_limited,
    )


def static_derivatives(evaluator: callable, alpha_deg: float, beta_deg: float = 0.0, step_deg: float = 0.25) -> dict[str, float]:
    """Central finite-difference static slopes per radian from an evaluator."""

    if step_deg <= 0.0:
        raise ValueError("step_deg must be positive")
    step_rad = math.radians(step_deg)
    plus_alpha, minus_alpha = evaluator(alpha_deg + step_deg, beta_deg), evaluator(alpha_deg - step_deg, beta_deg)
    plus_beta, minus_beta = evaluator(alpha_deg, beta_deg + step_deg), evaluator(alpha_deg, beta_deg - step_deg)
    return {
        "cm_alpha_per_rad": float((plus_alpha.coefficient_moment_body[1] - minus_alpha.coefficient_moment_body[1]) / (2.0 * step_rad)),
        "cn_beta_per_rad": float((plus_beta.coefficient_moment_body[2] - minus_beta.coefficient_moment_body[2]) / (2.0 * step_rad)),
        "cl_beta_per_rad": float((plus_beta.coefficient_moment_body[0] - minus_beta.coefficient_moment_body[0]) / (2.0 * step_rad)),
    }
