"""STL conditioning, refinement, visibility and curvature diagnostics.

OpenVSP owns surface tessellation.  This module only checks and subdivides an
existing triangle surface; it is intentionally not a general mesh generator.

The refinement/visibility/curvature decomposition follows FOSTRAD, University
of Strathclyde et al. (2021), MPL-2.0.  The headless ray implementation and
Python data model are new adaptations.  See ``NOTICE.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh
from trimesh.curvature import discrete_gaussian_curvature_measure, discrete_mean_curvature_measure

from rfd.mission_config import MeshSettings


class MeshError(ValueError):
    """An analysis mesh fails a conservative acceptance check."""


# How far a curvature sample may sit from a mesh vertex, as a fraction of body
# scale, before the sidecar is treated as describing a different geometry.
CURVATURE_MAP_TOLERANCE_FRACTION = 0.02

# Largest share of surface area and of volume a discarded shell may hold before
# it counts as a second body rather than stray exported geometry.
COMPONENT_DEBRIS_AREA_FRACTION = 0.001
COMPONENT_DEBRIS_VOLUME_FRACTION = 1e-6


@dataclass(frozen=True)
class MeshAudit:
    vertex_count: int
    face_count: int
    component_count: int
    boundary_edge_count: int
    nonmanifold_edge_count: int
    watertight: bool
    winding_consistent: bool
    volume_m3: float
    area_m2: float
    bounds_m: tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class DiscardedComponent:
    """One connected shell dropped from a third-party mesh before analysis."""

    face_count: int
    area_m2: float
    volume_m3: float
    extents_m: tuple[float, float, float]


@dataclass(frozen=True)
class AnalysisMesh:
    vertices_m: np.ndarray
    faces: np.ndarray
    closure_faces: np.ndarray
    audit: MeshAudit
    source_path: Path | None = None
    discarded_components: tuple[DiscardedComponent, ...] = ()

    def trimesh(self) -> trimesh.Trimesh:
        return trimesh.Trimesh(vertices=self.vertices_m.copy(), faces=self.faces.copy(), process=False)


@dataclass(frozen=True)
class RadiusEstimate:
    vertex_raw_m: np.ndarray
    vertex_conditioned_m: np.ndarray
    face_raw_m: np.ndarray
    face_conditioned_m: np.ndarray
    unresolved_vertices: np.ndarray
    clamped_vertices: np.ndarray
    # ``concave_vertices`` reports where the dominant curvature bends inward,
    # which on a saddle says little: this body is 90% saddle-shaped, so which of
    # the two curvatures is larger is close to arbitrary.  ``pocket_vertices``
    # is the stricter test that both curvatures bend inward, and only that one
    # withdraws a panel from stagnation heating.
    concave_vertices: np.ndarray
    planar_vertices: np.ndarray
    pocket_vertices: np.ndarray


def _edge_counts(mesh: trimesh.Trimesh) -> tuple[int, int]:
    if len(mesh.edges_unique) == 0:
        return 0, 0
    counts = np.bincount(mesh.edges_unique_inverse, minlength=len(mesh.edges_unique))
    return int(np.count_nonzero(counts == 1)), int(np.count_nonzero(counts > 2))


def _audit(mesh: trimesh.Trimesh) -> MeshAudit:
    boundary, nonmanifold = _edge_counts(mesh)
    face_count = len(mesh.faces)
    if face_count:
        adjacency = np.asarray(mesh.face_adjacency, dtype=int)
        rows = np.concatenate((adjacency[:, 0], adjacency[:, 1])) if len(adjacency) else np.array([], dtype=int)
        columns = np.concatenate((adjacency[:, 1], adjacency[:, 0])) if len(adjacency) else np.array([], dtype=int)
        graph = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(face_count, face_count)).tocsr()
        component_count = int(connected_components(graph, directed=False, return_labels=False))
    else:
        component_count = 0
    bounds = tuple(tuple(float(value) for value in row) for row in mesh.bounds)
    return MeshAudit(
        len(mesh.vertices), len(mesh.faces), component_count, boundary, nonmanifold,
        bool(mesh.is_watertight), bool(mesh.is_winding_consistent), float(mesh.volume),
        float(mesh.area), bounds,  # type: ignore[arg-type]
    )


def _accepted(audit: MeshAudit) -> bool:
    return (
        audit.component_count == 1 and audit.boundary_edge_count == 0
        and audit.nonmanifold_edge_count == 0 and audit.watertight
        and audit.winding_consistent and math.isfinite(audit.volume_m3)
        and audit.volume_m3 > 0.0 and audit.area_m2 > 0.0
    )


def _closure_mask(mesh: trimesh.Trimesh, tolerance_fraction: float) -> np.ndarray:
    span = max(float(np.ptp(mesh.vertices[:, 0])), 1e-12)
    aft_x = float(mesh.vertices[:, 0].max())
    centres = mesh.triangles_center
    return (np.abs(centres[:, 0] - aft_x) <= tolerance_fraction * span) & (np.abs(mesh.face_normals[:, 0]) > 0.8)


def condition_mesh(mesh: trimesh.Trimesh, settings: MeshSettings, *, source_path: Path | None = None) -> AnalysisMesh:
    """Conservatively condition and require a closed single-shell surface."""

    if mesh.faces.ndim != 2 or mesh.faces.shape[1] != 3 or not np.all(np.isfinite(mesh.vertices)):
        raise MeshError("mesh must contain finite triangular geometry")
    conditioned = mesh.copy()
    scale = max(float(np.ptp(conditioned.vertices, axis=0).max()), 1e-12)
    tolerance = settings.merge_tolerance_fraction * scale
    digits = max(0, int(math.ceil(-math.log10(tolerance))))
    conditioned.merge_vertices(digits_vertex=digits)
    if hasattr(conditioned, "unique_faces"):
        conditioned.update_faces(conditioned.unique_faces())
    if hasattr(conditioned, "nondegenerate_faces"):
        conditioned.update_faces(conditioned.nondegenerate_faces(height=settings.degenerate_area_fraction * scale))
    conditioned.remove_unreferenced_vertices()
    conditioned.fix_normals(multibody=False)
    audit = _audit(conditioned)
    if not _accepted(audit):
        raise MeshError(
            "mesh rejected: expected one watertight, consistently wound manifold shell; "
            f"components={audit.component_count}, boundary_edges={audit.boundary_edge_count}, "
            f"nonmanifold_edges={audit.nonmanifold_edge_count}, volume_m3={audit.volume_m3:.6g}"
        )
    closure = _closure_mask(conditioned, max(settings.merge_tolerance_fraction * 10.0, 1e-7))
    return AnalysisMesh(np.asarray(conditioned.vertices), np.asarray(conditioned.faces), closure, audit, source_path)


def _merge_digits(mesh: trimesh.Trimesh, settings: MeshSettings) -> int:
    scale = max(float(np.ptp(mesh.vertices, axis=0).max()), 1e-12)
    return max(0, int(math.ceil(-math.log10(settings.merge_tolerance_fraction * scale))))


def _select_largest_component(
    mesh: trimesh.Trimesh, settings: MeshSettings
) -> tuple[trimesh.Trimesh, tuple[DiscardedComponent, ...]]:
    """Keep the largest shell of a third-party mesh, refusing real second bodies.

    Exported CAD often carries stray zero-volume triangles that leave the whole
    file non-manifold while the vehicle shell itself is clean.  Dropping those is
    lossless: no vertex moves and no gap is bridged.  A component with real area
    or volume is a second body, which this pipeline does not model, and must
    fail rather than be silently thrown away.
    """

    candidate = mesh.copy()
    candidate.merge_vertices(digits_vertex=_merge_digits(candidate, settings))
    candidate.remove_unreferenced_vertices()
    parts = candidate.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh, ()
    ordered = sorted(parts, key=lambda part: float(part.area), reverse=True)
    kept, dropped = ordered[0], ordered[1:]
    total = float(candidate.area)
    discarded: list[DiscardedComponent] = []
    for part in dropped:
        with np.errstate(invalid="ignore", divide="ignore"):
            volume = float(part.volume)
        area = float(part.area)
        if area > COMPONENT_DEBRIS_AREA_FRACTION * max(total, 1e-12) or abs(volume) > COMPONENT_DEBRIS_VOLUME_FRACTION * abs(float(kept.volume)):
            raise MeshError(
                f"mesh holds {len(parts)} shells and one carries {area:.6g} m2 and {volume:+.6g} m3; "
                "that is a second body, not stray geometry, and multi-body analysis is unsupported"
            )
        discarded.append(DiscardedComponent(len(part.faces), area, volume, tuple(float(value) for value in part.extents)))
    return kept, tuple(discarded)


def load_and_validate_mesh(path: str | Path, settings: MeshSettings, *, largest_component: bool = False) -> AnalysisMesh:
    """Load an OpenVSP STL without automatic repair and validate it.

    ``largest_component`` is for third-party meshes only, and never repairs
    geometry: it drops stray shells and reports exactly what it dropped.
    """

    source = Path(path)
    loaded: Any = trimesh.load_mesh(source, process=False)
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) != 1:
            raise MeshError("STL must contain exactly one mesh")
        loaded = next(iter(loaded.geometry.values()))
    if not isinstance(loaded, trimesh.Trimesh):
        raise MeshError("STL did not contain a triangle mesh")
    discarded: tuple[DiscardedComponent, ...] = ()
    if largest_component:
        loaded, discarded = _select_largest_component(loaded, settings)
    conditioned = condition_mesh(loaded, settings, source_path=source)
    return replace(conditioned, discarded_components=discarded) if discarded else conditioned


def refine_analysis_mesh(mesh: AnalysisMesh, settings: MeshSettings) -> AnalysisMesh:
    """Subdivide uniformly without smoothing until panel area or resource limits apply.

    Every face is split on every pass so neighbours stay conforming.  Splitting
    only the oversized faces leaves T-junctions where a split face meets an
    unsplit one, which tears the shell into open components.
    """

    refined = mesh.trimesh()
    vertices, faces = np.asarray(refined.vertices), np.asarray(refined.faces)
    parent = np.arange(len(faces))
    passes = 0
    for _ in range(settings.max_refinement_iterations):
        if float(refined.area_faces.max(initial=0.0)) <= settings.max_panel_area_m2:
            break
        if 4 * len(faces) > settings.max_faces:
            raise MeshError(f"refinement would create {4 * len(faces)} faces, above max_faces={settings.max_faces}")
        vertices, faces, children = trimesh.remesh.subdivide(vertices, faces, return_index=True)
        inherited = np.empty(len(faces), dtype=int)
        for source, targets in children.items():
            inherited[np.asarray(targets, dtype=int)] = parent[int(source)]
        parent = inherited
        refined = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        passes += 1
    if passes == 0:
        return mesh
    refined.fix_normals(multibody=False)
    audit = _audit(refined)
    if not _accepted(audit):
        raise MeshError("refinement damaged mesh topology")
    return AnalysisMesh(np.asarray(refined.vertices), np.asarray(refined.faces), mesh.closure_faces[parent], audit,
                        mesh.source_path, mesh.discarded_components)


def compute_visible_facets(mesh: AnalysisMesh, flow_direction: np.ndarray, settings: MeshSettings, *, occlusion: bool = True) -> np.ndarray:
    """Return windward facets with an unobstructed line of sight upstream.

    ``flow_direction`` is the relative-gas direction in body axes.  An exposed
    nose normal therefore points opposite to it.
    """

    flow = np.asarray(flow_direction, dtype=float)
    norm = float(np.linalg.norm(flow))
    if not math.isfinite(norm) or norm == 0.0:
        raise ValueError("flow_direction must be a finite non-zero vector")
    flow /= norm
    tri = mesh.trimesh()
    incidence = -(tri.face_normals @ flow)
    candidates = (incidence > 0.0) & ~mesh.closure_faces
    if not occlusion or not np.any(candidates):
        return candidates
    scale = max(float(np.ptp(tri.vertices, axis=0).max()), 1e-12)
    upstream = -flow
    origins = tri.triangles_center[candidates] + upstream * (settings.visibility_epsilon_fraction * scale)
    directions = np.repeat(upstream[None, :], len(origins), axis=0)
    try:
        shadowed = np.asarray(tri.ray.intersects_any(origins, directions), dtype=bool)
    except (ModuleNotFoundError, ImportError) as exc:
        raise MeshError("ray visibility requires the mission 'rtree' dependency") from exc
    visible = candidates.copy()
    visible[np.flatnonzero(candidates)] &= ~shadowed
    if not np.any(visible):
        # The facets closest to the flow cannot be occluded by a closed shell,
        # so an empty result means the rays are re-hitting their own facet.
        raise MeshError(
            f"occlusion shadowed all {int(candidates.sum())} windward facets; "
            f"visibility_epsilon_fraction={settings.visibility_epsilon_fraction:g} offsets ray origins "
            f"{settings.visibility_epsilon_fraction * scale:.3g} m, below this mesh's numerical floor"
        )
    return visible


def _radius_from_curvatures(k1: np.ndarray, k2: np.ndarray, settings: MeshSettings) -> np.ndarray:
    """Return the local radius implied by two principal curvatures.

    Two significant curvatures give their geometric-mean radius and one gives
    its own, but switching branches at the significance threshold is
    discontinuous: the two forms differ by sqrt(largest / significant) there.
    On the reference body that reaches 2.5x at the 90th percentile and moves
    local heat flux by a quarter between neighbouring panels, for no physical
    reason.  Blend across a band instead, which keeps both limits exact -- a
    sphere still returns its radius, a cylinder still returns its own.
    """

    significant = 1.0 / settings.maximum_radius_m
    largest = np.maximum(np.abs(k1), np.abs(k2))
    smallest = np.minimum(np.abs(k1), np.abs(k2))
    single = 1.0 / np.maximum(largest, 1e-300)
    paired = 1.0 / np.sqrt(np.maximum(largest * smallest, 1e-300))
    fraction = np.clip(smallest / significant - 1.0, 0.0, 1.0)
    weight = fraction * fraction * (3.0 - 2.0 * fraction)  # smoothstep, C1 at both ends
    blended = (1.0 - weight) * single + weight * paired
    radius = np.where(largest > significant, blended, settings.maximum_radius_m)
    # A non-finite curvature must not fall through the comparison above into the
    # flat branch, which is the coolest answer and would hide the failure.
    return np.where(np.isfinite(k1) & np.isfinite(k2), radius, np.nan)


@dataclass(frozen=True)
class SurfaceCurvature:
    """Analytic principal curvatures sampled on the exporter's own surface."""

    points_m: np.ndarray
    k1_per_m: np.ndarray
    k2_per_m: np.ndarray


def load_surface_curvature(path: str | Path) -> SurfaceCurvature:
    """Load the curvature sidecar written beside an analysis STL."""

    source = Path(path)
    try:
        arrays = np.load(source, allow_pickle=False)
        fields = tuple(arrays[name] for name in ("points_m", "k1_per_m", "k2_per_m"))
    except (OSError, KeyError, ValueError) as exc:
        raise MeshError(f"cannot load surface curvature from {source}: {exc}") from exc
    points, k1, k2 = (np.asarray(field, dtype=float) for field in fields)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0 or k1.shape != k2.shape or len(k1) != len(points):
        raise MeshError("surface curvature must hold one finite k1 and k2 per sampled point")
    if not (np.all(np.isfinite(points)) and np.all(np.isfinite(k1)) and np.all(np.isfinite(k2))):
        raise MeshError("surface curvature contains non-finite values")
    return SurfaceCurvature(points, k1, k2)


def panel_scale(mesh: AnalysisMesh) -> float:
    """Return the characteristic panel width, the scale a mesh can resolve.

    Taken from mean face area rather than mean edge length: a mesh may be
    strongly anisotropic -- a lofted cylinder carries millimetre edges around
    its circumference and half-metre ones along its axis -- and the mean edge
    then describes neither direction.
    """

    tri = mesh.trimesh()
    return float(math.sqrt(max(float(tri.area_faces.mean()), 1e-300)))


def carry_tolerance(mesh: AnalysisMesh) -> float:
    """Return how far curvature sampled on this mesh may sit from a refinement.

    Uniform subdivision places every new vertex on an existing edge, so the
    distance from any refined vertex to its nearest original one is at most
    half the longest edge.
    """

    tri = mesh.trimesh()
    endpoints = tri.vertices[tri.edges_unique]
    return 0.5 * float(np.linalg.norm(endpoints[:, 0] - endpoints[:, 1], axis=1).max())


def mesh_curvature(mesh: AnalysisMesh, settings: MeshSettings) -> SurfaceCurvature:
    """Estimate principal curvatures from the triangles alone.

    For a mesh with no analytic surface behind it -- a third-party STL -- this
    is the only source of curvature available.  It integrates Gaussian and mean
    curvature over a ball whose radius is a multiple of the mean edge, which
    both averages over the facets and sets an explicit resolution scale.

    Accurate to 1-2% on geometry the mesh resolves, but it cannot recover
    curvature the tessellation does not carry, so pair it with
    ``curvature_resolvability``.  Prefer the exporter's analytic sidecar
    wherever one exists.
    """

    tri = mesh.trimesh()
    k1, k2 = _meyer_curvatures(tri, settings.mesh_ball_edge_multiple * panel_scale(mesh))
    return SurfaceCurvature(np.asarray(tri.vertices), k1, k2)


def _meyer_curvatures(tri: trimesh.Trimesh, ball: float) -> tuple[np.ndarray, np.ndarray]:
    """Return principal curvatures from ball-integrated discrete measures."""

    support = math.pi * ball * ball
    gaussian = np.asarray(discrete_gaussian_curvature_measure(tri, tri.vertices, ball)) / support
    mean = np.asarray(discrete_mean_curvature_measure(tri, tri.vertices, ball)) / support
    # Mesh noise can drive the discriminant negative, which no real surface can
    # do; clamping there collapses the two curvatures onto the mean.
    root = np.sqrt(np.maximum(mean * mean - gaussian, 0.0))
    # trimesh reports convex curvature positive; the sidecar and the radius
    # formula both take convex as negative.
    return -(mean + root), -(mean - root)


def curvature_resolvability(mesh: AnalysisMesh, radii: RadiusEstimate, settings: MeshSettings) -> dict[str, float]:
    """Report how far a mesh-derived curvature field can be trusted.

    Ball integration averages over its support, so on a surface whose radii
    span orders of magnitude it regresses towards the local mean: measured on
    the reference body, features below 0.03 m came back 7.2x too blunt and flat
    regions 5.8x too sharp.  What predicts that is the ball radius against the
    *local* radius, and the dynamic range of the field -- not the panel size,
    which improved fourfold across a tessellation sweep while accuracy did not.

    Heating scales as radius**-0.5, so the blunting falls on exactly the sharp,
    hot features.  Forces are unaffected: radii never enter them.
    """

    scale = panel_scale(mesh)
    ball = settings.mesh_ball_edge_multiple * scale
    radius = np.maximum(radii.vertex_conditioned_m, 1e-12)
    finite = radius[np.isfinite(radius)]
    low, high = (float(np.percentile(finite, 1)), float(np.percentile(finite, 99))) if len(finite) else (1.0, 1.0)
    return {
        "panel_scale_m": scale,
        "ball_radius_m": ball,
        "fraction_ball_exceeds_radius": float(np.mean(ball > radius)),
        "fraction_ball_over_quarter_radius": float(np.mean(ball > 0.25 * radius)),
        "radius_dynamic_range": float(high / max(low, 1e-12)),
    }


def curvature_radius_estimate(mesh: AnalysisMesh, curvature: SurfaceCurvature, settings: MeshSettings,
                              *, map_tolerance_m: float | None = None) -> RadiusEstimate:
    """Build local radii from the exporter's analytic curvature.

    A local quadratic fit to the tessellation cannot recover curvature the
    tessellation does not contain: uniform subdivision leaves area and volume
    untouched yet moves the fitted radius by tens of percent.  Sampling the
    surface the exporter actually defined removes that mesh dependence.
    """

    tri = mesh.trimesh()
    scale = max(float(np.ptp(tri.vertices, axis=0).max()), 1e-12)
    distance, nearest = cKDTree(curvature.points_m).query(np.asarray(mesh.vertices_m))
    worst = float(np.max(distance, initial=0.0))
    # Curvature sampled on a coarser mesh of the same body is legitimately an
    # edge length away, so a caller carrying it onto a refined mesh sets its
    # own tolerance rather than being held to the body-scale default.
    tolerance = CURVATURE_MAP_TOLERANCE_FRACTION * scale if map_tolerance_m is None else map_tolerance_m
    if worst > tolerance:
        raise MeshError(
            f"surface curvature samples lie up to {worst:.4g} m from the mesh, above the "
            f"{tolerance:.4g} m tolerance; the curvature does not describe this mesh"
        )
    k1, k2 = curvature.k1_per_m[nearest], curvature.k2_per_m[nearest]
    significant = 1.0 / settings.maximum_radius_m
    raw = _radius_from_curvatures(k1, k2, settings)
    dominant = np.where(np.abs(k1) >= np.abs(k2), k1, k2)
    concave = dominant > significant
    planar = np.abs(dominant) <= significant
    pocket = (k1 > significant) & (k2 > significant)
    raw = np.where(pocket, settings.maximum_radius_m, raw)
    # A mesh estimate can return a non-finite curvature where the support holds
    # too little geometry.  Fail to the minimum radius, the hottest answer, so a
    # failure cannot be mistaken for a flat panel.
    unresolved = ~np.isfinite(raw)
    raw = np.where(unresolved, settings.minimum_radius_m, raw)
    conditioned = np.clip(raw, settings.minimum_radius_m, settings.maximum_radius_m)
    clamped = np.abs(conditioned - raw) > 1e-12
    return RadiusEstimate(
        raw, conditioned, np.mean(raw[tri.faces], axis=1), np.mean(conditioned[tri.faces], axis=1),
        unresolved, clamped, concave, planar, pocket,
    )


def _neighbourhood(mesh: trimesh.Trimesh, vertex: int, rings: int) -> set[int]:
    found, frontier = {vertex}, {vertex}
    neighbours = mesh.vertex_neighbors
    for _ in range(rings):
        frontier = {item for current in frontier for item in neighbours[current]} - found
        found |= frontier
        if not frontier:
            break
    found.discard(vertex)
    return found


def estimate_local_radius(mesh: AnalysisMesh, settings: MeshSettings) -> RadiusEstimate:
    """Estimate curvature radii with local quadratic surface fits.

    This is a headless Python adaptation of FOSTRAD's local principal-
    curvature approach.  Cylindrical regions use their non-zero principal
    curvature; locally planar regions receive the configured maximum radius.

    Only a genuine pocket -- both curvatures bending inward -- is withdrawn from
    stagnation heating.  Testing the dominant curvature alone withdrew about
    half of this body, because a saddle has one curvature of each sign and which
    is larger carries no physical meaning.

    The database pipeline does not use this function: it takes curvature from
    the exporter's sidecar through ``curvature_radius_estimate``, because a fit
    to the tessellation measures the mesh as much as the shape.  This remains
    for meshes with no exporter behind them.
    """

    tri = mesh.trimesh()
    tri.fix_normals(multibody=False)
    vertices, normals = tri.vertices, tri.vertex_normals
    raw = np.full(len(vertices), np.nan)
    concave = np.zeros(len(vertices), dtype=bool)
    planar = np.zeros(len(vertices), dtype=bool)
    pocket = np.zeros(len(vertices), dtype=bool)
    # A curvature smaller than this is indistinguishable from flat at the
    # configured maximum radius, and its fitted sign is numerical noise.
    significant = 1.0 / settings.maximum_radius_m
    for index, (point, normal) in enumerate(zip(vertices, normals)):
        neighbours = sorted(_neighbourhood(tri, index, settings.curvature_neighbour_rings))
        if len(neighbours) < 5:
            continue
        normal_norm = float(np.linalg.norm(normal))
        if not math.isfinite(normal_norm) or normal_norm <= 0.0:
            continue  # degenerate vertex; left unresolved rather than fitted from NaN
        reference = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        tangent_u = np.cross(normal, reference)
        tangent_norm = float(np.linalg.norm(tangent_u))
        if not math.isfinite(tangent_norm) or tangent_norm <= 0.0:
            continue
        tangent_u = tangent_u / tangent_norm
        tangent_v = np.cross(normal, tangent_u)
        delta = vertices[neighbours] - point
        u, v, height = delta @ tangent_u, delta @ tangent_v, delta @ normal
        design = np.column_stack((0.5 * u * u, u * v, 0.5 * v * v, u, v, np.ones_like(u)))
        try:
            coefficients, *_ = np.linalg.lstsq(design, height, rcond=None)
        except np.linalg.LinAlgError:
            continue
        principal = np.linalg.eigvalsh(np.array([[coefficients[0], coefficients[1]], [coefficients[1], coefficients[2]]]))
        dominant = float(principal[np.argmax(np.abs(principal))])
        # With outward normals a convex sphere lies below its tangent plane
        # and therefore has negative fitted curvature. Positive is concave.
        # The threshold matters: an exactly planar neighbourhood fits to a
        # curvature of order 1e-18, whose sign would otherwise decide the label.
        concave[index] = dominant > significant
        # eigvalsh returns ascending order, so the smaller value clearing the
        # threshold means both curvatures bend inward: a genuine pocket, where
        # stagnation heating has no meaning.  A saddle is not a pocket.
        pocket[index] = float(principal[0]) > significant
        planar[index] = float(np.max(np.abs(principal))) <= significant
        raw[index] = float(_radius_from_curvatures(principal[0], principal[1], settings))
    unresolved = ~np.isfinite(raw)
    # A failed fit falls to the minimum radius, not the maximum: heating goes as
    # radius**-0.5, so the maximum is the coolest answer available and would
    # hide the failure in the unsafe direction.  FOSTRAD makes the same choice.
    raw[unresolved] = settings.minimum_radius_m
    raw[pocket] = settings.maximum_radius_m
    conditioned = np.clip(raw, settings.minimum_radius_m, settings.maximum_radius_m)
    clamped = np.abs(conditioned - raw) > 1e-12
    weights = tri.area_faces[:, None]
    face_raw = np.mean(raw[tri.faces], axis=1)
    face_conditioned = np.mean(conditioned[tri.faces], axis=1)
    del weights  # retained formula is deliberately an unweighted local face mean
    return RadiusEstimate(raw, conditioned, face_raw, face_conditioned, unresolved, clamped, concave, planar, pocket)
