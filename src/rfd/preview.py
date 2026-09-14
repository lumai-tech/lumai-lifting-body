"""Small dependency-free SVG previews for the analytic geometry."""

from __future__ import annotations

from dataclasses import dataclass

from rfd.config import Geometry
from rfd.geometry import dimensions_at, sections


@dataclass(frozen=True)
class SurfaceMesh:
    """Triangle mesh data for an interactive 3D viewer."""

    x_m: tuple[float, ...]
    y_m: tuple[float, ...]
    z_m: tuple[float, ...]
    first: tuple[int, ...]
    second: tuple[int, ...]
    third: tuple[int, ...]


def _polyline(points: list[tuple[float, float]], x_min: float, x_max: float, y_min: float, y_max: float, x_offset: float, width: float, height: float) -> str:
    padding = 26.0
    x_scale = (width - 2.0 * padding) / max(x_max - x_min, 1e-12)
    y_scale = (height - 2.0 * padding) / max(y_max - y_min, 1e-12)
    return " ".join(
        f"{x_offset + padding + (x_m - x_min) * x_scale:.2f},{padding + (y_max - y_m) * y_scale:.2f}"
        for x_m, y_m in points
    )


def preview_svg(geometry: Geometry, width: int = 920, height: int = 280) -> str:
    """Render side and planform outlines from the same sampled sections as export."""

    curves = sections(geometry)
    side_upper = [(curve[0].x_m, max(point.z_m for point in curve)) for curve in curves]
    side_lower = [(curve[0].x_m, min(point.z_m for point in curve)) for curve in curves]
    plan_starboard = [(curve[0].x_m, max(point.y_m for point in curve)) for curve in curves]
    plan_port = [(curve[0].x_m, min(point.y_m for point in curve)) for curve in curves]
    deck_starboard = [(curve[0].x_m, dimensions_at(geometry, curve[0].x_m).deck_half_width_m) for curve in curves]
    deck_port = [(x_m, -y_m) for x_m, y_m in deck_starboard]
    half_width = width / 2.0
    x_min, x_max = 0.0, geometry.length_m
    side_min, side_max = min(value for _, value in side_lower), max(value for _, value in side_upper)
    plan_min, plan_max = min(value for _, value in plan_port), max(value for _, value in plan_starboard)
    side_outline = side_upper + list(reversed(side_lower))
    plan_outline = plan_starboard + list(reversed(plan_port))
    deck_outline = deck_starboard + list(reversed(deck_port))
    side_points = _polyline(side_outline, x_min, x_max, side_min, side_max, 0.0, half_width, height)
    side_upper_points = _polyline(side_upper, x_min, x_max, side_min, side_max, 0.0, half_width, height)
    side_lower_points = _polyline(side_lower, x_min, x_max, side_min, side_max, 0.0, half_width, height)
    plan_points = _polyline(plan_outline, x_min, x_max, plan_min, plan_max, half_width, half_width, height)
    deck_points = _polyline(deck_outline, x_min, x_max, plan_min, plan_max, half_width, half_width, height)
    centreline = _polyline([(0.0, 0.0), (geometry.length_m, 0.0)], x_min, x_max, plan_min, plan_max, half_width, half_width, height)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Geometry preview">'
        '<rect width="100%" height="100%" fill="#f8fafc"/>'
        f'<line x1="{half_width:.1f}" y1="16" x2="{half_width:.1f}" y2="{height - 16}" stroke="#cbd5e1"/>'
        f'<polygon points="{side_points}" fill="#dbeafe" stroke="#1e3a8a" stroke-width="1.7"/>'
        f'<polyline points="{side_upper_points}" fill="none" stroke="#c2410c" stroke-width="2.2"/>'
        f'<polyline points="{side_lower_points}" fill="none" stroke="#0369a1" stroke-width="2.0"/>'
        f'<polygon points="{plan_points}" fill="#dbeafe" stroke="#1e3a8a" stroke-width="1.7"/>'
        f'<polygon points="{deck_points}" fill="#fff7ed" stroke="#c2410c" stroke-width="1.7"/>'
        f'<polyline points="{centreline}" fill="none" stroke="#64748b" stroke-width="1" stroke-dasharray="4 4"/>'
        '<text x="14" y="20" font-family="sans-serif" font-size="14" fill="#0f172a">Side profile</text>'
        f'<text x="{half_width + 14:.1f}" y="20" font-family="sans-serif" font-size="14" fill="#0f172a">Planform</text>'
        '<text x="14" y="42" font-family="sans-serif" font-size="11" fill="#475569">orange: upper crown · blue: lower belly</text>'
        f'<text x="{half_width + 14:.1f}" y="42" font-family="sans-serif" font-size="11" fill="#475569">orange: upper deck · nose → aft cut-plane</text>'
        '</svg>'
    )


def surface_mesh(geometry: Geometry) -> SurfaceMesh:
    """Triangulate the sampled sections for a correctly scaled 3D preview."""

    curves = sections(geometry)
    ring_size = len(curves[0]) - 1  # The final point closes each section.
    points = [point for curve in curves for point in curve[:-1]]
    first: list[int] = []
    second: list[int] = []
    third: list[int] = []
    for section_index in range(len(curves) - 1):
        start = section_index * ring_size
        next_start = (section_index + 1) * ring_size
        for point_index in range(ring_size):
            next_point = (point_index + 1) % ring_size
            first.extend((start + point_index, start + next_point))
            second.extend((next_start + point_index, next_start + next_point))
            third.extend((start + next_point, next_start + point_index))
    return SurfaceMesh(
        x_m=tuple(point.x_m for point in points),
        y_m=tuple(point.y_m for point in points),
        z_m=tuple(point.z_m for point in points),
        first=tuple(first),
        second=tuple(second),
        third=tuple(third),
    )
