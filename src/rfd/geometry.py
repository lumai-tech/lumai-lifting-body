"""Analytic geometry sections in OpenVSP-native coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import math

from rfd.config import Geometry, Profile


@dataclass(frozen=True)
class Point:
    """A body point in metres: x nose-to-aft, y right, z up."""

    x_m: float
    y_m: float
    z_m: float


@dataclass(frozen=True)
class Dimensions:
    """Cross-section extents evaluated at one axial position."""

    half_width_m: float
    upper_m: float
    lower_m: float
    deck_half_width_m: float
    deck_height_m: float
    chine_height_m: float


def _signed_power(value: float, power: float) -> float:
    return math.copysign(abs(value) ** power, value)


def _ellipsoid(geometry: Geometry, x_m: float) -> tuple[float, float, float, float]:
    nose = geometry.nose
    semiaxis_x = nose.length_m / (1.0 + nose.attachment_q)
    q = (x_m - semiaxis_x) / semiaxis_x
    scale = math.sqrt(max(0.0, 1.0 - q**2))
    slope = -q / (semiaxis_x * max(scale, 1e-12))
    return scale, slope, semiaxis_x, q


def _ellipsoid_attachment(geometry: Geometry) -> tuple[float, float, float]:
    nose = geometry.nose
    semiaxis_x = nose.length_m / (1.0 + nose.attachment_q)
    scale = math.sqrt(1.0 - nose.attachment_q**2)
    slope = -nose.attachment_q / (semiaxis_x * scale)
    curvature = -1.0 / (semiaxis_x**2 * scale**3)
    return scale, slope, curvature


def _quintic_hermite(
    start: float,
    end: float,
    start_slope: float,
    end_slope: float,
    start_curvature: float,
    end_curvature: float,
    length_m: float,
    fraction: float,
) -> float:
    a0 = start
    a1 = length_m * start_slope
    a2 = length_m**2 * start_curvature / 2.0
    delta_value = end - (a0 + a1 + a2)
    delta_slope = length_m * end_slope - (a1 + 2.0 * a2)
    delta_curvature = length_m**2 * end_curvature - 2.0 * a2
    a3 = 10.0 * delta_value - 4.0 * delta_slope + delta_curvature / 2.0
    a4 = -15.0 * delta_value + 7.0 * delta_slope - delta_curvature
    a5 = 6.0 * delta_value - 3.0 * delta_slope + delta_curvature / 2.0
    return a0 + a1 * fraction + a2 * fraction**2 + a3 * fraction**3 + a4 * fraction**4 + a5 * fraction**5


def _profile(profile: Profile, nose_extent_m: float, nose_slope: float, nose_curvature: float, nose_x_m: float, aft_x_m: float, x_m: float) -> float:
    if x_m <= profile.extremum_x_m:
        return _quintic_hermite(
            nose_extent_m,
            profile.extremum_extent_m,
            nose_slope,
            0.0,
            nose_curvature,
            profile.extremum_curvature_m_inverse,
            profile.extremum_x_m - nose_x_m,
            (x_m - nose_x_m) / (profile.extremum_x_m - nose_x_m),
        )
    return _quintic_hermite(
        profile.extremum_extent_m,
        profile.aft_extent_m,
        0.0,
        profile.aft_slope_m_per_m,
        profile.extremum_curvature_m_inverse,
        profile.aft_curvature_m_inverse,
        aft_x_m - profile.extremum_x_m,
        (x_m - profile.extremum_x_m) / (aft_x_m - profile.extremum_x_m),
    )


def _quartic_point(control_points: tuple[tuple[float, float], ...], fraction: float) -> tuple[float, float]:
    inverse = 1.0 - fraction
    coefficients = (inverse**4, 4.0 * inverse**3 * fraction, 6.0 * inverse**2 * fraction**2, 4.0 * inverse * fraction**3, fraction**4)
    return (
        sum(coefficient * point[0] for coefficient, point in zip(coefficients, control_points)),
        sum(coefficient * point[1] for coefficient, point in zip(coefficients, control_points)),
    )


def _quartic_y_at_x(control_points: tuple[tuple[float, float], ...], x_m: float) -> float:
    low, high = 0.0, 1.0
    for _ in range(48):
        fraction = (low + high) / 2.0
        point_x_m, _ = _quartic_point(control_points, fraction)
        if point_x_m < x_m:
            low = fraction
        else:
            high = fraction
    return _quartic_point(control_points, (low + high) / 2.0)[1]


def _bezier(start: tuple[float, float], first_control: tuple[float, float], second_control: tuple[float, float], end: tuple[float, float], fraction: float) -> tuple[float, float]:
    inverse = 1.0 - fraction
    return (
        inverse**3 * start[0] + 3.0 * inverse**2 * fraction * first_control[0] + 3.0 * inverse * fraction**2 * second_control[0] + fraction**3 * end[0],
        inverse**3 * start[1] + 3.0 * inverse**2 * fraction * first_control[1] + 3.0 * inverse * fraction**2 * second_control[1] + fraction**3 * end[1],
    )


def dimensions_at(geometry: Geometry, x_m: float) -> Dimensions:
    """Evaluate the analytic body and deck dimensions at an axial position."""

    x_m = min(max(x_m, 0.0), geometry.length_m)
    nose, body, planform = geometry.nose, geometry.body, geometry.planform
    if x_m <= nose.length_m:
        scale, _, _, _ = _ellipsoid(geometry, x_m)
        half_width_m = nose.radius_y_m * scale
        upper_m = nose.upper_radius_m * scale
        lower_m = nose.lower_radius_m * scale
    else:
        attachment_scale, attachment_slope, attachment_curvature = _ellipsoid_attachment(geometry)
        width_start_m = nose.radius_y_m * attachment_scale
        width_start_slope = nose.radius_y_m * attachment_slope
        width_end_m = body.width_m / 2.0
        width_end_slope = math.tan(math.radians(planform.aft_edge_angle_deg))
        control_points = (
            (nose.length_m, width_start_m),
            (nose.length_m + planform.nose_handle_m, width_start_m + width_start_slope * planform.nose_handle_m),
            (planform.control_x_m, planform.control_width_m / 2.0),
            (geometry.length_m - planform.aft_handle_m, width_end_m - width_end_slope * planform.aft_handle_m),
            (geometry.length_m, width_end_m),
        )
        half_width_m = _quartic_y_at_x(control_points, x_m)
        upper_m = _profile(
            geometry.upper_profile,
            nose.upper_radius_m * attachment_scale,
            nose.upper_radius_m * attachment_slope,
            nose.upper_radius_m * attachment_curvature,
            nose.length_m,
            geometry.length_m,
            x_m,
        )
        lower_m = _profile(
            geometry.lower_profile,
            nose.lower_radius_m * attachment_scale,
            nose.lower_radius_m * attachment_slope,
            nose.lower_radius_m * attachment_curvature,
            nose.length_m,
            geometry.length_m,
            x_m,
        )
    deck = geometry.deck
    chine_height_m = upper_m * deck.chine_height_fraction
    return Dimensions(
        half_width_m=half_width_m,
        upper_m=upper_m,
        lower_m=lower_m,
        deck_half_width_m=half_width_m * deck.width_ratio,
        deck_height_m=upper_m - chine_height_m,
        chine_height_m=chine_height_m,
    )


def section_at(geometry: Geometry, x_m: float) -> tuple[Point, ...]:
    """Return one closed, counter-clockwise OpenVSP section.

    The sample counts give 32 segments.  OpenVSP splits a closed EditCurve at
    its half-parameter when skinning a fuselage, so an odd segment count leaves
    no control point there and the exported loft opens along one seam.
    """

    dimensions = dimensions_at(geometry, x_m)
    half_width_m = dimensions.half_width_m
    lower_m = dimensions.lower_m
    deck_half_width_m = dimensions.deck_half_width_m
    deck_height_m = dimensions.deck_height_m
    chine_height_m = dimensions.chine_height_m
    width_power = 2.0 / geometry.body.width_exponent
    height_power = 2.0 / geometry.body.height_exponent
    deck_width_power = 2.0 / geometry.deck.width_exponent
    deck_height_power = 2.0 / geometry.deck.section_height_exponent
    blend_tangent_m = min(geometry.deck.chine_blend_fraction * dimensions.upper_m, chine_height_m / 2.0)
    points = [Point(x_m, half_width_m, 0.0)]
    for index in range(1, 4):
        y_m, z_m = _bezier(
            (half_width_m, 0.0),
            (half_width_m, blend_tangent_m),
            (deck_half_width_m, chine_height_m - blend_tangent_m),
            (deck_half_width_m, chine_height_m),
            index / 4.0,
        )
        points.append(Point(x_m, y_m, z_m))
    for index in range(12):
        theta = math.pi * index / 12.0
        points.append(
            Point(
                x_m,
                deck_half_width_m * _signed_power(math.cos(theta), deck_width_power),
                chine_height_m + deck_height_m * _signed_power(math.sin(theta), deck_height_power),
            )
        )
    for index in range(4):
        y_m, z_m = _bezier(
            (-deck_half_width_m, chine_height_m),
            (-deck_half_width_m, chine_height_m - blend_tangent_m),
            (-half_width_m, blend_tangent_m),
            (-half_width_m, 0.0),
            index / 4.0,
        )
        points.append(Point(x_m, y_m, z_m))
    for index in range(12):
        theta = math.pi * index / 12.0
        points.append(
            Point(
                x_m,
                -half_width_m * _signed_power(math.cos(theta), width_power),
                -lower_m * _signed_power(math.sin(theta), height_power),
            )
        )
    points.append(points[0])
    return tuple(points)


def sections(geometry: Geometry) -> tuple[tuple[Point, ...], ...]:
    """Sample the geometry into its configured OpenVSP sections."""

    return tuple(section_at(geometry, geometry.length_m * index / (geometry.section_count - 1)) for index in range(geometry.section_count))
