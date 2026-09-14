"""Configuration for the analytic geometry."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """The geometry configuration cannot generate geometry."""


@dataclass(frozen=True)
class Nose:
    """Trimmed triaxial ellipsoid parameters for the nose."""

    length_m: float
    radius_y_m: float
    upper_radius_m: float
    lower_radius_m: float
    attachment_q: float


@dataclass(frozen=True)
class Body:
    """Aft body envelope and lower-hull superellipse parameters."""

    length_m: float
    width_m: float
    upper_m: float
    lower_m: float
    width_exponent: float
    height_exponent: float


@dataclass(frozen=True)
class Planform:
    """Quartic Bézier control cage for the lower planform edge."""

    aft_edge_angle_deg: float
    nose_handle_m: float
    aft_handle_m: float
    control_x_m: float
    control_width_m: float


@dataclass(frozen=True)
class Profile:
    """One G2 quintic crown or belly continuation."""

    extremum_x_m: float
    extremum_extent_m: float
    extremum_curvature_m_inverse: float
    aft_extent_m: float
    aft_slope_m_per_m: float
    aft_curvature_m_inverse: float


@dataclass(frozen=True)
class Deck:
    """Derived upper-deck footprint and chine-transition parameters."""

    width_ratio: float
    chine_height_fraction: float
    chine_blend_fraction: float
    width_exponent: float
    section_height_exponent: float


@dataclass(frozen=True)
class Geometry:
    """Complete immutable analytic geometry definition."""

    section_count: int
    nose: Nose
    body: Body
    planform: Planform
    upper_profile: Profile
    lower_profile: Profile
    deck: Deck
    source_hash: str

    @property
    def length_m(self) -> float:
        return self.nose.length_m + self.body.length_m


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be an object")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    return float(value)


def _positive(value: Any, name: str) -> float:
    result = _number(value, name)
    if result <= 0.0:
        raise ConfigError(f"{name} must be positive")
    return result


def _object(root: Mapping[str, Any], name: str, keys: set[str]) -> Mapping[str, Any]:
    value = _mapping(root.get(name), name)
    unexpected = set(value) - keys
    missing = keys - set(value)
    if missing:
        raise ConfigError(f"{name} is missing: {', '.join(sorted(missing))}")
    if unexpected:
        raise ConfigError(f"{name} has unsupported fields: {', '.join(sorted(unexpected))}")
    return value


def _profile(raw: Mapping[str, Any], name: str, extremum: str) -> Profile:
    extent = "height" if extremum == "crown" else "depth"
    data = _object(
        raw,
        name,
        {
            f"{extremum}_x_m",
            f"{extremum}_{extent}_m",
            f"{extremum}_curvature_m_inverse",
            f"aft_{extent}_m",
            "aft_slope_m_per_m",
            "aft_curvature_m_inverse",
        },
    )
    return Profile(
        extremum_x_m=_positive(data[f"{extremum}_x_m"], f"{name}.{extremum}_x_m"),
        extremum_extent_m=_positive(data[f"{extremum}_{extent}_m"], f"{name}.{extremum}_{extent}_m"),
        extremum_curvature_m_inverse=_number(data[f"{extremum}_curvature_m_inverse"], f"{name}.{extremum}_curvature_m_inverse"),
        aft_extent_m=_positive(data[f"aft_{extent}_m"], f"{name}.aft_{extent}_m"),
        aft_slope_m_per_m=_number(data["aft_slope_m_per_m"], f"{name}.aft_slope_m_per_m"),
        aft_curvature_m_inverse=_number(data["aft_curvature_m_inverse"], f"{name}.aft_curvature_m_inverse"),
    )


def _build(data: Any, source_hash: str) -> Geometry:
    root = _mapping(data, "configuration")
    expected = {"section_count", "nose", "body", "planform", "upper_profile", "lower_profile", "deck"}
    unexpected = set(root) - expected
    missing = expected - set(root)
    if missing:
        raise ConfigError(f"configuration is missing: {', '.join(sorted(missing))}")
    if unexpected:
        raise ConfigError(f"configuration has unsupported fields: {', '.join(sorted(unexpected))}")

    section_count = root["section_count"]
    if isinstance(section_count, bool) or not isinstance(section_count, int) or section_count < 5:
        raise ConfigError("section_count must be an integer of at least 5")
    nose_raw = _object(root, "nose", {"length_m", "radius_y_m", "upper_radius_m", "lower_radius_m", "attachment_q"})
    nose = Nose(
        length_m=_positive(nose_raw["length_m"], "nose.length_m"),
        radius_y_m=_positive(nose_raw["radius_y_m"], "nose.radius_y_m"),
        upper_radius_m=_positive(nose_raw["upper_radius_m"], "nose.upper_radius_m"),
        lower_radius_m=_positive(nose_raw["lower_radius_m"], "nose.lower_radius_m"),
        attachment_q=_number(nose_raw["attachment_q"], "nose.attachment_q"),
    )
    if not -0.95 < nose.attachment_q < 0.95:
        raise ConfigError("nose.attachment_q must be between -0.95 and 0.95")
    body_raw = _object(root, "body", {"length_m", "width_m", "upper_m", "lower_m", "width_exponent", "height_exponent"})
    body = Body(
        length_m=_positive(body_raw["length_m"], "body.length_m"),
        width_m=_positive(body_raw["width_m"], "body.width_m"),
        upper_m=_positive(body_raw["upper_m"], "body.upper_m"),
        lower_m=_positive(body_raw["lower_m"], "body.lower_m"),
        width_exponent=_positive(body_raw["width_exponent"], "body.width_exponent"),
        height_exponent=_positive(body_raw["height_exponent"], "body.height_exponent"),
    )
    planform_raw = _object(root, "planform", {"aft_edge_angle_deg", "nose_handle_m", "aft_handle_m", "control_x_m", "control_width_m"})
    planform = Planform(
        aft_edge_angle_deg=_number(planform_raw["aft_edge_angle_deg"], "planform.aft_edge_angle_deg"),
        nose_handle_m=_positive(planform_raw["nose_handle_m"], "planform.nose_handle_m"),
        aft_handle_m=_positive(planform_raw["aft_handle_m"], "planform.aft_handle_m"),
        control_x_m=_positive(planform_raw["control_x_m"], "planform.control_x_m"),
        control_width_m=_positive(planform_raw["control_width_m"], "planform.control_width_m"),
    )
    if not 0.0 < planform.aft_edge_angle_deg < 45.0:
        raise ConfigError("planform.aft_edge_angle_deg must be between 0 and 45")
    upper_profile = _profile(root, "upper_profile", "crown")
    lower_profile = _profile(root, "lower_profile", "belly")
    deck_raw = _object(root, "deck", {"width_ratio", "chine_height_fraction", "chine_blend_fraction", "width_exponent", "section_height_exponent"})
    deck = Deck(
        width_ratio=_number(deck_raw["width_ratio"], "deck.width_ratio"),
        chine_height_fraction=_number(deck_raw["chine_height_fraction"], "deck.chine_height_fraction"),
        chine_blend_fraction=_number(deck_raw["chine_blend_fraction"], "deck.chine_blend_fraction"),
        width_exponent=_positive(deck_raw["width_exponent"], "deck.width_exponent"),
        section_height_exponent=_positive(deck_raw["section_height_exponent"], "deck.section_height_exponent"),
    )
    if not 0.0 < deck.width_ratio < 1.0:
        raise ConfigError("deck.width_ratio must be between 0 and 1")
    if not 0.0 < deck.chine_height_fraction < 1.0:
        raise ConfigError("deck.chine_height_fraction must be between 0 and 1")
    if not 0.0 <= deck.chine_blend_fraction <= deck.chine_height_fraction / 2.0:
        raise ConfigError("deck.chine_blend_fraction must be non-negative and at most half the chine height fraction")

    geometry = Geometry(section_count, nose, body, planform, upper_profile, lower_profile, deck, source_hash)
    if not nose.length_m < planform.control_x_m < geometry.length_m:
        raise ConfigError("planform.control_x_m must be between nose trim and aft cut-plane")
    if planform.control_width_m > body.width_m:
        raise ConfigError("planform.control_width_m must not exceed body.width_m")
    attachment_scale = math.sqrt(1.0 - nose.attachment_q**2)
    nose_slope = nose.radius_y_m * -nose.attachment_q / ((nose.length_m / (1.0 + nose.attachment_q)) * attachment_scale)
    aft_slope = math.tan(math.radians(planform.aft_edge_angle_deg))
    if not nose.length_m + planform.nose_handle_m < planform.control_x_m < geometry.length_m - planform.aft_handle_m:
        raise ConfigError("planform handles must leave the control frame between them")
    if nose.radius_y_m * attachment_scale + nose_slope * planform.nose_handle_m >= planform.control_width_m / 2.0:
        raise ConfigError("planform.control_width_m must lie outside the nose tangent handle")
    if aft_slope <= 0.0:
        raise ConfigError("planform aft slope must be positive")
    for name, profile in (("upper_profile", upper_profile), ("lower_profile", lower_profile)):
        if not nose.length_m < profile.extremum_x_m < geometry.length_m:
            raise ConfigError(f"{name} extremum must be between nose trim and aft cut-plane")
        if profile.extremum_curvature_m_inverse >= 0.0:
            raise ConfigError(f"{name} extremum curvature must be negative")
    return geometry


def load_config_text(text: str, label: str = "<memory>") -> Geometry:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"cannot load {label}: {exc}") from exc
    return _build(data, hashlib.sha256(text.encode("utf-8")).hexdigest())


def load_config(path: str | Path) -> Geometry:
    source = Path(path)
    try:
        return load_config_text(source.read_text(encoding="utf-8"), str(source))
    except OSError as exc:
        raise ConfigError(f"cannot load {source}: {exc}") from exc
