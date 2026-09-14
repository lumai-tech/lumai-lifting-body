"""Numerical convergence checks kept separate from physical validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ConvergenceResult:
    converged: bool
    relative_changes: dict[str, float]
    failed_quantities: tuple[str, ...]


def relative_change(previous: float, current: float) -> float:
    return abs(current - previous) / max(abs(previous), abs(current), 1e-15)


def check_convergence(
    samples: Sequence[Mapping[str, float]],
    tolerances: Mapping[str, float],
) -> ConvergenceResult:
    """Compare the final two refinement levels against named tolerances."""

    if len(samples) < 2:
        raise ValueError("at least two refinement levels are required")
    missing = set(tolerances) - set(samples[-2]) | set(tolerances) - set(samples[-1])
    if missing:
        raise ValueError(f"convergence samples are missing: {', '.join(sorted(missing))}")
    changes = {name: relative_change(samples[-2][name], samples[-1][name]) for name in tolerances}
    failed = tuple(name for name, tolerance in tolerances.items() if changes[name] > tolerance)
    return ConvergenceResult(not failed, changes, failed)


GEOMETRY_TOLERANCES = {"bounds_span_m": 0.005, "area_m2": 0.005, "volume_m3": 0.005}
PANEL_TOLERANCES = {"cd": 0.01, "cl": 0.01, "integrated_heat_rate_w": 0.02, "peak_heat_flux_w_m2": 0.05}
