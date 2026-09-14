"""OpenVSP export for the analytic geometry."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

from rfd.config import Geometry, load_config
from rfd.geometry import Point, sections
from rfd.mission_config import MeshSettings


# Maximum relative difference between sampled analytic and OpenVSP bbox spans.
SPAN_TOLERANCE = 0.02

# Maximum sampled cross-section deviation, as a fraction of section extent.
SECTION_TOLERANCE = 0.02

# Sections narrower than this are nose or tail points and carry no shape.
SECTION_MIN_EXTENT_M = 1e-6

# Samples taken around each OpenVSP cross-section curve when comparing shapes.
SECTION_SAMPLES = 64

# Analytic-curvature sampling density over the main surface.  At these counts
# the samples sit about 3 mm apart on the reference body, well inside the
# analysis panel size, so a nearest-sample lookup is not the limiting error.
CURVATURE_SAMPLES_U = 700
CURVATURE_SAMPLES_W = 260


@dataclass(frozen=True)
class OpenVSPExport:
    """Paths written by one verified OpenVSP export."""

    model_path: Path
    report_path: Path


@dataclass(frozen=True)
class AnalysisSTLExport:
    """Provenanced OpenVSP surface tessellation for offline analysis."""

    stl_path: Path
    report_path: Path


def _openvsp() -> Any:
    try:
        import openvsp as vsp
    except ImportError as exc:
        raise RuntimeError("OpenVSP's Python module is not available. Set OPENVSP_ROOT and OPENVSP_PYTHON or use the bundled launcher setup.") from exc
    return vsp


def _bounds(points: tuple[tuple[Point, ...], ...]) -> dict[str, dict[str, float]]:
    """Return body-frame minima, maxima, and spans for sampled sections."""

    flattened = [point for section in points for point in section]
    minima = {"x_m": min(point.x_m for point in flattened), "y_m": min(point.y_m for point in flattened), "z_m": min(point.z_m for point in flattened)}
    maxima = {"x_m": max(point.x_m for point in flattened), "y_m": max(point.y_m for point in flattened), "z_m": max(point.z_m for point in flattened)}
    return {"min": minima, "max": maxima, "span": {axis: maxima[axis] - minima[axis] for axis in minima}}


def _vsp_bounds(vsp: Any, body_id: str) -> dict[str, dict[str, float]]:
    """Return OpenVSP-reported minima, maxima, and spans for one body."""

    minimum, maximum = vsp.GetGeomBBoxMin(body_id, vsp.SET_ALL), vsp.GetGeomBBoxMax(body_id, vsp.SET_ALL)
    minima = {"x_m": float(minimum.x()), "y_m": float(minimum.y()), "z_m": float(minimum.z())}
    maxima = {"x_m": float(maximum.x()), "y_m": float(maximum.y()), "z_m": float(maximum.z())}
    return {"min": minima, "max": maxima, "span": {axis: maxima[axis] - minima[axis] for axis in minima}}


def _segment_distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    """Return the distance from a 2D point to one line segment."""

    span = (end[0] - start[0], end[1] - start[1])
    length_squared = span[0] ** 2 + span[1] ** 2
    if length_squared <= 0.0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    fraction = ((point[0] - start[0]) * span[0] + (point[1] - start[1]) * span[1]) / length_squared
    fraction = min(max(fraction, 0.0), 1.0)
    return math.hypot(point[0] - start[0] - fraction * span[0], point[1] - start[1] - fraction * span[1])


def _polyline_distance(point: tuple[float, float], polyline: list[tuple[float, float]]) -> float:
    """Return the distance from a 2D point to a closed polyline."""

    return min(_segment_distance(point, start, end) for start, end in zip(polyline, polyline[1:]))


def _section_error(vsp: Any, body_id: str, curves: tuple[tuple[Point, ...], ...]) -> float:
    """Return the largest section Hausdorff deviation as a fraction of extent.

    A per-section mirror or a reversed traversal leaves the bounding box,
    wetted area and volume unchanged, so those checks cannot see either one.
    Comparing the cross-section curves themselves can.  The comparison runs
    both ways: one direction alone would accept a curve that traces only part
    of the section.
    """

    xsec_surf = vsp.GetXSecSurf(body_id, 0)
    worst = 0.0
    for index, curve in enumerate(curves):
        polygon = [(point.y_m, point.z_m) for point in curve]
        extent = max(
            max(y_m for y_m, _ in polygon) - min(y_m for y_m, _ in polygon),
            max(z_m for _, z_m in polygon) - min(z_m for _, z_m in polygon),
        )
        if extent <= SECTION_MIN_EXTENT_M:
            continue
        xsec = vsp.GetXSec(xsec_surf, index)
        evaluated = [vsp.ComputeXSecPnt(xsec, sample / SECTION_SAMPLES) for sample in range(SECTION_SAMPLES)]
        sampled = [(float(point.y()), float(point.z())) for point in evaluated]
        sampled.append(sampled[0])
        deviations = [_polyline_distance(point, polygon) for point in sampled]
        deviations += [_polyline_distance(point, sampled) for point in polygon]
        worst = max(worst, max(deviations) / extent)
    return worst


def _verify_sections(vsp: Any, body_id: str, curves: tuple[tuple[Point, ...], ...]) -> float:
    """Reject an OpenVSP body whose cross-sections do not match the analytic ones."""

    section_error = _section_error(vsp, body_id, curves)
    if not math.isfinite(section_error) or section_error > SECTION_TOLERANCE:
        raise RuntimeError(
            f"OpenVSP cross-sections deviate from the analytic sections by {section_error:.1%}, "
            f"above {SECTION_TOLERANCE:.0%}"
        )
    return section_error


def _surface_curvature(vsp: Any, body_id: str, settings: MeshSettings) -> tuple[Any, Any, Any, int]:
    """Sample OpenVSP's analytic principal curvatures over the main surface.

    OpenVSP owns the surface, so it can report exact curvature where a local fit
    to the tessellation can only approximate it.  Curvature is genuinely
    undefined at the parametric poles, where a whole w-ring collapses to one
    point: there OpenVSP returns radii three orders of magnitude below anything
    the body contains.  Those samples are dropped rather than carried, because
    valid samples a few millimetres away hold the correct tip radius.
    """

    import numpy as np

    u_values = np.repeat(np.linspace(1e-4, 1.0 - 1e-4, CURVATURE_SAMPLES_U), CURVATURE_SAMPLES_W)
    w_values = np.tile(np.linspace(0.0, 1.0, CURVATURE_SAMPLES_W, endpoint=False), CURVATURE_SAMPLES_U)
    k1, k2, _, _ = vsp.CompVecCurvature01(body_id, 0, u_values.tolist(), w_values.tolist())
    sampled = vsp.CompVecPnt01(body_id, 0, u_values.tolist(), w_values.tolist())
    points = np.array([[point.x(), point.y(), point.z()] for point in sampled])
    k1, k2 = np.asarray(k1, dtype=float), np.asarray(k2, dtype=float)
    dominant_curvature = np.maximum(np.abs(k1), np.abs(k2))
    with np.errstate(divide="ignore"):
        radius = 1.0 / np.maximum(dominant_curvature, 1e-300)
    usable = np.isfinite(radius) & (radius >= settings.minimum_radius_m)
    return points[usable], k1[usable], k2[usable], int((~usable).sum())


def _add_fuselage(vsp: Any, geometry: Geometry, curves: tuple[tuple[Point, ...], ...]) -> str:
    """Create one EditCurve fuselage from closed analytic sections."""

    body_id = vsp.AddGeom("FUSELAGE", "")
    vsp.SetGeomName(body_id, "Analytic geometry")
    vsp.SetParmVal(body_id, "Length", "Design", geometry.length_m)
    xsec_surf = vsp.GetXSecSurf(body_id, 0)
    while vsp.GetNumXSec(xsec_surf) < len(curves):
        vsp.InsertXSec(body_id, vsp.GetNumXSec(xsec_surf) - 2, vsp.XS_EDIT_CURVE)
        xsec_surf = vsp.GetXSecSurf(body_id, 0)
    for index, curve in enumerate(curves):
        if (len(curve) - 1) % 2:
            raise RuntimeError(f"section {index} has {len(curve) - 1} segments; OpenVSP needs an even count to close the loft seam")
        vsp.ChangeXSecShape(xsec_surf, index, vsp.XS_EDIT_CURVE)
        xsec = vsp.GetXSec(xsec_surf, index)
        vsp.EditXSecConvertTo(xsec, vsp.LINEAR)
        vsp.SetParmVal(vsp.GetXSecParm(xsec, "SymType"), vsp.SYM_NONE)
        min_y, max_y = min(point.y_m for point in curve), max(point.y_m for point in curve)
        min_z, max_z = min(point.z_m for point in curve), max(point.z_m for point in curve)
        width_m = max(max_y - min_y, 1e-6)
        height_m = max(max_z - min_z, 1e-6)
        centre_z_m = (min_z + max_z) / 2.0
        # OpenVSP traverses its closed EditCurve in the opposite sense to the
        # analytic z-up sections, which otherwise skins to negative volume.
        # Reverse the order rather than negating z: negation also mirrors each
        # section about its own centre, and that mirror leaves bounds, wetted
        # area and volume unchanged, so nothing downstream would notice it.
        ordered = tuple(reversed(curve))
        control_points = [vsp.vec3d(point.y_m / width_m, (point.z_m - centre_z_m) / height_m, 0.0) for point in ordered]
        u_values = [point_index / (len(curve) - 1) for point_index in range(len(curve))]
        vsp.SetXSecWidthHeight(xsec, width_m, height_m)
        vsp.SetEditXSecPnts(xsec, u_values, control_points, [0.0] * len(curve))
        vsp.SetParmVal(vsp.GetXSecParm(xsec, "XLocPercent"), curve[0].x_m / geometry.length_m)
        vsp.SetParmVal(vsp.GetXSecParm(xsec, "ZLocPercent"), centre_z_m / geometry.length_m)
        vsp.Update()
    return body_id


def _metrics(vsp: Any) -> dict[str, float | int]:
    """Read OpenVSP's component count, wetted area, and volume summary."""

    vsp.SetAnalysisInputDefaults("CompGeom")
    vsp.SetIntAnalysisInput("CompGeom", "WriteCSVFlag", [0])
    vsp.SetIntAnalysisInput("CompGeom", "WriteTXTFlag", [0])
    result_id = vsp.ExecAnalysis("CompGeom")
    return {
        "component_count": int(vsp.GetIntResults(result_id, "Num_Comps")[0]),
        "wet_area_m2": float(vsp.GetDoubleResults(result_id, "Total_Wet_Area")[0]),
        "wet_volume_m3": float(vsp.GetDoubleResults(result_id, "Total_Wet_Vol")[0]),
    }


def export_model(geometry: Geometry, output_path: str | Path) -> OpenVSPExport:
    """Build, verify, and write one OpenVSP analytic-geometry fuselage."""

    vsp = _openvsp()
    output = Path(output_path)
    curves = sections(geometry)
    source_bounds = _bounds(curves)
    vsp.ClearVSPModel()
    body_id = _add_fuselage(vsp, geometry, curves)
    vsp.Update()
    model_bounds = _vsp_bounds(vsp, body_id)
    section_error = _verify_sections(vsp, body_id, curves)
    metrics = _metrics(vsp)
    span_error = {
        axis: abs(model_bounds["span"][axis] - source_bounds["span"][axis]) / max(source_bounds["span"][axis], 1e-12)
        for axis in source_bounds["span"]
    }
    values = [*model_bounds["span"].values(), *metrics.values()]
    if not all(math.isfinite(float(value)) for value in values):
        raise RuntimeError("OpenVSP generated non-finite geometry metrics")
    if metrics["wet_area_m2"] <= 0.0 or metrics["wet_volume_m3"] <= 0.0:
        raise RuntimeError("OpenVSP generated a non-positive wetted area or volume")
    if max(span_error.values()) > SPAN_TOLERANCE:
        raise RuntimeError(f"OpenVSP span error exceeds {SPAN_TOLERANCE:.0%}: {span_error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    vsp.SetVSP3FileName(str(output))
    vsp.WriteVSPFile(str(output), vsp.SET_ALL)
    report = {
        "source_sha256": geometry.source_hash,
        "model": output.name,
        "openvsp_version": vsp.GetVSPVersion(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "section_count": geometry.section_count,
        "coordinate_convention": "x nose-to-aft, y right, z up; metres",
        "analytic_bounds_m": source_bounds,
        "openvsp_bounds_m": model_bounds,
        "span_error_fraction": span_error,
        "section_error_fraction": section_error,
        **metrics,
    }
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return OpenVSPExport(output, report_path)


def export_analysis_stl(geometry: Geometry, settings: MeshSettings, output_path: str | Path) -> AnalysisSTLExport:
    """Export a capped OpenVSP STL without changing the accepted geometry.

    Caps and tessellation values are analysis-export settings.  They do not
    mutate ``configs/geometry.json`` or the analytic section definition.
    """

    vsp = _openvsp()
    output = Path(output_path)
    curves = sections(geometry)
    source_bounds = _bounds(curves)
    vsp.ClearVSPModel()
    body_id = _add_fuselage(vsp, geometry, curves)
    for name, group, value in (
        ("Tess_U", "Shape", settings.tess_u),
        ("Tess_W", "Shape", settings.tess_w),
        ("CapUMinOption", "EndCap", vsp.FLAT_END_CAP),
        ("CapUMaxOption", "EndCap", vsp.FLAT_END_CAP),
    ):
        parameter = vsp.FindParm(body_id, name, group)
        if not parameter:
            raise RuntimeError(f"OpenVSP parameter {group}.{name} is unavailable")
        vsp.SetParmVal(parameter, float(value))
    xsec_surf = vsp.GetXSecSurf(body_id, 0)
    for index in range(vsp.GetNumXSec(xsec_surf)):
        parameter = vsp.GetXSecParm(vsp.GetXSec(xsec_surf, index), "SectTess_U")
        if not parameter:
            raise RuntimeError(f"OpenVSP XSec_{index}.SectTess_U is unavailable")
        vsp.SetParmVal(parameter, float(settings.section_tess_u))
    vsp.Update()
    model_bounds = _vsp_bounds(vsp, body_id)
    section_error = _verify_sections(vsp, body_id, curves)
    metrics = _metrics(vsp)
    output.parent.mkdir(parents=True, exist_ok=True)
    vsp.ExportFile(str(output), vsp.SET_ALL, vsp.EXPORT_STL)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("OpenVSP did not write a non-empty STL")
    import numpy as np

    points, k1, k2, dropped = _surface_curvature(vsp, body_id, settings)
    if len(points) == 0:
        raise RuntimeError("OpenVSP reported no usable surface curvature")
    curvature_path = output.with_suffix(".curvature.npz")
    np.savez_compressed(curvature_path, points_m=points, k1_per_m=k1, k2_per_m=k2)
    report = {
        "schema_version": 1,
        "source_sha256": geometry.source_hash,
        "stl": output.name,
        "openvsp_version": vsp.GetVSPVersion(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_convention": "x nose-to-aft, y right, z up; metres",
        "analytic_bounds_m": source_bounds,
        "openvsp_bounds_m": model_bounds,
        "section_error_fraction": section_error,
        "closure": {"nose": "flat OpenVSP end cap", "aft": "flat OpenVSP end cap; excluded from exposed-panel integration"},
        "tessellation": {"tess_u": settings.tess_u, "tess_w": settings.tess_w, "section_tess_u": settings.section_tess_u},
        "curvature": {
            "file": curvature_path.name,
            "samples_u": CURVATURE_SAMPLES_U,
            "samples_w": CURVATURE_SAMPLES_W,
            "retained": int(len(points)),
            "dropped_degenerate": dropped,
            "note": "OpenVSP analytic principal curvatures; parametric-pole samples dropped as undefined",
        },
        **metrics,
    }
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return AnalysisSTLExport(output, report_path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="path to geometry JSON")
    parser.add_argument("output", help="generated .vsp3 file")
    arguments = parser.parse_args(argv)
    try:
        exported = export_model(load_config(arguments.config), arguments.output)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(exported.model_path)
    print(exported.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
