"""Command-line vertical slice for exploratory re-entry analysis."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from rfd.aero_database import build_aero_thermal_database, load_database, save_database
from rfd.analysis_mesh import (
    curvature_radius_estimate, load_and_validate_mesh, load_surface_curvature,
    carry_tolerance, curvature_resolvability, mesh_curvature, refine_analysis_mesh,
)
from rfd.config import load_config
from rfd.mission_config import load_aero_cases, load_entry_config, load_mesh_config
from rfd.openvsp import export_analysis_stl
from rfd.trajectory import propagate_entry, sweep_corridor


def _mesh(arguments: argparse.Namespace) -> None:
    geometry = load_config(arguments.geometry)
    settings = load_mesh_config(arguments.settings)
    exported = export_analysis_stl(geometry, settings, arguments.output)
    mesh = load_and_validate_mesh(exported.stl_path, settings)
    report_path = exported.report_path
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["conditioned_mesh"] = asdict(mesh.audit)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(exported.stl_path)
    print(exported.report_path)


def _mesh_source(mesh) -> dict:
    """Record whether the analysed shell is the file as supplied."""

    from dataclasses import asdict
    if not mesh.discarded_components:
        return {"selection": "file as supplied", "discarded_components": []}
    return {
        "selection": "largest connected component; result is not for the file as supplied",
        "discarded_components": [asdict(part) for part in mesh.discarded_components],
    }


def _curvature(base, mesh, mesh_path: Path, settings) -> tuple[object, str, dict]:
    """Choose a curvature source for one analysis mesh.

    The exporter owns the surface, so its sidecar wins wherever one exists.  A
    report that names a sidecar which is absent means a stale or partial
    export, and must fail rather than quietly drop to the mesh estimate; an STL
    with no report at all is a third-party mesh, where the estimate is the only
    curvature there is.
    """

    sidecar = mesh_path.with_suffix(".curvature.npz")
    report = mesh_path.with_suffix(".report.json")
    if sidecar.is_file():
        estimate = curvature_radius_estimate(mesh, load_surface_curvature(sidecar), settings)
        return estimate, "analytic_surface", curvature_resolvability(mesh, estimate, settings)
    declared = False
    if report.is_file():
        try:
            declared = "curvature" in json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            declared = False
    if declared:
        raise ValueError(f"{report.name} declares {sidecar.name} but it is missing; regenerate with scripts/generate-analysis-mesh")
    # Curvature is estimated on the unrefined mesh: refinement adds vertices but
    # no geometry, so it would cost far more for the same information.
    sampled = mesh_curvature(base, settings)
    estimate = curvature_radius_estimate(mesh, sampled, settings, map_tolerance_m=carry_tolerance(base))
    # Reported against the mesh the curvature was actually sampled from, not the
    # refinement, which carries no extra geometry and would flatter the numbers.
    diagnostic = curvature_resolvability(base, curvature_radius_estimate(base, sampled, settings), settings)
    return estimate, "mesh_meyer", diagnostic


def _database(arguments: argparse.Namespace) -> None:
    geometry = load_config(arguments.geometry)
    entry = load_entry_config(arguments.entry)
    settings = load_mesh_config(arguments.settings)
    base = load_and_validate_mesh(arguments.mesh, settings, largest_component=arguments.largest_component)
    mesh = refine_analysis_mesh(base, settings)
    radii, radius_source, resolvability = _curvature(base, mesh, Path(arguments.mesh), settings)
    database = build_aero_thermal_database(
        mesh, radii, load_aero_cases(arguments.cases), entry.vehicle,
        settings, geometry.source_hash, occlusion=not arguments.no_occlusion, radius_source=radius_source,
        resolvability=resolvability, mesh_source=_mesh_source(base),
    )
    outputs = save_database(database, arguments.output)
    print(*outputs, sep="\n")


def _run(arguments: argparse.Namespace) -> None:
    geometry = load_config(arguments.geometry)
    entry = load_entry_config(arguments.entry)
    database = load_database(arguments.database)
    database.assert_compatible(geometry.source_hash, entry.vehicle)
    nominal = propagate_entry(entry, database)
    corridor = sweep_corridor(entry, database)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "warning": "Illustrative early-concept analysis; not a validated flight envelope or vehicle validation.",
        "peak_heat_flux_caveat": (
            "peak_heat_flux_w_m2 and heat_load_j_m2 scale as radius**-0.5 off the local curvature "
            "field. Read radius_conditioning.peak_clamp_limited_case_fraction: where it is non-zero "
            "the peak is set by minimum_radius_m rather than by the shape. Either way this is a "
            "low-fidelity engineering proxy, not a TPS design load."
        ),
        "radius_conditioning": database.metadata.get("radius_conditioning", "unrecorded: database predates this provenance"),
        "nominal": _trajectory_summary(nominal, entry.constraints),
        "corridor": [_trajectory_summary(case.trajectory, entry.constraints) | {
            "entry_velocity_m_s": case.velocity_m_s,
            "entry_flight_path_angle_deg": case.flight_path_angle_deg,
            "angle_of_attack_deg": case.angle_of_attack_deg,
        } for case in corridor],
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output)


def _exceeded_constraints(trajectory: object, constraints: object) -> list[str]:
    """Name the constraints a trajectory breaches.

    A single boolean cannot distinguish a dynamic-pressure breach from a heat-flux
    one, and the two carry very different confidence: peak heat flux is sensitive
    to the curvature clamp, so a heat-flux-only breach may be an artefact.
    """

    import numpy as np
    checks = (
        ("dynamic_pressure", trajectory.dynamic_pressure_pa, constraints.dynamic_pressure_pa),
        ("load_factor", trajectory.load_factor_g, constraints.load_factor_g),
        ("heat_flux", trajectory.heat_flux_w_m2, constraints.heat_flux_w_m2),
    )
    return [name for name, values, limit in checks if bool(np.any(np.asarray(values) > limit))]


def _trajectory_summary(trajectory: object, constraints: object) -> dict[str, object]:
    import numpy as np
    return {
        "success": trajectory.success,
        "termination": trajectory.termination,
        "constraints_exceeded": _exceeded_constraints(trajectory, constraints),
        "duration_s": float(trajectory.time_s[-1]),
        "downrange_km": float(trajectory.downrange_m[-1] / 1000.0),
        "peak_dynamic_pressure_pa": float(np.max(trajectory.dynamic_pressure_pa)),
        "peak_load_factor_g": float(np.max(trajectory.load_factor_g)),
        "peak_heat_flux_w_m2": float(np.max(trajectory.heat_flux_w_m2)),
        "heat_load_j_m2": float(trajectory.heat_load_j_m2[-1]),
        "constraint_exceeded": bool(np.any(trajectory.constraint_exceeded)),
        "uses_mach_3_to_5_extrapolation": bool(np.any(trajectory.extrapolated_model)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True)
    mesh = subparsers.add_parser("mesh", help="export and validate an OpenVSP analysis STL")
    mesh.add_argument("geometry"); mesh.add_argument("settings"); mesh.add_argument("output"); mesh.set_defaults(handler=_mesh)
    database = subparsers.add_parser("database", help="build a panel-method aero/thermal database")
    database.add_argument("geometry"); database.add_argument("entry"); database.add_argument("settings")
    database.add_argument("cases"); database.add_argument("mesh"); database.add_argument("output")
    database.add_argument("--no-occlusion", action="store_true", help="diagnostic only: disable self-shadow ray tests")
    database.add_argument("--largest-component", action="store_true",
                          help="third-party meshes only: analyse the largest shell and report what was dropped")
    database.set_defaults(handler=_database)
    run = subparsers.add_parser("run", help="propagate nominal and deterministic corridor cases")
    run.add_argument("geometry"); run.add_argument("entry"); run.add_argument("database"); run.add_argument("output")
    run.set_defaults(handler=_run)
    arguments = parser.parse_args(argv)
    try:
        arguments.handler(arguments)
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
