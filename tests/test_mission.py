from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from rfd.aero_database import DATABASE_SCHEMA_VERSION, AeroThermalDatabase, load_database, save_database
from rfd.aerodynamics import (
    FlowState, evaluate_panel_aerodynamics, evaluate_panel_heating, flow_direction,
    kemp_rose_detra_heat_flux, modified_newtonian_cp_max, sutton_graves_heat_flux,
)
from rfd.analysis_mesh import compute_visible_facets, condition_mesh, estimate_local_radius, refine_analysis_mesh
from rfd.atmosphere import EARTH_MU_M3_S2, EARTH_RADIUS_M, atmosphere
from rfd.config import load_config
from rfd.convergence import check_convergence
from rfd.mission_config import MissionConfigError, load_aero_cases, load_entry_config, load_mesh_config
from rfd.trajectory import propagate_entry


ROOT = Path(__file__).parents[1]
GEOMETRY = ROOT / "configs" / "geometry.json"
ENTRY = ROOT / "configs" / "entry.json"
MESH = ROOT / "configs" / "aero_mesh.json"
CASES = ROOT / "configs" / "aero_cases.json"


class MissionConfigTests(unittest.TestCase):
    def test_separate_configs_are_strict_and_geometry_is_unchanged(self) -> None:
        geometry = load_config(GEOMETRY)
        entry, mesh, cases = load_entry_config(ENTRY), load_mesh_config(MESH), load_aero_cases(CASES)
        self.assertEqual(geometry.source_hash, load_config(GEOMETRY).source_hash)
        self.assertGreater(entry.vehicle.mass_kg, 0.0)
        self.assertLess(mesh.minimum_radius_m, mesh.maximum_radius_m)
        self.assertEqual(cases.mach[0], 3.0)
        raw = json.loads(ENTRY.read_text(encoding="utf-8"))
        raw["unsupported"] = True
        with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
            json.dump(raw, handle); handle.flush()
            with self.assertRaises(MissionConfigError):
                load_entry_config(handle.name)

    def test_named_convergence_thresholds(self) -> None:
        result = check_convergence([{"cd": 1.0}, {"cd": 1.005}], {"cd": 0.01})
        self.assertTrue(result.converged)


class AtmosphereTests(unittest.TestCase):
    def test_standard_values_and_exponential_extension_are_continuous(self) -> None:
        sea_level = atmosphere(0.0)
        self.assertAlmostEqual(sea_level.temperature_k, 288.15, places=2)
        self.assertAlmostEqual(sea_level.pressure_pa, 101325.0, places=0)
        self.assertAlmostEqual(sea_level.density_kg_m3, 1.225, places=3)
        low, high = atmosphere(86_000.0), atmosphere(100_000.0)
        self.assertGreater(low.density_kg_m3, high.density_kg_m3)
        self.assertTrue(high.extrapolated)


class MeshAndPanelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_mesh_config(MESH)
        self.vehicle = load_entry_config(ENTRY).vehicle

    def test_closed_mesh_is_conditioned_and_refined_without_moving_surface(self) -> None:
        source = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        original_bounds = source.bounds.copy()
        mesh = condition_mesh(source, self.settings)
        refined = refine_analysis_mesh(mesh, replace(self.settings, max_panel_area_m2=0.03))
        self.assertTrue(refined.audit.watertight)
        self.assertEqual(refined.audit.boundary_edge_count, 0)
        np.testing.assert_allclose(refined.audit.bounds_m, original_bounds)
        self.assertGreater(len(refined.faces), len(mesh.faces))

    def test_refinement_of_a_non_uniform_mesh_stays_conforming(self) -> None:
        # End-cap fans and side panels differ widely in area.  Splitting only
        # the oversized faces would leave T-junctions and open the shell.
        source = trimesh.creation.cylinder(radius=0.4, height=1.2, sections=24)
        mesh = condition_mesh(source, self.settings)
        self.assertGreater(mesh.trimesh().area_faces.max() / mesh.trimesh().area_faces.min(), 2.0)
        refined = refine_analysis_mesh(mesh, replace(self.settings, max_panel_area_m2=0.002))
        self.assertTrue(refined.audit.watertight)
        self.assertEqual(refined.audit.boundary_edge_count, 0)
        self.assertEqual(refined.audit.component_count, 1)
        self.assertLessEqual(refined.trimesh().area_faces.max(), 0.002)
        self.assertAlmostEqual(refined.audit.volume_m3, mesh.audit.volume_m3, places=9)
        self.assertEqual(len(refined.closure_faces), len(refined.faces))

    def test_stray_shells_are_dropped_but_a_second_body_is_refused(self) -> None:
        # Exported CAD carries zero-volume scraps that leave the whole file
        # non-manifold while the vehicle shell is clean.  Dropping those is
        # lossless.  A component with real volume is a second body, which this
        # pipeline does not model, and must fail rather than be thrown away.
        from rfd.analysis_mesh import load_and_validate_mesh

        body = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        scrap = trimesh.Trimesh(
            vertices=np.array([[9.0, 0.0, 0.0], [9.001, 0.0, 0.0], [9.0, 0.001, 0.0]]),
            faces=np.array([[0, 1, 2], [0, 2, 1]]), process=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            debris = Path(directory) / "debris.stl"
            trimesh.util.concatenate([body, scrap]).export(debris)
            with self.assertRaises(ValueError):
                load_and_validate_mesh(debris, self.settings)
            mesh = load_and_validate_mesh(debris, self.settings, largest_component=True)
            self.assertEqual(len(mesh.discarded_components), 1)
            self.assertEqual(mesh.discarded_components[0].face_count, 2)
            self.assertAlmostEqual(mesh.audit.volume_m3, float(body.volume), places=6)

            second = Path(directory) / "twobody.stl"
            other = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
            other.apply_translation([5.0, 0.0, 0.0])
            trimesh.util.concatenate([body, other]).export(second)
            with self.assertRaises(ValueError):
                load_and_validate_mesh(second, self.settings, largest_component=True)

    def test_open_surface_is_rejected(self) -> None:
        plate = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False)
        with self.assertRaises(ValueError):
            condition_mesh(plate, self.settings)

    def test_sphere_curvature_is_recovered(self) -> None:
        radius = 0.5
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=radius)
        mesh = condition_mesh(sphere, self.settings)
        estimate = estimate_local_radius(mesh, replace(self.settings, curvature_neighbour_rings=2, minimum_radius_m=0.01, maximum_radius_m=2.0))
        self.assertAlmostEqual(float(np.median(estimate.face_conditioned_m)), radius, delta=0.12)

    def test_coplanar_neighbourhoods_are_planar_not_concave(self) -> None:
        # An exactly coplanar patch fits to a curvature of order 1e-18, whose
        # sign is a rounding artefact.  Without a magnitude threshold roughly
        # half of these are labelled concave and discarded as a shape feature.
        from rfd.analysis_mesh import _neighbourhood

        box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        vertices, faces = trimesh.remesh.subdivide(*trimesh.remesh.subdivide(box.vertices, box.faces))
        mesh = condition_mesh(trimesh.Trimesh(vertices=vertices, faces=faces, process=False), self.settings)
        tri = mesh.trimesh()
        tri.fix_normals(multibody=False)
        flat = []
        for index in range(len(tri.vertices)):
            ring = sorted(_neighbourhood(tri, index, self.settings.curvature_neighbour_rings))
            if len(ring) < 5:
                continue
            offsets = tri.vertices[ring] - tri.vertices[index]
            if float(np.abs(offsets @ tri.vertex_normals[index]).max()) < 1e-12:
                flat.append(index)
        self.assertGreater(len(flat), 0)
        estimate = estimate_local_radius(mesh, self.settings)
        self.assertTrue(np.all(estimate.planar_vertices[flat]))
        self.assertFalse(np.any(estimate.concave_vertices[flat]))

    def test_a_saddle_keeps_its_radius_even_when_the_dominant_curvature_bends_inward(self) -> None:
        # A torus with major < 2 x minor has an inner band whose *dominant*
        # curvature is the inward one, while the other bends outward.  Testing
        # only the dominant curvature withdrew such points from stagnation
        # heating, which flattened roughly half of a saddle-shaped body.
        torus = trimesh.creation.torus(major_radius=0.5, minor_radius=0.3, major_sections=96, minor_sections=48)
        mesh = condition_mesh(torus, self.settings)
        estimate = estimate_local_radius(mesh, self.settings)
        inner = np.linalg.norm(mesh.vertices_m[:, :2], axis=1) < 0.25
        self.assertGreater(float(estimate.concave_vertices[inner].mean()), 0.5)
        self.assertEqual(int(np.count_nonzero(estimate.pocket_vertices[inner])), 0)
        self.assertEqual(int(np.count_nonzero(estimate.vertex_conditioned_m[inner] > 1.999)), 0)

    def test_a_genuine_pocket_is_withdrawn_from_stagnation_heating(self) -> None:
        # Both curvatures bending inward is a pocket, where the stagnation
        # correlation has no meaning.  Push a cap of a sphere inward to make one.
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
        vertices = np.asarray(sphere.vertices).copy()
        polar = np.arccos(np.clip(vertices[:, 2] / 0.5, -1.0, 1.0))
        inside = polar < 0.5
        vertices[inside] *= ((0.5 - 0.12 * (1.0 - (polar[inside] / 0.5) ** 2)) / 0.5)[:, None]
        mesh = condition_mesh(trimesh.Trimesh(vertices=vertices, faces=sphere.faces, process=False), self.settings)
        estimate = estimate_local_radius(mesh, self.settings)
        radial = np.maximum(np.linalg.norm(mesh.vertices_m, axis=1), 1e-12)
        floor = np.arccos(np.clip(mesh.vertices_m[:, 2] / radial, -1.0, 1.0)) < 0.25
        self.assertTrue(np.all(estimate.pocket_vertices[floor]))
        self.assertTrue(np.all(estimate.vertex_conditioned_m[floor] > 1.999))
        outside = np.arccos(np.clip(mesh.vertices_m[:, 2] / radial, -1.0, 1.0)) > 1.2
        self.assertEqual(int(np.count_nonzero(estimate.pocket_vertices[outside])), 0)

    def test_convex_surface_is_neither_planar_nor_concave(self) -> None:
        # The threshold must not swallow real curvature: a sphere of radius 0.5
        # has |curvature| = 2.0, far above 1/maximum_radius_m = 0.5.
        mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=3, radius=0.5), self.settings)
        estimate = estimate_local_radius(mesh, self.settings)
        self.assertEqual(int(np.count_nonzero(estimate.concave_vertices)), 0)
        self.assertEqual(int(np.count_nonzero(estimate.planar_vertices)), 0)
        self.assertTrue(np.all(np.isfinite(estimate.vertex_raw_m)))

    def test_modified_newtonian_force_direction_and_symmetry(self) -> None:
        cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        cube.apply_translation([0.5, 0.0, 0.0])
        mesh = condition_mesh(cube, self.settings)
        flow = FlowState(0.02, 1000.0, 220.0, 2000.0, 8.0)
        result = evaluate_panel_aerodynamics(mesh, flow, self.vehicle, flow_direction(0.0), self.settings, occlusion=False)
        self.assertGreater(result.cd, 0.0)
        self.assertAlmostEqual(result.cy, 0.0, places=10)
        self.assertAlmostEqual(result.cl, 0.0, places=10)
        self.assertGreater(modified_newtonian_cp_max(8.0), 1.0)
        visible = compute_visible_facets(mesh, flow_direction(0.0), self.settings, occlusion=True)
        self.assertEqual(int(np.count_nonzero(visible)), 2)

    def test_self_shadowing_visibility_is_rejected(self) -> None:
        # A ray origin offset below the mesh's numerical floor re-hits its own
        # facet, so every windward panel reports as shadowed and every
        # coefficient silently integrates to zero.
        sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
        mesh = condition_mesh(sphere, self.settings)
        with self.assertRaises(ValueError):
            compute_visible_facets(mesh, flow_direction(0.0), replace(self.settings, visibility_epsilon_fraction=1e-14))
        visible = compute_visible_facets(mesh, flow_direction(0.0), self.settings)
        self.assertGreater(int(np.count_nonzero(visible)), 0)

    def test_visibility_depends_only_on_direction(self) -> None:
        # build_aero_thermal_database computes one mask per attitude and reuses
        # it across altitude and Mach.  That is only sound while visibility is
        # independent of flow state, so assert it rather than assume it.
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        mesh = condition_mesh(sphere, self.settings)
        direction = flow_direction(15.0)
        thin = FlowState(1e-5, 2.0, 200.0, 7000.0, 24.0)
        thick = FlowState(0.4, 4.0e4, 260.0, 1800.0, 5.5)
        reference = compute_visible_facets(mesh, direction, self.settings)
        for flow in (thin, thick):
            result = evaluate_panel_aerodynamics(mesh, flow, self.vehicle, direction, self.settings)
            np.testing.assert_array_equal(result.visible, reference)

    def test_supplied_visible_mask_reproduces_the_computed_one(self) -> None:
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        mesh = condition_mesh(sphere, self.settings)
        radii = estimate_local_radius(mesh, self.settings)
        direction = flow_direction(20.0)
        flow = FlowState(1e-4, 5.0, 220.0, 6000.0, 20.0)
        mask = compute_visible_facets(mesh, direction, self.settings)
        computed = evaluate_panel_aerodynamics(mesh, flow, self.vehicle, direction, self.settings)
        supplied = evaluate_panel_aerodynamics(mesh, flow, self.vehicle, direction, self.settings, visible=mask)
        self.assertEqual((supplied.cd, supplied.cl, supplied.cy), (computed.cd, computed.cl, computed.cy))
        np.testing.assert_allclose(supplied.coefficient_moment_body, computed.coefficient_moment_body)
        heat_computed = evaluate_panel_heating(mesh, radii, flow, self.vehicle, direction, self.settings)
        heat_supplied = evaluate_panel_heating(mesh, radii, flow, self.vehicle, direction, self.settings, visible=mask)
        self.assertEqual(heat_supplied.peak_heat_flux_w_m2, heat_computed.peak_heat_flux_w_m2)
        self.assertEqual(heat_supplied.integrated_heat_rate_w, heat_computed.integrated_heat_rate_w)

    def test_wrong_length_visible_mask_is_rejected(self) -> None:
        cube = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        mesh = condition_mesh(cube, self.settings)
        flow = FlowState(1e-4, 5.0, 220.0, 6000.0, 20.0)
        with self.assertRaises(ValueError):
            evaluate_panel_aerodynamics(
                mesh, flow, self.vehicle, flow_direction(0.0), self.settings,
                visible=np.ones(len(mesh.faces) + 1, dtype=bool),
            )

    def test_peak_heat_flux_reports_when_the_radius_clamp_sets_it(self) -> None:
        # Local flux scales as radius**-0.5, so a peak sitting on a clamped
        # radius is set by minimum_radius_m rather than by the geometry.  A
        # clamp far above every real radius forces that state everywhere.
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        mesh = condition_mesh(sphere, self.settings)
        flow = FlowState(1e-4, 5.0, 220.0, 6000.0, 20.0)
        direction = flow_direction(0.0)
        clamped = replace(self.settings, minimum_radius_m=1.5, maximum_radius_m=2.0)
        radii = estimate_local_radius(mesh, clamped)
        self.assertTrue(np.all(radii.clamped_vertices))
        forced = evaluate_panel_heating(mesh, radii, flow, self.vehicle, direction, clamped)
        self.assertTrue(forced.peak_is_clamp_limited)
        free = estimate_local_radius(mesh, self.settings)
        self.assertFalse(np.any(free.clamped_vertices))
        unforced = evaluate_panel_heating(mesh, free, flow, self.vehicle, direction, self.settings)
        self.assertFalse(unforced.peak_is_clamp_limited)
        # The peak follows the clamp while the integral stays comparable.
        self.assertLess(forced.peak_heat_flux_w_m2, unforced.peak_heat_flux_w_m2)

    def test_analytic_curvature_recovers_a_known_radius(self) -> None:
        # A sphere of radius 0.4 has both curvatures equal to -1/0.4 everywhere.
        # Feeding that exactly must return 0.4, with no fallback population.
        from rfd.analysis_mesh import SurfaceCurvature, curvature_radius_estimate

        radius = 0.4
        mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=4, radius=radius), self.settings)
        samples = trimesh.creation.icosphere(subdivisions=5, radius=radius).vertices
        curvature = SurfaceCurvature(np.asarray(samples), np.full(len(samples), -1.0/radius), np.full(len(samples), -1.0/radius))
        estimate = curvature_radius_estimate(mesh, curvature, self.settings)
        np.testing.assert_allclose(estimate.vertex_conditioned_m, radius, rtol=1e-9)
        for population in (estimate.concave_vertices, estimate.planar_vertices, estimate.pocket_vertices,
                           estimate.clamped_vertices, estimate.unresolved_vertices):
            self.assertEqual(int(np.count_nonzero(population)), 0)

    def test_curvature_from_a_different_body_is_rejected(self) -> None:
        # The sidecar must describe the mesh it is paired with.
        from rfd.analysis_mesh import SurfaceCurvature, curvature_radius_estimate

        mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=3, radius=0.4), self.settings)
        elsewhere = trimesh.creation.icosphere(subdivisions=3, radius=0.4).vertices + np.array([5.0, 0.0, 0.0])
        curvature = SurfaceCurvature(np.asarray(elsewhere), np.full(len(elsewhere), -2.5), np.full(len(elsewhere), -2.5))
        with self.assertRaises(ValueError):
            curvature_radius_estimate(mesh, curvature, self.settings)

    def test_curvature_sidecar_round_trip(self) -> None:
        from rfd.analysis_mesh import load_surface_curvature

        points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "body.curvature.npz"
            np.savez_compressed(path, points_m=points, k1_per_m=np.array([-2.0, -2.0]), k2_per_m=np.array([-1.0, -1.0]))
            loaded = load_surface_curvature(path)
            np.testing.assert_allclose(loaded.points_m, points)
            np.testing.assert_allclose(loaded.k2_per_m, [-1.0, -1.0])
            bad = Path(directory) / "bad.curvature.npz"
            np.savez_compressed(bad, points_m=points, k1_per_m=np.array([np.nan, -2.0]), k2_per_m=np.array([-1.0, -1.0]))
            with self.assertRaises(ValueError):
                load_surface_curvature(bad)
            with self.assertRaises(ValueError):
                load_surface_curvature(Path(directory) / "absent.curvature.npz")

    def test_mesh_curvature_recovers_known_curvature_without_a_surface(self) -> None:
        # The fallback for a third-party STL: no analytic surface, curvature
        # from the triangles alone.  A sphere and a cylinder have known answers.
        from rfd.analysis_mesh import curvature_radius_estimate, mesh_curvature

        for radius in (0.5, 0.1):
            mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=3, radius=radius), self.settings)
            estimate = curvature_radius_estimate(mesh, mesh_curvature(mesh, self.settings), self.settings)
            self.assertAlmostEqual(float(np.median(estimate.vertex_conditioned_m)) / radius, 1.0, delta=0.06)
            self.assertEqual(int(np.count_nonzero(estimate.pocket_vertices)), 0)
        cylinder = trimesh.creation.cylinder(radius=0.4, height=2.0, sections=128)
        vertices, faces = trimesh.remesh.subdivide(*trimesh.remesh.subdivide(cylinder.vertices, cylinder.faces))
        mesh = condition_mesh(trimesh.Trimesh(vertices=vertices, faces=faces, process=False), self.settings)
        estimate = curvature_radius_estimate(mesh, mesh_curvature(mesh, self.settings), self.settings)
        wall = np.abs(mesh.vertices_m[:, 2]) < 0.7
        self.assertAlmostEqual(float(np.median(estimate.vertex_conditioned_m[wall])) / 0.4, 1.0, delta=0.05)

    def test_resolvability_flags_a_mesh_too_coarse_for_its_features(self) -> None:
        # A facet wider than the feature it sits on bounds any estimator, so the
        # ratio has to be reported rather than assumed.
        from rfd.analysis_mesh import curvature_radius_estimate, curvature_resolvability, mesh_curvature

        # A uniform sphere has dynamic range 1 and nothing to regress towards,
        # however coarse; a body spanning a sharp chine and a flat deck does.
        sphere = condition_mesh(trimesh.creation.icosphere(subdivisions=2, radius=0.05), self.settings)
        estimate = curvature_radius_estimate(sphere, mesh_curvature(sphere, self.settings), self.settings)
        uniform = curvature_resolvability(sphere, estimate, self.settings)
        self.assertGreater(uniform["ball_radius_m"], 0.0)
        self.assertLess(uniform["radius_dynamic_range"], 2.0)

        torus = condition_mesh(trimesh.creation.torus(major_radius=0.5, minor_radius=0.05,
                                                      major_sections=96, minor_sections=48), self.settings)
        estimate = curvature_radius_estimate(torus, mesh_curvature(torus, self.settings), self.settings)
        varied = curvature_resolvability(torus, estimate, self.settings)
        self.assertGreater(varied["radius_dynamic_range"], uniform["radius_dynamic_range"])
        for report in (uniform, varied):
            self.assertGreaterEqual(report["fraction_ball_exceeds_radius"], 0.0)
            self.assertLessEqual(report["fraction_ball_exceeds_radius"], 1.0)
            self.assertGreaterEqual(report["fraction_ball_over_quarter_radius"], report["fraction_ball_exceeds_radius"])

    def test_a_failed_curvature_fit_fails_hot_not_cold(self) -> None:
        # Heating goes as radius**-0.5, so maximum_radius_m is the coolest answer
        # available.  Sending a failed fit there would hide it in the unsafe
        # direction and make it indistinguishable from a flat panel.
        from rfd.analysis_mesh import SurfaceCurvature, curvature_radius_estimate

        mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=3, radius=0.4), self.settings)
        points = np.asarray(mesh.vertices_m)
        broken = np.full(len(points), -2.5)
        broken[: len(points) // 4] = np.nan
        estimate = curvature_radius_estimate(mesh, SurfaceCurvature(points, broken, broken), self.settings)
        failed = ~np.isfinite(broken)
        self.assertTrue(np.all(estimate.unresolved_vertices[failed]))
        np.testing.assert_allclose(estimate.vertex_conditioned_m[failed], self.settings.minimum_radius_m)
        self.assertTrue(np.all(np.isfinite(estimate.vertex_conditioned_m)))
        np.testing.assert_allclose(estimate.vertex_conditioned_m[~failed], 0.4, rtol=1e-9)

    def test_radius_is_continuous_across_the_significance_threshold(self) -> None:
        # Switching between the one-curvature and two-curvature forms at the
        # threshold is discontinuous by sqrt(largest / significant): here a
        # 4.47x jump in radius between neighbouring panels for no physical
        # reason.  The blend must remove it without moving either limit.
        from rfd.analysis_mesh import _radius_from_curvatures

        significant = 1.0 / self.settings.maximum_radius_m
        largest = 10.0
        smallest = np.linspace(0.0, 3.0 * significant, 3001)
        radius = _radius_from_curvatures(np.full_like(smallest, -largest), -smallest, self.settings)
        step = np.abs(np.diff(radius)) / radius[:-1]
        self.assertLess(float(step.max()), 0.01)
        unblended = math.sqrt(largest / significant)
        self.assertGreater(unblended, 4.0)  # the jump the blend replaces
        # Both limits stay exact: a cylinder keeps 1/largest, a sphere its radius.
        self.assertAlmostEqual(float(radius[0]), 1.0 / largest, places=12)
        self.assertAlmostEqual(
            float(_radius_from_curvatures(np.array([-largest]), np.array([-largest]), self.settings)[0]),
            1.0 / largest, places=12,
        )

    def test_newtonian_sphere_matches_its_closed_form_drag(self) -> None:
        # Modified Newtonian over a sphere integrates exactly to CD = cp_max/2.
        # This is the only check that compares a computed coefficient against a
        # known answer rather than against a sign or a symmetry.
        radius = 0.5
        vehicle = replace(self.vehicle, reference_area_m2=math.pi * radius**2,
                          reference_length_m=2.0 * radius, moment_reference_m=(0.0, 0.0, 0.0))
        errors = []
        for subdivisions in (3, 4, 5):
            mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius), self.settings)
            for mach in (8.0, 20.0):
                flow = FlowState(1e-4, 5.0, 220.0, mach * 300.0, mach)
                result = evaluate_panel_aerodynamics(mesh, flow, vehicle, flow_direction(0.0), self.settings, occlusion=False)
                exact = modified_newtonian_cp_max(mach) / 2.0
                self.assertAlmostEqual(result.cd / exact, 1.0, delta=0.006)
                self.assertAlmostEqual(result.cl, 0.0, places=9)
            errors.append(abs(result.cd - exact) / exact)
        # Panel error must fall with refinement, not merely be small once.
        self.assertLess(errors[1], errors[0] / 2.0)
        self.assertLess(errors[2], errors[1] / 2.0)

    def test_newtonian_incidence_law_on_a_flat_plate(self) -> None:
        # Every windward panel must carry exactly cp_max * sin^2(alpha).  Read
        # the panel field directly so no discretisation error is involved.
        plate = trimesh.creation.box(extents=(1.0, 1.0, 0.002))
        mesh = condition_mesh(plate, self.settings)
        tri = mesh.trimesh()
        for alpha in (10.0, 30.0, 60.0):
            flow = FlowState(1e-4, 5.0, 220.0, 6000.0, 20.0)
            result = evaluate_panel_aerodynamics(mesh, flow, self.vehicle, flow_direction(alpha), self.settings, occlusion=False)
            expected = modified_newtonian_cp_max(20.0) * math.sin(math.radians(alpha)) ** 2
            windward = tri.face_normals[:, 2] < -0.999
            leeward = tri.face_normals[:, 2] > 0.999
            np.testing.assert_allclose(result.panel_cp[windward], expected, rtol=1e-12)
            np.testing.assert_allclose(result.panel_cp[leeward], 0.0, atol=1e-12)

    def test_stagnation_heating_matches_the_krd_correlation(self) -> None:
        # On a sphere of radius R every panel has radius R, and the panel facing
        # the flow has unit incidence, so the peak must be the bare correlation.
        from rfd.analysis_mesh import SurfaceCurvature, curvature_radius_estimate

        radius, density, velocity = 0.4, 1.0e-3, 6000.0
        mesh = condition_mesh(trimesh.creation.icosphere(subdivisions=4, radius=radius), self.settings)
        samples = trimesh.creation.icosphere(subdivisions=5, radius=radius).vertices
        curvature = SurfaceCurvature(np.asarray(samples), np.full(len(samples), -1.0 / radius), np.full(len(samples), -1.0 / radius))
        radii = curvature_radius_estimate(mesh, curvature, self.settings)
        np.testing.assert_allclose(radii.vertex_conditioned_m, radius, rtol=1e-9)
        flow = FlowState(density, 5.0, 220.0, velocity, 20.0)
        heating = evaluate_panel_heating(mesh, radii, flow, self.vehicle, flow_direction(0.0), self.settings, occlusion=False)
        exact = float(kemp_rose_detra_heat_flux(density, velocity, radius))
        self.assertAlmostEqual(heating.peak_heat_flux_w_m2 / exact, 1.0, delta=0.002)
        self.assertFalse(heating.peak_is_clamp_limited)

    def test_heating_trends(self) -> None:
        base = sutton_graves_heat_flux(0.01, 3000.0, 0.2)
        self.assertGreater(sutton_graves_heat_flux(0.04, 3000.0, 0.2), base)
        self.assertGreater(sutton_graves_heat_flux(0.01, 4000.0, 0.2), base)
        self.assertLess(sutton_graves_heat_flux(0.01, 3000.0, 0.4), base)
        self.assertGreater(float(kemp_rose_detra_heat_flux(0.02, 4000.0, 0.1)), 0.0)


def _test_database(entry_path: Path = ENTRY, *, aerodynamic: bool = True) -> AeroThermalDatabase:
    altitudes = np.array([0.0, 50_000.0, 100_000.0])
    mach = np.array([3.0, 10.0, 30.0])
    alpha = np.array([10.0, 20.0, 30.0])
    shape = (3, 3, 3)
    cd = np.full(shape, 0.8 if aerodynamic else 0.0)
    cl = np.full(shape, 0.25 if aerodynamic else 0.0)
    zero = np.zeros(shape)
    heat = np.empty(shape)
    for i, altitude in enumerate(altitudes):
        env = atmosphere(altitude)
        for j, local_mach in enumerate(mach):
            heat[i, j, :] = sutton_graves_heat_flux(env.density_kg_m3, local_mach * env.speed_of_sound_m_s, 0.12)
    vehicle = load_entry_config(entry_path).vehicle
    metadata = {
        "schema_version": DATABASE_SCHEMA_VERSION, "geometry_sha256": load_config(GEOMETRY).source_hash,
        "reference": {"area_m2": vehicle.reference_area_m2, "length_m": vehicle.reference_length_m},
    }
    return AeroThermalDatabase(altitudes, mach, alpha, cd, cl, zero, heat, heat, heat, metadata)


class DatabaseAndTrajectoryTests(unittest.TestCase):
    def test_database_round_trip_and_node_interpolation(self) -> None:
        database = _test_database()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "aero.npz"
            save_database(database, path)
            loaded = load_database(path)
            point = loaded.evaluate(50_000.0, 10.0, 20.0)
            self.assertAlmostEqual(point.cd, 0.8)
            loaded.assert_compatible(load_config(GEOMETRY).source_hash, load_entry_config(ENTRY).vehicle)

    def test_entry_energy_decreases_and_heat_load_is_monotonic(self) -> None:
        entry = replace(load_entry_config(ENTRY), terminal=replace(load_entry_config(ENTRY).terminal, maximum_time_s=500.0))
        trajectory = propagate_entry(entry, _test_database())
        energy = trajectory.velocity_m_s**2 / 2.0 - EARTH_MU_M3_S2 / trajectory.radius_m
        self.assertLessEqual(float(energy[-1]), float(energy[0]) + 1e-3)
        self.assertTrue(np.all(np.diff(trajectory.heat_load_j_m2) >= -1e-9))
        self.assertTrue(np.all(np.isfinite(trajectory.altitude_m)))
        self.assertGreater(trajectory.downrange_m[-1], 0.0)

    def test_exceeded_constraints_are_named_individually(self) -> None:
        # A single boolean cannot separate a heat-flux breach, which is
        # clamp-sensitive, from a load-factor breach, which is not.
        from rfd.mission_cli import _exceeded_constraints

        entry = replace(load_entry_config(ENTRY), terminal=replace(load_entry_config(ENTRY).terminal, maximum_time_s=500.0))
        trajectory = propagate_entry(entry, _test_database())
        generous = replace(entry.constraints, dynamic_pressure_pa=1e12, load_factor_g=1e12, heat_flux_w_m2=1e12)
        self.assertEqual(_exceeded_constraints(trajectory, generous), [])
        heat_only = replace(generous, heat_flux_w_m2=float(trajectory.heat_flux_w_m2.max()) / 2.0)
        self.assertEqual(_exceeded_constraints(trajectory, heat_only), ["heat_flux"])
        load_too = replace(heat_only, load_factor_g=float(trajectory.load_factor_g.max()) / 2.0)
        self.assertEqual(_exceeded_constraints(trajectory, load_too), ["load_factor", "heat_flux"])


if __name__ == "__main__":
    unittest.main()
