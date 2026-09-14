from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
import unittest

from rfd.config import ConfigError, load_config, load_config_text
from rfd.geometry import dimensions_at, sections
from rfd.preview import preview_svg, surface_mesh


ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "geometry.json"
MESH_CONFIG = ROOT / "configs" / "aero_mesh.json"


class GeometryTests(unittest.TestCase):
    def test_analytic_geometry_is_preserved_in_openvsp_coordinates(self) -> None:
        geometry = load_config(CONFIG)
        curves = sections(geometry)
        self.assertEqual((geometry.section_count, len(curves), len(curves[0])), (41, 41, 33))
        self.assertTrue(all(math.isfinite(value) for curve in curves for point in curve for value in (point.x_m, point.y_m, point.z_m)))
        self.assertTrue(all(curve[0] == curve[-1] for curve in curves))
        # OpenVSP splits a closed EditCurve at its half-parameter when skinning
        # a fuselage; an odd segment count opens the loft along one seam.
        self.assertTrue(all((len(curve) - 1) % 2 == 0 for curve in curves))
        points = [point for curve in curves for point in curve]
        self.assertAlmostEqual(min(point.x_m for point in points), 0.0)
        self.assertAlmostEqual(max(point.x_m for point in points), 1.2)
        self.assertAlmostEqual(min(point.y_m for point in points), -0.325)
        self.assertAlmostEqual(max(point.y_m for point in points), 0.325)
        self.assertAlmostEqual(min(point.z_m for point in points), -0.17998024630813972)
        self.assertAlmostEqual(max(point.z_m for point in points), 0.31497149008622455)
        upper = dimensions_at(geometry, 0.55)
        lower = dimensions_at(geometry, 0.58)
        self.assertAlmostEqual(upper.upper_m, 0.315)
        self.assertAlmostEqual(lower.lower_m, 0.18)
        area = sum(left.y_m * right.z_m - right.y_m * left.z_m for left, right in zip(curves[20], curves[20][1:]))
        self.assertGreater(area, 0.0)
        svg = preview_svg(geometry)
        self.assertIn("Side profile", svg)
        self.assertIn("upper deck", svg)
        mesh = surface_mesh(geometry)
        self.assertEqual(len(mesh.x_m), 41 * 32)
        self.assertEqual(len(mesh.first), 40 * 32 * 2)

    def test_rejects_missing_or_impossible_geometry(self) -> None:
        source = json.loads(CONFIG.read_text(encoding="utf-8"))
        cases = []
        missing = dict(source)
        missing.pop("deck")
        cases.append(missing)
        too_wide = json.loads(json.dumps(source))
        too_wide["planform"]["control_width_m"] = 0.9
        cases.append(too_wide)
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ConfigError):
                    load_config_text(json.dumps(case))

    def test_openvsp_export_when_available(self) -> None:
        try:
            import openvsp  # noqa: F401
        except ImportError:
            self.skipTest("OpenVSP Python API is unavailable")
        from rfd.openvsp import export_model

        with tempfile.TemporaryDirectory() as directory:
            exported = export_model(load_config(CONFIG), Path(directory) / "geometry.vsp3")
            report = json.loads(exported.report_path.read_text(encoding="utf-8"))
            self.assertTrue(exported.model_path.is_file())
            self.assertEqual(report["component_count"], 1)
            self.assertGreater(report["wet_volume_m3"], 0.0)
            self.assertLessEqual(max(report["span_error_fraction"].values()), 0.02)
            self.assertLessEqual(report["section_error_fraction"], 0.02)

    def test_mirrored_sections_are_rejected_when_available(self) -> None:
        try:
            import openvsp as vsp
        except ImportError:
            self.skipTest("OpenVSP Python API is unavailable")
        from rfd.geometry import Point, sections
        from rfd.openvsp import _add_fuselage, _section_error

        # A per-section mirror preserves bounds, wetted area and volume, so only
        # the cross-section comparison can see it.
        geometry = load_config(CONFIG)
        curves = sections(geometry)
        mirrored = tuple(
            tuple(Point(point.x_m, point.y_m, centre - point.z_m) for point in curve)
            for curve, centre in (
                (curve, min(p.z_m for p in curve) + max(p.z_m for p in curve)) for curve in curves
            )
        )
        vsp.ClearVSPModel()
        body_id = _add_fuselage(vsp, geometry, mirrored)
        vsp.Update()
        self.assertGreater(_section_error(vsp, body_id, curves), 0.02)

    def test_openvsp_analysis_stl_export_when_available(self) -> None:
        try:
            import openvsp  # noqa: F401
        except ImportError:
            self.skipTest("OpenVSP Python API is unavailable")
        from rfd.mission_config import load_mesh_config
        from rfd.openvsp import export_analysis_stl

        with tempfile.TemporaryDirectory() as directory:
            exported = export_analysis_stl(load_config(CONFIG), load_mesh_config(MESH_CONFIG), Path(directory) / "geometry.stl")
            report = json.loads(exported.report_path.read_text(encoding="utf-8"))
            self.assertGreater(exported.stl_path.stat().st_size, 0)
            self.assertEqual(report["source_sha256"], load_config(CONFIG).source_hash)
            self.assertEqual(report["tessellation"]["tess_w"], 17)


if __name__ == "__main__":
    unittest.main()
