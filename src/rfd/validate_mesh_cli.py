"""Condition an analysis STL and append its topology audit to the report."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from rfd.analysis_mesh import load_and_validate_mesh
from rfd.mission_config import load_mesh_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh"); parser.add_argument("settings")
    arguments = parser.parse_args(argv)
    try:
        mesh = load_and_validate_mesh(arguments.mesh, load_mesh_config(arguments.settings))
        report_path = Path(arguments.mesh).with_suffix(".report.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["conditioned_mesh"] = asdict(mesh.audit)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(arguments.mesh)
    print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
