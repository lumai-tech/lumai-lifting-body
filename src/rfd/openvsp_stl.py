"""OpenVSP-only launcher for analysis STL export."""

from __future__ import annotations

import argparse
from typing import Sequence

from rfd.config import load_config
from rfd.mission_config import load_mesh_config
from rfd.openvsp import export_analysis_stl


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry"); parser.add_argument("settings"); parser.add_argument("output")
    arguments = parser.parse_args(argv)
    try:
        exported = export_analysis_stl(load_config(arguments.geometry), load_mesh_config(arguments.settings), arguments.output)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(exported.stl_path)
    print(exported.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
