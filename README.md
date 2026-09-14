# Lifting Body geometry

This repository defines one parametric lifting-body geometry and an explicitly
engineering-level entry-analysis workflow. The geometry remains one
OpenVSP `EDIT_CURVE` fuselage. There are no control surfaces, alternate
geometry families, GNC, TPS response, or vehicle-validation claims.

## Quick start

Prepare the local notebook environment once, then launch the workbench:

```sh
scripts/setup
scripts/geometry-workbench
```

`scripts/setup` creates or updates `.venv`, installs the notebook dependencies,
and registers the **Lifting Body** notebook kernel. The launcher has no install
side effects. If JupyterLab is already running, select the **Lifting Body**
kernel before executing the notebook.

The workbench at `notebooks/geometry_workbench.ipynb` provides:

- editable draft JSON;
- 2D side and planform previews, including the upper-deck footprint;
- a rotatable, zoomable 3D isometric view with true physical aspect scaling;
- a button to generate an OpenVSP model from the current draft.

The notebook never modifies the accepted source configuration. Its drafts and
generated artifacts are written below `build/notebook/`.

## Exploratory entry workflow

The standalone analysis path is deliberately separate from geometry input:

```text
geometry.json → sections() → OpenVSP STL → mesh checks/refinement
              → Modified-Newtonian + KRD/Lees table → point-mass entry
```

After `scripts/setup`, run:

```sh
scripts/generate-analysis-mesh \
  configs/geometry.json configs/aero_mesh.json \
  build/aero_mesh/current/body.stl

scripts/build-entry-database \
  configs/geometry.json configs/entry.json configs/aero_mesh.json \
  configs/aero_cases.json build/aero_mesh/current/body.stl \
  build/entry/aero_thermal.npz

scripts/run-entry \
  configs/geometry.json configs/entry.json \
  build/entry/aero_thermal.npz build/entry/results.json
```

Two case grids are provided. `configs/aero_cases.json` is the reference grid
(7 altitudes x 9 Mach x 5 alpha = 315 cases). `configs/aero_cases_fast.json`
keeps the same envelope corners at coarser spacing (3 x 5 x 3 = 45 cases) for
a quicker end-to-end check; substitute it for the fourth argument above.

Database cost is dominated by two fixed pieces rather than by case count.
Exposed-facet visibility depends only on attitude, so it is computed once per
angle of attack and reused across altitude and Mach; the per-case pressure and
heating integration is milliseconds. Curvature estimation over the refined mesh
is the largest single cost. Both grids therefore run in minutes.

The STL acceptance gate requires one connected, consistently wound,
watertight manifold shell. It never fills arbitrary holes. This is intentional:
an OpenVSP export that fails the gate must be fixed at the export boundary,
not silently healed into a different shape.

The baseline export passes that gate with the bundled OpenVSP 3.51.1. Two
export-level defects had to be fixed at the boundary rather than healed in the
mesh:

- OpenVSP splits a closed `EDIT_CURVE` at its half-parameter when skinning a
  fuselage. The sections used to have 31 segments, so no control point landed
  there and the loft opened along one longitudinal seam (400 boundary edges at
  every tessellation tried). Sections now have 32.
- The adapter used to negate the section z coordinate to get a positive-volume
  skin. That also mirrored each section about its own centre, so the exported
  vehicle was upside down. Because the mirror is per-section, it left the
  bounding box, wetted area and volume untouched. The adapter now reverses the
  point order instead, and the export reports a `section_error_fraction`
  measured directly against the analytic cross-sections.

`notebooks/entry_workbench.ipynb` loads an already generated database, runs a
nominal trajectory and deterministic corridor, and renders the standard
trajectory and ground-track figures. It does not run OpenVSP.

[`FINDINGS.md`](FINDINGS.md) records what the analysis path has been verified
to do, what it is measured not to do, and the open questions — including the
evidence behind each boundary below.

### Method boundaries

- Mach 5 and above: pressure-only Modified Newtonian panel integration.
- Mach 3–5: the same method may be evaluated only as a prominently flagged
  extrapolation so a trajectory can terminate at Mach 3.
- Rarefied flow, transonic flow, viscous forces, real-gas chemistry, radiation,
  TPS response, 3/6-DoF motion, closed-loop guidance, uncertainty campaigns and
  certification evidence are outside this implementation.
- KRD/Lees local heating and Sutton–Graves are engineering proxies, not TPS
  design loads.
- A third-party STL that fails the acceptance gate only because of stray
  geometry can be analysed with `--largest-component` on
  `scripts/build-entry-database`. It keeps the largest connected shell, drops
  the rest, and records every dropped shell in `mesh_source`. It never repairs:
  no vertex moves and no gap is bridged. A dropped shell holding more than 0.1%
  of surface area or any meaningful volume is a second body rather than stray
  geometry, and the command fails instead of discarding it — multi-body
  analysis is unsupported. A result produced this way is a result for the
  selected shell, not for the file as supplied, and `mesh_source` says so.
- An STL with no exporter behind it (a third-party mesh, recognised by having no
  `*.report.json`) falls back to curvature estimated from the triangles, and the
  database records `radius_source: mesh_meyer`. That fallback is sound for
  aerodynamic coefficients, which do not depend on curvature at all, and should
  not be relied on for heating: it recovers a sphere or a cylinder to within 5%,
  but on a body whose radii span two orders of magnitude it returns sharp
  features too blunt and flat regions too sharp, under-predicting integrated
  heating by roughly a quarter. Increasing mesh density does not fix this. Read
  `radius_conditioning.resolvability` before trusting a fallback heat load.
- Local curvature comes from the analytic surface, written by the export step
  as `body.curvature.npz` beside the STL, rather than from a quadratic fit to
  the triangles. The fit measured the tessellation instead of the shape:
  subdividing the mesh, which changes neither area nor volume, moved the fitted
  radius by 48-81%. The database step consumes the sidecar and still needs no
  OpenVSP installation.
- Panels are withdrawn from stagnation heating only where both principal
  curvatures bend inward (a pocket). This body is 90% saddle-shaped, so an
  earlier test on the dominant curvature alone flattened roughly half of it and
  under-predicted heating; the reference geometry contains no pocket at all.
- Local heating scales as radius^-0.5, so `peak_heat_flux_w_m2` is governed by
  the curvature conditioning limits rather than by the shape: sweeping
  `minimum_radius_m` from 0.005 m to 0.1 m moves the peak by a factor of 3.5
  while the integrated heat rate moves 12%. Treat the peak as a diagnostic and
  the integral as the comparable quantity. Both the database metadata
  (`radius_conditioning`) and the entry report record what the conditioning did,
  and a peak that lands on a clamped radius is flagged as such.

The FOSTRAD-derived decomposition and licensing notice is in
[`NOTICE.md`](NOTICE.md).

## Generate OpenVSP geometry

The accepted geometry is [`configs/geometry.json`](configs/geometry.json).
Generate it without starting JupyterLab:

```sh
scripts/generate-openvsp configs/geometry.json build/geometry.vsp3
```

The launcher expects OpenVSP 3.51.1 and its matching Python API. By default it
uses `.tools/OpenVSP-3.51.1-MacOS` and `.venv-vsp`. To use another installation,
set `OPENVSP_ROOT` and `OPENVSP_PYTHON` before running the command.

A successful run writes:

- `geometry.vsp3` — one `EDIT_CURVE` fuselage;
- `geometry.report.json` — source hash, OpenVSP version, sampled and OpenVSP
  bounds, span error, wetted area, and wetted volume.

The generator fails before writing final artifacts when OpenVSP returns a
non-finite or non-positive wetted area/volume, or when any bounding-box span
differs from the sampled analytic geometry by more than 2%.

## Geometry contract

All dimensions are metres. The body frame is **x nose-to-aft, y right, z up**.
The top-level JSON schema is strict: unknown and missing fields are rejected.

| Section | Purpose | Key parameters |
| --- | --- | --- |
| `section_count` | Longitudinal sampling density used by the preview and OpenVSP export. | Integer, at least 5. |
| `nose` | Trimmed triaxial ellipsoid at the nose. | `length_m`, transverse/upper/lower radii, `attachment_q`. |
| `body` | Aft continuation envelope and lower-section shape. | Length, width, upper/lower extents, superellipse exponents. |
| `planform` | Quartic Bézier lower planform edge. | Aft tangent, two handles, control-frame position and width. |
| `upper_profile` | G2 quintic upper-crown continuation. | Crown position, height, curvature, and aft conditions. |
| `lower_profile` | G2 quintic lower-belly continuation. | Belly position, depth, curvature, and aft conditions. |
| `deck` | Derived upper deck and chine transition. | Width ratio, chine height/blend fractions, section exponents. |

The configuration loader enforces positive dimensions, valid trim and control
locations, a control frame within the body width, monotonic Bézier handle
placement, and negative crown/belly curvatures. These checks establish that a
geometry can be constructed; they are not aerodynamic or vehicle validation.

## How the geometry is built

```text
geometry.json
  → analytic nose, planform, crown, belly, and deck dimensions
  → closed 33-point cross-sections at section_count positions
  → 2D/3D notebook preview or OpenVSP EDIT_CURVE fuselage
```

Each section is closed and consistently wound. The 3D viewer triangulates those
same sections, so the notebook preview and OpenVSP input share one geometry
definition. The OpenVSP adapter accounts for its local `EDIT_CURVE` vertical
axis convention while preserving the public z-up coordinate system.

## Development and verification

Run pure geometry checks with the project environment:

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Run the complete suite, including the OpenVSP integration test, with the
matching OpenVSP Python environment:

```sh
PYTHONPATH=".tools/OpenVSP-3.51.1-MacOS/python/openvsp:.tools/OpenVSP-3.51.1-MacOS/python/degen_geom:.tools/OpenVSP-3.51.1-MacOS/python/utilities:.tools/OpenVSP-3.51.1-MacOS/python/vsp_airfoils:src" \
  .venv-vsp/bin/python -m unittest discover -s tests -v
```

When changing geometry behavior, keep the 2D preview, 3D mesh, and OpenVSP
export aligned. Update tests and this document whenever the public JSON schema,
coordinate convention, generated artifacts, or workflow changes.

Mission tests cover strict schemas, atmosphere reference points, mesh topology,
conforming refinement of a non-uniform mesh, visibility that depends only on
attitude, rejection of self-shadowing ray offsets, curvature recovered from
analytic input, planar and saddle and pocket classification, the radius clamp
flag on reported peaks, individually named constraint breaches, heating trends,
database round trips and trajectory invariants. Mesh convergence and stable
regression results only establish numerical consistency of these
approximations; they do not validate the lifting body.
