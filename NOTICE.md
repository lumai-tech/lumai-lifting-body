# Third-party method notice

`src/rfd/analysis_mesh.py` and `src/rfd/aerodynamics.py` selectively adapt the
algorithmic decomposition and published equations used by **FOSTRAD: the Free
Open Source Tool for Re-entry of Asteroids and Debris**, copyright 2021 the
University of Strathclyde and its authors.

FOSTRAD is distributed under the Mozilla Public License 2.0. The original
source and its complete license are available at:

- https://github.com/strath-ace/FOSTRAD_Aerodynamics_Aerothermodynamics
- https://www.mozilla.org/MPL/2.0/

Relevant references requested by the upstream authors:

1. Falchi et al., “FOSTRAD: An advanced open source tool for re-entry
   analysis,” 15th Reinventing Space Conference, 2017.
2. Mehta et al., “An open source hypersonic aerodynamic and aerothermodynamic
   modelling tool,” 8th European Symposium on Aerothermodynamics for Space
   Vehicles, 2015.
3. Benedetti et al., “Low-fidelity modelling for aerodynamic characteristics
   of re-entry objects,” Stardust Final Conference, 2018.

The Python ray-casting, data models, configuration, propagation and workflow
in this repository are not part of upstream FOSTRAD. No vehicle-validation
claim is implied by either implementation.

Mesh-derived curvature in `src/rfd/analysis_mesh.py` uses the discrete
Gaussian and mean curvature measures provided by `trimesh`, after Meyer et al.,
"Discrete Differential-Geometry Operators for Triangulated 2-Manifolds" (2003).

FOSTRAD's own `RadiusSmoothFunc` was reviewed and not adopted. It applies the
Rusinkiewicz (2004) curvature tensor, via Itzik Ben Shabat's BSD 3-Clause
MATLAB implementation, followed by neighbourhood smoothing. Neither is used
here, so no BSD attribution is carried: measurement showed the accuracy limit
on saddle-dominated lifting bodies to be the curvature dynamic range of the
surface rather than the estimator, which a different tensor or a further
smoothing pass would not address.
