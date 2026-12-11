# Second-solver elastic gate

## 1. Frozen problem

Week 1–2 elastic gate only. Not the copper rod. Not a speed sweep.

- Axisymmetric elastic rod
- Radius 5 mm, length 20 mm, gap 1 mm to the wall
- Speed 10 mm/ms along the axis into a frictionless rigid wall. If the solver has no analytic plane, use an equivalent meshed stiff wall and record that in the solver row.
- Material: E 1000 MPa, nu 0.3, rho 0.001 g/mm³ (g-mm-ms)
- Mesh: 4 elements across the radius, 16 along the length
- End time 0.40 ms
- No plasticity, no friction, no mass scaling, no numerical damping that throws energy away on purpose

A checker may change only the solver’s input syntax. Geometry, speed, mesh, and end time stay frozen.

## 2. Pass rule

Locked before any further runs. Same rule for every solver. These are the only acceptance criteria.

- **Scale check (before any verdict).** While the rod is still in free flight, kinetic energy must match ½mv² on a stated convention: full circle, per radian, or CalculiX’s 2° slice. If it does not match, the run is unfinished. Record which convention was used.
- **Rebound.** Hit-face axial velocity reverses. Hit face is off the wall at 0.40 ms.
- **Energy.** After separation, kinetic + strain + contact-spring energy within **1%** of free-flight kinetic energy. Friction work = 0. Contact-spring energy back near 0. A dip during contact is allowed if the total returns.
- **Wall push.** Force integrated over the whole run equals change in axial momentum, same convention, within **5%**. A force that freezes after the rod has left is a fail.

Default dissipative integrator settings are a failed setup, not a failed solver. CalculiX default ALPHA=-0.05 must be ALPHA=0. Code_Aster example Newmark (0.28/0.55 or 0.49/0.9) must be beta=0.25, gamma=0.5.

## 3. Solver table

Closed and paper rejects first, then the run order, then the later wave. Rebound, energy, and impulse stay empty until that solver is run.

| Solver | Suitability (one short line) | Built? | Rebound | Energy | Impulse | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| OpenCourant | Suitable on paper for axisymmetric impact | yes (local Docker) | yes | 12.5 → 11.58 (~7% loss; ~0.57 hourglass, ~0.35 unnamed) | fail (force ~100× too small, then stuck; rerun without hit-face BCS clash same fail) | fail |
| Elmer | Contact examples steady/Cartesian; no dynamic axisymmetric impact shown |  |  |  |  | reject (paper) |
| FrontISTR | Explicit contact needs 3 displacement DOFs; 2D axisym refused |  |  |  |  | reject (paper) |
| Akantu | No axisymmetric continuum path |  |  |  |  | reject (paper) |
| FEBio | No axisymmetric continuum elements |  |  |  |  | reject (paper) |
| OOFEM | Contact present; no axisymmetric handling shown |  |  |  |  | reject (paper) |
| sparselizard | No general contact shown |  |  |  |  | reject (paper) |
| deal.II | No dynamic axisymmetric impact |  |  |  |  | reject (paper) |
| MFEM | Contact miniapp not dynamic impact; no axisym |  |  |  |  | reject (paper) |
| MBDyn | Multibody, not a continuum rod |  |  |  |  | reject (paper) |
| Impact (Forssell) | Unmaintained / inaccessible; not a candidate |  |  |  |  | reject (paper) |
| Cast3M | Licence not shown OSS |  |  |  |  | reject (paper) |
| solids4foam | Has axisym copper impact; time schemes dissipate. Out of this energy gate (possible later copper cross-check only) |  |  |  |  | reject (this gate) |
| 1. CalculiX | implicit dynamic, ALPHA=0, rigid wall, 2° slice | yes (2.24) | yes, off the wall at 0.40 ms | 2° slice, 0.36% above free flight after separation | 2° slice, 0.02% vs momentum change, force back to 0 | pass |
| 2. Code_Aster | Only if CalculiX cannot build or fails the numbers. Implicit Newmark + contact; tests sdnv100a / sdnv103; per-radian bookkeeping; amd64 container |  |  |  |  |  |
| 3. MOOSE | Only if Code_Aster fails. osx-arm64 conda possible. RZ + dynamic mortar not found as one test |  |  |  |  |  |
| GetFEM | Later wave. Contact mostly hand-written; higher cost |  |  |  |  |  |
| Kratos | Later wave. Contact mostly hand-written; higher cost |  |  |  |  |  |
| FEniCSx | Later wave. Contact mostly hand-written; higher cost |  |  |  |  |  |

**How we pick.** Checkers fill one row each. They do not pick. Pick the first row that passes all three checks, then stop. Wave 1 is CalculiX alone. Wave 2 is Code_Aster, then MOOSE. Wave 3 is GetFEM, then Kratos, then FEniCSx. Parallel swarms are for wave 2 and later. Wave 1 is sequential.

This note is a working note committed on the branch.
