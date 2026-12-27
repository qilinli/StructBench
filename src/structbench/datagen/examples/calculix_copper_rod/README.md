# calculix_copper_rod — the CalculiX example dataset definition

One copper-like rod striking a frictionless rigid wall at 100 to 200 m/s: the
rod of the `abaqus_conformance` example, run by CalculiX 2.24. It is the
conformance case of `docs/datagen/calculix-conformance.md` and the template
`structbench-datagen new <dir> --solver calculix` copies.

**CalculiX is experimental (ADR-0079).** Every stage runs, but the data is not a
benchmark's reference data until the maintainer admits the solver.

CalculiX runs the rod as a wedge two degrees wide and one element thick: `C3D8I`
elements, a column of `C3D6` on the axis, and each front node tied to the back
node behind it. `convert` stores the wedge's front face, so a case is a 2D
axisymmetric mesh with energies and wall force for the whole rod. Production is
level 2, 8 elements across the radius and 64 along the length. Level 1 (4x32)
exists for the convergence ladder and is too coarse to use.

Checked on 2026-12-28 as shipped, its three 8x64 pilots ended within 0.2 % of an
independent solver's length and 1.8 % of its face radius, gained at most 0.007 % of
their energy and went at most 0.006 mm into the wall. The full table and what is
still open are in `docs/datagen/calculix-conformance.md`.

## Running it

The definition's directory must be a git repository with a commit: every case's
provenance records the commit it was generated from. `<ccx>` is a native CalculiX
2.24 (`ccx`, on the path or by its full path) or `docker:<image>`, which runs the
`ccx` inside that image.

    structbench-datagen check     <this dir>
    structbench-datagen preflight --dataset <this dir> --work-root <runs> --solver-exe <ccx>
    structbench-datagen generate  --dataset <this dir> --work-root <runs>
    structbench-datagen run       --sweep <runs>/calculix_copper_rod --solver-exe <ccx>
    structbench-datagen convert   --sweep <runs>/calculix_copper_rod
    structbench-datagen verify    --sweep <runs>/calculix_copper_rod --dataset <this dir>
    structbench-datagen converge  --sweep <runs>/calculix_copper_rod --dataset <this dir>
    structbench-datagen archive   --sweep <runs>/calculix_copper_rod --dataset <this dir> --data-root <tree>
    structbench-datagen card      --sweep <runs>/calculix_copper_rod --dataset <this dir>

There is no `export` stage to run, because Python reads CalculiX's files
directly. `verify` exits 1 on one row, `solver_identity_complete`: CalculiX prints
its version and thread count but no revision or precision. The definition accepts
that gap.

`generate` opens a split that is not a probe only against a passing preflight
stamp for the current definition. To run the three pilots alone, without a
preflight, add `--split pilot`. `archive` never deletes a CalculiX raw file, with
`--prune-raw` or without. The stages are described in `docs/DATA_GENERATION.md`.
