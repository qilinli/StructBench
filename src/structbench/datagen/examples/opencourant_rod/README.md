# opencourant_rod

One copper-like rod striking a frictionless rigid wall at 150 m/s, run by
OpenCourant. `structbench-datagen new <dir> --solver opencourant` copies this
definition.

OpenCourant is experimental (ADR-0079). Every stage runs, but the data is not
a benchmark's reference data until the maintainer admits the solver.

OpenCourant runs the rod as a wedge two degrees wide and one element thick.
`convert` stores the wedge's front face as a 2D axisymmetric case. The clock
is short so one pilot finishes quickly: 9 frames to 0.0078125 ms on a 2x16
mesh. Production data would use a longer horizon and a finer mesh.

`<exe>` is `docker:ghcr.io/opencourant/opencourant:latest`, or a native
`starter` with the matching `engine` beside it.

    structbench-datagen check     <this dir>
    structbench-datagen generate  --dataset <this dir> --work-root <runs> --split pilot
    structbench-datagen run       --sweep <runs>/opencourant_rod --solver-exe <exe>
    structbench-datagen convert   --sweep <runs>/opencourant_rod

There is no `export` stage, because Python reads OpenCourant's `T01` and
`Annn` files directly. The stages are described in `docs/DATA_GENERATION.md`.
