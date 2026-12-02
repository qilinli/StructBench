# Second solver

One rod. Not every speed from 100 to 200 m/s.

The public example, `src/structbench/datagen/examples/abaqus_conformance/`, can throw that rod at any speed in that range. Its plan draws 8 training cases and 3 check cases from the range. This work does not run that set. The brief asks for one impact: the public single-rod example, on one mesh. Later, the comparison uses the cases that are handed over, each at three mesh sizes. Those are still the given cases, not the speed sweep.

The Abaqus answer is given. This project does not launch Abaqus.

## Next

Compare this OpenCourant rod with the Abaqus answer, once that answer is in hand. The two numbers to set side by side are the final length and the hit-face radius.

## 2026-12-02

The public copper rod was run in OpenCourant. One speed, 150 m/s. One mesh, 12 squares across the radius. The run ended normally. At the last stored positions the rod was 30.41 mm long and the hit face had radius 7.44 mm. It started at 40 mm long, with a hit-face radius of 5 mm, so it ended shorter and wider. The input files are not in this repository.

## 2026-12-01

A small elastic rod was thrown at a wall that does not grab. The run ended normally and the rod came back off the wall. The energy fell by about 8%. The wall's push did not match the change in speed. That check did not pass. The input files are not in this repository.

## Activities

- Run that rod in Abaqus. Take the given answer for the one rod.
- Build the same hit as an OpenCourant model.
- Run that too.
- Compare the two answers: how long the rod is at the end, and how wide the hit face got. The handed-in comparison also includes the plastic strain on the hit face, set beside the error from the mesh.
- Write up each run as a card. The card is the record of a run that already happened.
