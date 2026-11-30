# Second solver

One rod. Not every speed from 100 to 200 m/s.

The public example, `src/structbench/datagen/examples/abaqus_conformance/`, can throw that rod at any speed in that range. Its plan draws 8 training cases and 3 check cases from the range. This work does not run that set. The brief asks for one impact: the public single-rod example, on one mesh. Later, the comparison uses the cases that are handed over, each at three mesh sizes. Those are still the given cases, not the speed sweep.

The Abaqus answer is given. This project does not launch Abaqus.

## Activities

- Run that rod in Abaqus. Take the given answer for the one rod.
- Build the same hit as an OpenCourant model.
- Run that too.
- Compare the two answers: how long the rod is at the end, and how wide the hit face got. The handed-in comparison also includes the plastic strain on the hit face, set beside the error from the mesh.
- Write up each run as a card. The card is the record of a run that already happened.
