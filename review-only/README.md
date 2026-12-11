# Not for merge

This folder is on the pull request so the OpenCourant runs can be read.
It is not part of the codebase. Delete this folder before the branch is merged.

The program banner and the host line were removed from the printouts.
Restart files and pictures are not included.

## Copper rod

The public rod: 40 mm long, 10 mm across, one speed of 150 m/s, 12 squares across the radius.
The run ended normally, after 28,219 cycles.
At the last stored positions the rod was 30.41 mm long and the hit face had radius 7.44 mm.
It started at 40 mm long, with a hit-face radius of 5 mm.

`copper-rod/ROD_0000.rad` and `ROD_0001.rad` are the inputs.
`ROD_0000.out` and `ROD_0001.out` are the program printouts.
`RODT01.csv` is the table of positions through the hit.

## Elastic rod

A smaller rod that springs back. The run ended normally and the rod came back off the wall.
The energy fell by about 8%. The wall's push did not match the change in speed.
That check did not pass.

The same kinds of files are in `elastic-rod/`.
