# Solver verification artifacts

Decks, logs, histories, summaries and scripts for the `16x64` elastic runs and the copper
runs of 2026-12-22 (16 runs), and the follow-up runs of 2026-12-28 (18 runs). The results
are in `opencourant-verification-runs.csv` and `calculix-verification-runs.csv`.

**Not for merge.** This folder is for pull-request review (`SOLVER_VERIFICATION.md`
section 6.2). Delete it, and its lines in `.gitignore`, before merging into `main`.

## Layout

```
<solver>/scripts/             runner and scoring scripts
<solver>/results/             tables for the 2026-12-28 runs
<solver>/runs/<run_id>/
    input/                    solver deck
    logs/                     solver output
    history/                  time history
    summary.json  row.json    full scoring output, and the CSV row
```

`ruff.toml` excludes the scripts from lint, because they are kept as they were run.

## Runs of 2026-12-22

Every run fails its gate. Each `summary.json` says which checks fail.

| Solver | Run | Case | Script |
|---|---|---|---|
| OpenCourant | `A1-3_2d_16x64_kin` | elastic 2D | `run_track_a.py` |
| OpenCourant | `A2-2_2d_16x64_nobv` | elastic 2D | `run_track_a.py` |
| OpenCourant | `A3-1_2d_16x64_h005` | elastic 2D | `run_track_a.py` |
| OpenCourant | `A3-2_2d_16x64_h1e6` | elastic 2D, stops at 0.239 ms | `run_track_a.py` |
| OpenCourant | `B1-4_3d5deg_16x64x1_kin` | elastic 5 degree wedge | `run_track_b.py` |
| OpenCourant | `B2-4_3d5deg_16x64x1_type7` | elastic 5 degree wedge | `run_track_b.py` |
| OpenCourant | `C1_copper_2d_12x96_dt05` | copper 2D | `run_track_c.py` |
| OpenCourant | `C2-1_copper_2d_12x96_dt025` | copper 2D, half time step | `run_track_c.py` |
| OpenCourant | `C3_copper_3d2deg_12x96x1_dt05` | copper 2 degree wedge | `run_c3_wedge.py` |
| CalculiX | `A1-3_2d_16x64_pen` | elastic 2D | `run_one.py A1-3` |
| CalculiX | `B2-5_3d2deg_16x64x1_pen` | elastic 2 degree wedge | `run_one.py B2-5` |
| CalculiX | `C1_copper_12x96` | copper 2D, 150 m/s | `run_one.py C1` |
| CalculiX | `C2-1_copper_12x96_dt_half` | copper 2D, half time step | `run_one.py C2-1` |
| CalculiX | `C3_copper_3d2deg_12x96x1` | copper 2 degree wedge | `run_one.py C3` |
| CalculiX | `C1_copper_12x96_v100` | copper 2D, 100 m/s | `run_one.py C1-100` |
| CalculiX | `C1_copper_12x96_v200` | copper 2D, 200 m/s, crashes at 0.016 ms | `run_one.py C1-200` |

## Follow-up runs of 2026-12-28

None of these runs passes a gate. The partial runs were not scored against one.

### OpenCourant

Run with `run_matrix.py <run_id>` and score with `score_matrix.py`. Each deck is the C3,
`B1-4` or `B2-4` deck with only the listed change.

| Run | Change | Axis length, mm | All-nodes length, mm | Face radius, mm | Peak plastic strain |
|---|---|---|---|---|---|
| C3, remeasured | none | 30.2767 | 30.3164 | 7.2133 | 1.135 |
| `C3-v100_copper_3d2deg_12x96x1_dt05` | 100 m/s | 34.5519 | 34.5713 | 6.2755 | 0.616 |
| `C3-v200_copper_3d2deg_12x96x1_dt05` | 200 m/s | 26.0898 | 26.1973 | 8.3273 | 1.799 |
| `C3-2_copper_3d2deg_24x192x1_dt05` | `24x192` mesh | 30.3392 | 30.3853 | 7.3559 | 1.365 |
| `diag-icpre1_copper_3d2deg_12x96x1_dt05` | `Icpre=1`, diagnostic | 30.3259 | 30.3741 | 7.3347 | 1.165 |
| `diag-icpre2_copper_3d2deg_12x96x1_dt05` | `Icpre=2`, diagnostic | 30.3538 | 30.4050 | 7.4852 | 1.267 |

| Run | Change | Rebound speed ratio (COR) | Leftover internal energy, % | Failed checks |
|---|---|---|---|---|
| `B1-5_3d5deg_32x128x1_kin` | `32x128` mesh | 0.8615 | 6.32 | `6a`, `6b` |
| `B2-5_3d5deg_32x128x1_type7` | `32x128` mesh | 0.8731 | 5.21 | `6a`, `6b` |

`results/` also holds the remeasured C3 run and the face strain comparison. The
`C3-repeat` run listed there is identical to C3, so it has no folder.

### CalculiX, impulse at every increment

`elastic.py wall <earlier run_id>` reruns an earlier deck and prints the wall force at every
increment. The impulse check has a 1% limit.

| Run | Impulse error, every increment | In the earlier CSV row |
|---|---|---|
| `B1-1_3d5deg_4x16x1_n2s_every` | **5.710%** | 0.034% |
| `B1-3_3d2deg_8x32x1_n2s_every` | 0.401% | 5.025% |
| `B2-2_3d5deg_8x32x1_pen_every` | 0.382% | 1.804% |
| `B2-4_3d2deg_4x16x1_pen_every` | 0.408% | 8.734% |
| `B2-5_3d2deg_16x64x1_pen_every` | 0.099% | 3.700% |

`B1-1` gets worse. Its earlier pass depended on which increments were printed.

### CalculiX, tied C3D8I elements

`elastic.py tied` uses `C3D8I` instead of `C3D8` and ties the two wedge faces together.
Both runs are diagnostic, and both still fail the checkerboard check.

| Run | Checkerboard RMS | With `C3D8` | Checkerboard max | With `C3D8` |
|---|---|---|---|---|
| `P2_8x32x1_C3D8I_tied` | 0.144 | 0.183 (`B2-3`) | 0.610 | 0.706 |
| `P2_16x64x1_C3D8I_tied` | 0.153 | 0.169 (`B2-5`) | 0.552 | 0.450 |

### CalculiX, copper

| Run | What it is | Result |
|---|---|---|
| `P3_16x128x1_C3D8` | C3 on a `16x128` mesh, to 0.40 ms (`copper.py`) | all-nodes length 30.3280 mm, axis length 30.2737 mm, face radius 7.1181 mm, peak plastic strain 2.026 |
| `P3_16x128x1_C3D8_energy` | same deck to 0.15 ms, with energies printed | worst energy drift 0.115% |
| `P3_2d_C1_v200_native` | 2D C1 at 200 m/s, to 0.03 ms | **fails at 0.016 ms** |
| `P3_3d_C3_v200_docker` | 3D C3 at 200 m/s, to 0.03 ms | runs through |

- **`P3_2d_C1_v200_native` fails although its log says `Job finished`.** The log also
  reports `no convergence in incplas`, and displacements are NaN from 0.016 ms.
- `P3_3d_C3_v200_docker` covers only 0.03 ms, so it does not show that a full run works.

## Rerun

Set `SOLVER_RUNS_DIR` to a new folder. **Never point it at the committed `runs/`**, because
the runners and scorers overwrite what is there.

- **OpenCourant** uses the Docker image `ghcr.io/opencourant/opencourant` at digest
  `sha256:31f53aab37da92e77831e6d276280cac34dfa9b415d3e3f7d495c3b07b2b8093`, tagged
  `latest`. Score with the `score_track_*.py` script for the same track.
- **CalculiX** uses the image `structbench-ccx:2.24-arm64`, built from
  `calculix/scripts/docker-arm64`. The CalculiX 2.24 source it needs is not included.
  `run_one.py` also scores. `copper_history.py` then writes the copper `history.csv`.
- **CalculiX follow-up runs**, except `P3_3d_C3_v200_docker`, used the conda-forge
  `calculix` 2.24 build. Set `CCX` to its `ccx` binary. `assemble.py`, which wrote the
  results table, also reads older runs that are not included, so it does not run from here.

## Before relying on a number

- **`final_length_mm` differs between the CSVs.** OpenCourant reports the axis length.
  CalculiX reports the all-nodes length, highest rod node minus lowest.

  | Copper run | Axis, mm | All nodes, mm |
  |---|---|---|
  | OpenCourant C1 | 30.3488 | 30.3985 |
  | OpenCourant C2-1 | 30.3475 | 30.3989 |
  | OpenCourant C3 | 30.2767 | 30.3164 |
  | CalculiX C1 | 30.9808 | 30.9882 |
  | CalculiX C2-1 | 30.9812 | 30.9885 |
  | CalculiX C3 | 30.1312 | 30.2293 |
  | CalculiX C1, 100 m/s | 35.1138 | 35.1158 |

- **OpenCourant C1 is measured at 0.399 ms**, its last animation frame. C2-1 is measured at
  0.400 ms.
- **The CalculiX 200 m/s run has no final results.** Its `summary.json` describes the crash
  frame.
- **`job.stdout` is cut short for CalculiX `B2-5` and `C3`**, at 0.789 and 0.398 ms. The end
  of `job.dat`, which reaches the end time, is kept as `logs/job.dat.tail`.
- **`logs/wait_and_score.json` for CalculiX `B2-5` is out of date.** Use `summary.json`.

## Left out or changed

- Field output and CalculiX `job.dat` (up to 672 MB per run) are left out for size. Copper
  stress and strain checks therefore cannot be fully rescored from this folder.
- Local folder prefixes and the OpenCourant host line were removed from the files.
- The scripts now read their run folder from `SOLVER_RUNS_DIR`. Their scoring code is
  unchanged.
- `copper_history.py` and the CalculiX copper histories were added on 2026-12-28.
- For some CalculiX follow-up runs, `row.json` or `summary.json` was written for this
  folder, or renamed from `result.json`.
