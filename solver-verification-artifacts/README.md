# Solver verification artifacts

Decks, logs, histories, summaries and scripts for the `16x64` elastic runs and the copper
runs of 2026-12-22 (16 runs). The results are in `opencourant-verification-runs.csv` and
`calculix-verification-runs.csv`.

**Not for merge.** This folder is for pull-request review (`SOLVER_VERIFICATION.md`
section 6.2). Delete it, and its lines in `.gitignore`, before merging into `main`.

## Layout

```
<solver>/scripts/             runner and scoring scripts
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

## Rerun

Set `SOLVER_RUNS_DIR` to a new folder. **Never point it at the committed `runs/`**, because
the runners and scorers overwrite what is there.

- **OpenCourant** uses the Docker image `ghcr.io/opencourant/opencourant` at digest
  `sha256:31f53aab37da92e77831e6d276280cac34dfa9b415d3e3f7d495c3b07b2b8093`, tagged
  `latest`. Score with the `score_track_*.py` script for the same track.
- **CalculiX** uses the image `structbench-ccx:2.24-arm64`, built from
  `calculix/scripts/docker-arm64`. The CalculiX 2.24 source it needs is not included.
  `run_one.py` also scores. `copper_history.py` then writes the copper `history.csv`.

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
