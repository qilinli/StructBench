# WORKFLOW.md

*Multi-machine session venues and git workflow. Read at session start; identify
your venue before making any change.*

---

## Why this exists

The project is worked on by multiple Claude Code sessions (and the human) from
different places at once. A git branch checkout is a property of a *folder*,
not of a session: two writers in one folder silently overwrite each other.
Venue separation makes those conflicts structurally impossible instead of a
matter of discipline.

## Venues

A venue is one clone of the repository on one machine. Identify it at session
start and work only in its folder:

| Venue | Detect by | Folder | Role |
|---|---|---|---|
| **Development** | Windows or any other separate clone | that clone | Feature work on feature branches, synced through GitHub. |
| **GPU server** | the maintainer's Linux GPU server, reached over SSH | `~/data/code/StructBench`, with the environment in `~/data/envs/structbench`, data in `~/data/datasets/structbench` and run outputs in `~/data/outputs/structbench` | Training and evaluation on a GPU. **Never edit code here**: the clone moves by `git pull --ff-only` between jobs. The machine is shared, so look at `nvidia-smi` before starting a job and name the card with `CUDA_VISIBLE_DEVICES`. |

The DUG cluster, which held the operations and debug venues until 2026-12,
is gone: the account has expired. Its job scripts (`tools/hpc/dug/`) were
removed on 2026-12-27 and remain in git history, where they record how the
registered runs were launched.

## Session start ritual

Every new Claude Code session, in order, before any work:

1. **Identify the venue** (table above) and work only in its folder.
2. **Ask the human to name the session for its venue and focus** —
   `/rename <venue>-<focus>`, e.g. `win-dev-benchmarks`, `gpu-server-eval` — unless it is
   already named. Unnamed parallel sessions become indistinguishable in
   session lists, and the name is how the human tracks which seat did what.
3. **Sync**: `git pull --ff-only` now; push your branch when stopping. On
   the GPU server, pull only when none of your jobs is running (next section).

## A checkout that runs jobs

A checkout that queued or running jobs execute moves only by deliberate
`git merge` / `git pull --ff-only` **between** jobs, never while they are
queued or running, and never by editing files in place. Every training run
records its commit (`config.json`), which is the link between gitignored
`runs/` artifacts and code history.

## Git rules (all venues)

- **One branch has one writer at a time.** Parallel work streams get parallel
  branches, even when the same human drives both sessions. (Worktrees of
  one repository enforce this: git refuses to check the same branch out in
  two of them.)
- **Sync ritual:** `git pull --ff-only` before starting work in a separate
  clone; push your branch when stopping. Between worktrees of one
  repository no push is needed — they share one history.
- **Code moves between machines only through git.** Never copy files sideways
  (a stale CRLF snapshot from exactly that mistake cost a day; on Windows set
  `git config core.autocrlf input`).
- **`main` moves only on the human's explicit in-session instruction**
  (authority tiers in CLAUDE.md, ADR-0023), and release actions remain fully
  human (forbidden tier).
- Branches are short-lived: merge within days, delete after merging.

## Publication note

The repository is public. A full-history audit (2026-08-27, v0.3 release
prep) confirmed no private material has ever been tracked on any ref:
`RESEARCH-PROGRAM.md`, `research/`, `scratch/`, `runs/`, and `models/`
appear in no commit — the earlier version of this note assumed
`RESEARCH-PROGRAM.md` existed in pre-2026-07-02 history, but it never
landed. `scratch/`, `runs/`, and `models/` stay local-only and gitignored;
keep them that way — dated notes, run outputs, and checkpoint archives
never enter git. The maintainer's datasets stay outside the repository too
and are passed by path (`--dataset <dir>`): no dataset name, split, case id
or constant may appear in a public file, and before a push or merge the
*commit trees* of the range, not just the working tree, are scanned for
them (ADR-0071; the checklist is in `docs/datagen/abaqus-lessons.md`). `RESEARCH-PROGRAM.md` and `research/` were retired in
September 2026 (ADR-0065): the maintainer's research documents now live
outside the repository altogether, nothing in the repo may depend on
them, and their `.gitignore` entries stay as a guard against accidental
re-creation. *(Original note moved from ROADMAP.md at its retirement,
2026-07-05; rewritten after the audit, 2026-08-27; updated 2026-09-15.)*
