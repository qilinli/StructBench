"""Copy a verified sweep into the data tree; keep a sample of its heavy raw files.

    structbench-datagen archive --sweep <work-root>/<name>
        --dataset <dataset-dir> --data-root <data tree>
        [--split NAME ...] [--prune-raw] [--allow-experimental-prune] [--yes]

The cases are those ``verify.py`` recorded in ``<sweep>/datacheck/
measurements.json``. For each, the run record and the export go to
``<data-root>/raw/<name>/<solver>/<id>/``, and the canonical case to
``<data-root>/canonical/<name>/<id>.h5``. The deck, ``provenance.json``,
``run.json`` and the conversion receipt are always copied. The solver's archiver
names the rest (ADR-0082): its run record, its export if it has one, and the
heavy raw files (for Abaqus, the ODB) when the case is retained. It also says
which files name the licensee or the host; those are copied redacted, and
verified against the redacted bytes. Abaqus's ``runner.log`` is never copied.

Retention comes from ``[retention]`` in ``<dataset-dir>/dataset.toml``:
about ``fraction`` (default 0.05) of the cases, each decided by a hash of
``seed`` and its id, plus the named ``cases``. A named case that is not in the
sweep, and a retained case whose heavy files are gone, are reported.

Without ``--yes`` this prints the plan and writes nothing. With it, each file
is copied through a ``.partial`` name and verified by size and sha256; a file
already at its destination is skipped when identical, and a different one
stops that case with a message -- nothing is ever overwritten, and no local
copy is ever deleted by the copy. ``--prune-raw --yes`` (``--prune-odb`` is its
older name) then deletes the local heavy files that are not retained, a case's
all together or none of them, and only where the archived data was made from
those very bytes: the export's manifest or the conversion receipt names their
sha256. An experimental solver's raw files are kept unless
``--allow-experimental-prune`` is given. The data tree is written at the paths
above and never listed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from structbench.core import (
    Case,
    Response,
    Solver,
    SolverRegistry,
    read_case,
    write_case,
)
from structbench.core.solver import CaseArchiver
from structbench.datagen._wiring import default_registry
from structbench.datagen.convert import RECEIPT_FILE
from structbench.datagen.definition import load_definition, require_datagen_solver
from structbench.datagen.provenance import check_sweep_solver

#: The run record, the solver's export, its heavy raw files, and the canonical file
#: whole or cut to a withheld case's inputs.
KINDS = ("run", "export", "retained", "h5", "h5-inputs")


@dataclass(frozen=True)
class Copy:
    case_id: str
    kind: str  # one of KINDS
    src: Path
    dst: Path


def inputs_only(case: Case, seed_frames: int) -> Case:
    """The case with its response cut to the first ``seed_frames`` frames.

    What a withheld split publishes (ADR-0074 clause 1; open-evaluation plan
    §6): the specimen, the scenario, the solver input and the seed a model
    observes, and none of the frames it is scored on. A stub case (no
    response) is returned as is.
    """
    if case.response is None:
        return case
    r = case.response
    if seed_frames < 1 or seed_frames > r.time.shape[0]:
        raise ValueError(
            f"{case.metadata.case_id}: seed_frames {seed_frames} outside "
            f"1..{r.time.shape[0]}"
        )
    cut = Response(
        time=r.time[:seed_frames],
        node={k: v[:seed_frames] for k, v in r.node.items()},
        element={
            block: {k: v[:seed_frames] for k, v in fields.items()}
            for block, fields in r.element.items()
        },
        globals_={k: v[:seed_frames] for k, v in r.globals_.items()},
    )
    return Case(case.metadata, case.nodes, case.elements, case.materials, cut)


def retained(
    case_ids: list[str], *, fraction: float, seed: int, named: list[str]
) -> set[str]:
    """Cases whose heavy raw files are kept: about ``fraction``, plus ``named``.

    Each case is decided on its own, by where ``sha256("<seed>:<case id>")``
    falls in [0, 1). The answer for a case therefore never depends on which
    other cases one invocation lists (a ``--split``, a partial record) nor on
    a random-number stream, so a later prune cannot delete what an earlier
    archive meant to keep.
    """
    cut = fraction * 2**256
    drawn = {
        c
        for c in case_ids
        if int(hashlib.sha256(f"{seed}:{c}".encode()).hexdigest(), 16) < cut
    }
    return drawn | (set(named) & set(case_ids))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _split_of(sweep: Path, cid: str) -> str | None:
    record = json.loads((sweep / cid / "provenance.json").read_text("utf-8"))
    split = record.get("split")
    return str(split) if split is not None else None


def _case_ids(sweep: Path, splits: list[str] | None) -> list[str]:
    record = json.loads((sweep / "datacheck" / "measurements.json").read_text("utf-8"))
    ids = [c["case_id"] for c in record["cases"]]
    if not splits:
        return ids
    return [cid for cid in ids if _split_of(sweep, cid) in splits]


def plan(
    sweep: Path,
    solver: Solver,
    name: str,
    data_root: Path,
    case_ids: list[str],
    keep: set[str],
    *,
    withheld: frozenset[str] = frozenset(),
    blind_tag: str = "",
) -> list[Copy]:
    """Every copy the archive makes, in case order; missing sources are left out.

    A case of a withheld split (ADR-0074) goes to the canonical tree as
    ``h5-inputs`` — its inputs and seed frames — and whole to
    ``<data-root>/withheld/<name>/<blind_tag>/``; its raw run record is
    archived like any other (the raw tree is never published).
    """
    assert solver.archiver is not None  # require_datagen_solver
    copies = []
    for cid in case_ids:
        case_dir = sweep / cid
        raw = data_root / "raw" / name / solver.name / cid
        artifacts = solver.archiver.archive_artifacts(case_dir, cid)
        records = (
            solver.deck_filename(cid),
            "provenance.json",
            "run.json",
            RECEIPT_FILE,
        )
        sources = [("run", case_dir / record) for record in records]
        sources += [("run", path) for path in artifacts.run_files]
        sources += [("export", path) for path in artifacts.export_files]
        if cid in keep:
            sources += [("retained", path) for path in artifacts.retained_files]
        copies += [Copy(cid, kind, src, raw / src.name) for kind, src in sources]
        h5 = sweep / "canonical" / f"{cid}.h5"
        public = data_root / "canonical" / name / h5.name
        if cid in withheld:
            copies.append(Copy(cid, "h5-inputs", h5, public))
            private = data_root / "withheld" / name / blind_tag / h5.name
            copies.append(Copy(cid, "h5", h5, private))
        else:
            copies.append(Copy(cid, "h5", h5, public))
    return [c for c in copies if c.src.is_file()]


def _copy_inputs_only(c: Copy, seed_frames: int, counts: Counter[str]) -> str | None:
    """Write the withheld case's public file; the reason it stopped, or ``None``.

    HDF5 bytes are not stable across writes, so an existing destination is
    verified by reading it: the same case id and exactly ``seed_frames``
    frames. A file that says anything else is left alone.
    """
    if c.dst.exists():
        have = read_case(c.dst)
        frames = 0 if have.response is None else int(have.response.time.shape[0])
        if have.metadata.case_id == c.case_id and frames == seed_frames:
            counts["verified"] += 1
            return None
        return f"mismatch at {c.dst.name}: a different file is there; left as is"
    c.dst.parent.mkdir(parents=True, exist_ok=True)
    partial = c.dst.with_name(c.dst.name + ".partial")
    write_case(inputs_only(read_case(c.src), seed_frames), partial)
    check = read_case(partial)
    frames = 0 if check.response is None else int(check.response.time.shape[0])
    if check.metadata.case_id != c.case_id or frames != seed_frames:
        partial.unlink()
        return f"inputs-only copy of {c.src.name} did not verify"
    os.replace(partial, c.dst)
    counts["withheld"] += 1
    return None


def _copy_case(
    copies: list[Copy],
    archiver: CaseArchiver,
    counts: Counter[str],
    *,
    seed_frames: int | None = None,
) -> str | None:
    """Copy one case's files; the reason it stopped, or ``None``."""
    for c in copies:
        if c.kind == "h5-inputs":
            if seed_frames is None:
                return "a withheld case needs the seed-frame count"
            reason = _copy_inputs_only(c, seed_frames, counts)
            if reason is not None:
                return reason
            continue
        # The canonical file is StructBench's own; anything else may name a seat.
        payload = None if c.kind == "h5" else archiver.redact_for_archive(c.src)
        if payload is None:
            want, size = _sha256(c.src), c.src.stat().st_size
        else:
            want, size = hashlib.sha256(payload).hexdigest(), len(payload)
        if c.dst.exists():
            if c.dst.stat().st_size == size and _sha256(c.dst) == want:
                counts["verified"] += 1
                continue
            return f"mismatch at {c.dst.name}: a different file is there; left as is"
        c.dst.parent.mkdir(parents=True, exist_ok=True)
        partial = c.dst.with_name(c.dst.name + ".partial")
        if payload is None:
            shutil.copyfile(c.src, partial)
        else:
            partial.write_bytes(payload)
        if partial.stat().st_size != size or _sha256(partial) != want:
            partial.unlink()
            return f"copy of {c.src.name} did not verify"
        os.replace(partial, c.dst)
        counts["copied"] += 1
    return None


def _receipt_gap(case_dir: Path, archived: Path | None) -> str | None:
    """Why the archived canonical file does not stand for the raw files, or None.

    For a solver read directly: nothing between its raw files and the canonical
    file is archived, so ``convert``'s receipt must name the archived bytes.
    """
    if archived is None or not archived.is_file():
        return "no canonical file is archived"
    try:
        receipt = json.loads((case_dir / RECEIPT_FILE).read_text(encoding="utf-8"))
        vouched = receipt["canonical_h5_sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return f"{RECEIPT_FILE}: no canonical sha256 to read ({type(exc).__name__})"
    if _sha256(archived) != vouched:
        return f"{archived.name}: its sha256 is not the conversion receipt's"
    return None


def main(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen archive", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", action="append")
    parser.add_argument(
        "--prune-raw",
        "--prune-odb",
        dest="prune_raw",
        action="store_true",
        help="after the copy, delete the local heavy raw files of the cases that "
        "are not retained, where the archived data vouches for them",
    )
    parser.add_argument(
        "--allow-experimental-prune",
        action="store_true",
        help="let --prune-raw delete an experimental solver's raw files too",
    )
    parser.add_argument("--yes", action="store_true")
    parser.add_argument(
        "--blind-tag",
        default="",
        help="the blind set's tag (blind-v1, ...); required when a withheld "
        "split is archived (ADR-0074)",
    )
    parser.add_argument(
        "--seed-frames",
        type=int,
        default=None,
        help="frames a withheld case publishes: the benchmark protocol's "
        "input_frames; required when a withheld split is archived",
    )
    args = parser.parse_args(argv)

    registry = default_registry() if registry is None else registry
    try:
        defn = load_definition(args.dataset, registry=registry)
        solver = require_datagen_solver(registry.require(defn.solver), "archive")
        check_sweep_solver(args.sweep, solver)
    except ValueError as exc:  # DefinitionError is a ValueError
        print(exc, file=sys.stderr)
        return 2
    archiver = solver.archiver
    assert archiver is not None  # require_datagen_solver
    label = archiver.retained_artifact_label
    name, rules = defn.name, defn.retention
    case_ids = _case_ids(args.sweep, args.split)
    keep = retained(
        case_ids,
        fraction=rules.fraction,
        seed=rules.seed,
        named=list(rules.cases),
    )
    # ADR-0074: cases of a withheld split publish their inputs only.
    withheld_splits = {s.name for s in defn.splits if s.withheld}
    withheld = frozenset(
        cid for cid in case_ids if _split_of(args.sweep, cid) in withheld_splits
    )
    seed_frames = args.seed_frames
    if withheld:
        if not args.blind_tag.strip():
            print(
                "error: --blind-tag is required when a withheld split is archived",
                file=sys.stderr,
            )
            return 2
        # datagen sits below benchmarks (ARCHITECTURE.md layering), so the
        # protocol's input_frames is passed in, never read from a benchmark.py.
        if seed_frames is None or seed_frames < 1:
            print(
                "error: --seed-frames (the protocol's input_frames, >= 1) is "
                "required when a withheld split is archived",
                file=sys.stderr,
            )
            return 2
    copies = plan(
        args.sweep,
        solver,
        name,
        args.data_root,
        case_ids,
        keep,
        withheld=withheld,
        blind_tag=args.blind_tag.strip(),
    )
    unknown = sorted(set(rules.cases) - set(case_ids))
    if unknown:
        print(f"[retention] names cases not among these: {', '.join(unknown)}")
    heavy = {
        cid: archiver.archive_artifacts(args.sweep / cid, cid).retained_files
        for cid in case_ids
    }
    gone = sorted(c for c in keep if not all(p.is_file() for p in heavy[c]))
    if gone:
        print(f"retained but no local {label} to archive: {', '.join(gone)}")
    prunable = {
        cid: present
        for cid in case_ids
        if cid not in keep and (present := [p for p in heavy[cid] if p.is_file()])
    }

    if not args.yes:
        size: Counter[str] = Counter()
        for c in copies:
            size[c.kind] += c.src.stat().st_size
        print(
            f"dry run: {len(case_ids)} cases of {name}, {len(keep)} {label}s retained"
        )
        print(f"  -> {args.data_root / 'raw' / name / solver.name}")
        print(f"  -> {args.data_root / 'canonical' / name}")
        if withheld:
            print(
                f"  withheld: {len(withheld)} cases publish {seed_frames} seed frames; "
                f"whole cases -> {args.data_root / 'withheld' / name / args.blind_tag}"
            )
        for kind in KINDS:
            n = sum(c.kind == kind for c in copies)
            print(f"  {kind}: {n} files, {size[kind] / 1e9:.2f} GB")
        if args.prune_raw:
            freed = sum(p.stat().st_size for paths in prunable.values() for p in paths)
            print(f"  prune: {len(prunable)} local {label}s, {freed / 1e9:.2f} GB")
        print("nothing written; re-run with --yes to copy")
        return 0

    counts: Counter[str] = Counter()
    stopped: dict[str, str] = {}
    by_case: dict[str, list[Copy]] = {}
    for c in copies:
        by_case.setdefault(c.case_id, []).append(c)
    for cid in case_ids:
        reason = _copy_case(
            by_case.get(cid, []), archiver, counts, seed_frames=seed_frames
        )
        if reason is not None:
            stopped[cid] = reason
    print(
        f"copied={counts['copied']} verified={counts['verified']} "
        f"withheld={counts['withheld']} stopped={len(stopped)}"
    )
    for cid, reason in sorted(stopped.items()):
        print(f"  {cid}: {reason}")
    refused = []
    if args.prune_raw:
        for cid, paths in prunable.items():
            if cid in stopped:
                continue  # not archived, so not pruned
            refusal = archiver.vouch_for_prune(
                args.sweep,
                cid,
                paths,
                solver_status=solver.status,
                allow_experimental=args.allow_experimental_prune,
            )
            if refusal is None and solver.exporter is None:
                whole = next((c.dst for c in by_case[cid] if c.kind == "h5"), None)
                refusal = _receipt_gap(args.sweep / cid, whole)
            if refusal is not None:
                refused.append(cid)
                print(f"  refused {cid}: {refusal}")
                continue
            for path in paths:
                path.unlink()
                print(f"  pruned {path.name}")
    return 1 if stopped or refused else 0


if __name__ == "__main__":
    sys.exit(main())
