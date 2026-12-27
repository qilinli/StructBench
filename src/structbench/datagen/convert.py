"""Convert a sweep's completed runs into canonical HDF5 cases.

    structbench-datagen convert --sweep <work-root>/<name>
        [--split NAME ...] [--out DIR] [--solver ID]

A case is converted when its ``run.json`` says completed, its solver's converter
finds what it reads (for Abaqus, the export and the deck), and ``<out>/<id>.h5``
does not exist; so a re-run writes only what is new. ``--out`` defaults to
``<sweep>/canonical``. The dataset id is the sweep folder's name, the source
units and the dimension come from each case's ``provenance.json``, and the
generation date is the run's end date. A case that fails to convert is reported
with its reason and the rest carry on; it is never half-written.

A solver read directly has no export to vouch for its raw files, so its case
folder also gets ``convert_receipt.json``: the SHA-256 of each heavy raw file and
of the canonical file made from them. ``archive --prune-raw`` deletes on that
evidence only (ADR-0082).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from structbench.core import Solver, SolverRegistry
from structbench.core.exceptions import StructBenchError
from structbench.core.io import write_case
from structbench.datagen._options import StageStop, add_solver_option, sweep_solver
from structbench.datagen._wiring import default_registry
from structbench.datagen.provenance import read_provenance_dimension

RECEIPT_FILE = "convert_receipt.json"
RECEIPT_FORMAT = "structbench-convert-receipt/1"


@dataclass
class ConvertReport:
    written: list[str] = field(default_factory=list)
    skipped: int = 0
    failed: dict[str, str] = field(default_factory=dict)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ran(sweep: Path, splits: Sequence[str] | None) -> list[Path]:
    """The folders of the cases of ``splits`` that have a ``run.json``."""
    return [
        case_dir
        for case_dir in sorted(p for p in sweep.iterdir() if (p / "run.json").is_file())
        if not splits or _load(case_dir / "provenance.json").get("split") in splits
    ]


def _is_due(case_dir: Path, solver: Solver, out: Path) -> bool:
    return (
        solver.converter is not None
        and _load(case_dir / "run.json").get("status") == "completed"
        and solver.converter.is_convertible(case_dir)
        and not (out / f"{case_dir.name}.h5").exists()
    )


def to_convert(
    sweep: Path,
    solver: Solver,
    *,
    splits: Sequence[str] | None = None,
    out: Path | None = None,
) -> list[Path]:
    """The case folders that are ready to convert and have no canonical file."""
    out = out or sweep / "canonical"
    return [d for d in _ran(sweep, splits) if _is_due(d, solver, out)]


def _write_receipt(case_dir: Path, solver: Solver, canonical: Path) -> None:
    """Record which raw files ``canonical`` was made from, for a direct-read solver."""
    if solver.exporter is not None or solver.archiver is None:
        return  # an export's own manifest names what it was made from
    plan = solver.archiver.archive_artifacts(case_dir, case_dir.name)
    receipt = {
        "format": RECEIPT_FORMAT,
        "source_hashes": {
            path.name: _sha256(path) for path in plan.retained_files if path.is_file()
        },
        "canonical_h5_sha256": _sha256(canonical),
    }
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    (case_dir / RECEIPT_FILE).write_bytes(text.encode("utf-8"))


def convert_sweep(
    sweep: Path,
    solver: Solver,
    *,
    splits: Sequence[str] | None = None,
    out: Path | None = None,
    dataset_id: str | None = None,
) -> ConvertReport:
    """Convert every eligible case of ``sweep``; see the module docstring.

    ``dataset_id`` defaults to the sweep folder's name; the preflight, whose
    cases live in a sub-sweep, passes the dataset's own.
    """
    if solver.converter is None:
        raise ValueError(f"solver {solver.name!r} has no converter")
    out = out or sweep / "canonical"
    dataset_id = dataset_id or sweep.name
    report = ConvertReport()
    for case_dir in _ran(sweep, splits):
        if not _is_due(case_dir, solver, out):
            report.skipped += 1
            continue
        target = out / f"{case_dir.name}.h5"
        partial = target.with_suffix(".partial.h5")
        try:
            prov = _load(case_dir / "provenance.json")
            run = _load(case_dir / "run.json")
            case = solver.converter.convert_to_case(
                case_dir,
                source_units=prov["units"],
                dimension=read_provenance_dimension(prov),
                case_id=case_dir.name,
                dataset_id=dataset_id,
                generation_date=str(run.get("end_utc", "unknown"))[:10],
            )
            out.mkdir(parents=True, exist_ok=True)
            write_case(case, partial)
            _write_receipt(case_dir, solver, partial)
            os.replace(partial, target)
        except (
            OSError,
            KeyError,
            ValueError,
            NotImplementedError,
            StructBenchError,
        ) as exc:
            partial.unlink(missing_ok=True)
            report.failed[case_dir.name] = f"{type(exc).__name__}: {exc}"
            continue
        report.written.append(case_dir.name)
    return report


def main(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen convert", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--split", action="append")
    add_solver_option(parser)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        solver = sweep_solver(
            args, default_registry() if registry is None else registry, "convert"
        )
    except StageStop as stop:
        print(stop, file=sys.stderr)
        return stop.code
    report = convert_sweep(args.sweep, solver, splits=args.split, out=args.out)
    print(
        f"written={len(report.written)} skipped={report.skipped} "
        f"failed={len(report.failed)}"
    )
    for name, reason in sorted(report.failed.items()):
        print(f"  {name}: {reason}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
