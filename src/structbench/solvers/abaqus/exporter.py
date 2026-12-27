"""The ODB export, a script run under Abaqus's own Python."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AbaqusResultExporter:
    """Runs ``abaqus python odb_export.py --sweep ...`` (ADR-0069)."""

    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool:
        return (case_dir / f"{case_id or case_dir.name}.npz").is_file()

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int:
        """Export ``sweep`` (or ``cases`` of it); the exporter's return code.

        3 (stopped by the environment) when ``executable`` is not on the path.
        ``exporter_args`` replaces ``python <exporter>`` on the command line.
        """
        exe = shutil.which(executable)
        if exe is None:
            _LOG.error("abaqus executable %r not found", executable)
            return 3
        selection = ["--sweep", str(sweep), *(["--cases", *cases] if cases else [])]
        if exporter_args is not None:
            return subprocess.run([exe, *exporter_args, *selection]).returncode
        # Looked up here, not at module level: ``resources.files`` imports the
        # package it names, and importing a solver must not load ``datagen``.
        exporter = resources.files("structbench.datagen.abaqus") / "odb_export.py"
        # The run stays inside the block: from a zipped install the path is a
        # temporary file that goes when the block ends.
        with resources.as_file(exporter) as script:
            return subprocess.run([exe, "python", str(script), *selection]).returncode
