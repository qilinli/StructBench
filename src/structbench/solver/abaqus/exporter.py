"""ResultExporter: runs the existing ``odb_export.py`` script under Abaqus's Python."""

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
        exe = shutil.which(executable)
        if exe is None:
            _LOG.error("abaqus executable %r not found", executable)
            return 3
        selection = ["--sweep", str(sweep), *(["--cases", *cases] if cases else [])]
        if exporter_args is not None:
            return subprocess.run([exe, *exporter_args, *selection]).returncode
        exporter = resources.files("structbench.datagen.abaqus") / "odb_export.py"
        with resources.as_file(exporter) as script:
            return subprocess.run([exe, "python", str(script), *selection]).returncode
