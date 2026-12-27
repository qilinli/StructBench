"""The CalculiX command lines, native and in a container."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import LaunchSpec

#: ``docker:<image>`` in an executable's place runs that image's ``ccx``.
_DOCKER = "docker:"
_THREAD_POOLS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
#: A name that is safe as a file and inside a container's name.
_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,37}")
_VERSION = re.compile(r"\bVersion\s+(\d[A-Za-z0-9_.+-]*)")
#: ``ccx`` as it is installed: ``ccx``, ``ccx_2.24``, ``ccx-static``, ``ccx.exe``.
_SOLVER_NAME = re.compile(r"(ccx(?![a-z])|docker(\.exe)?$)", re.IGNORECASE)
_PROBE_TIMEOUT_S = 60.0


def _image(executable: str) -> str | None:
    """The image a ``docker:<image>`` executable names, or ``None`` for a native one."""
    if not executable.startswith(_DOCKER):
        return None
    return executable.removeprefix(_DOCKER)


def _container_name(case_dir: Path, case_id: str) -> str:
    """One name per case folder, so equal case ids of two sweeps do not clash."""
    folder = hashlib.sha256(str(case_dir.resolve()).encode()).hexdigest()
    return f"structbench-{case_id}-{folder[:8]}"


@dataclass(frozen=True)
class CalculiXRunner:
    """Builds ``ccx -i <id>``, or the same inside a ``docker:<image>`` container.

    ``threads`` is what every thread pool the solver may use is held to.
    """

    threads: int = 1

    default_executable = "ccx"

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}.inp"

    def validate_case_id(self, case_id: str) -> str | None:
        if _CASE_ID.fullmatch(case_id):
            return None
        return f"case id {case_id!r} is not a safe CalculiX job and container name"

    def validate_work_dir(self, path: Path) -> str | None:
        """Refuse what breaks a job's file names or a container's ``-v a:b``."""
        folders = "".join(path.resolve().parts[1:])
        if any(ch.isspace() or ch == ":" or not ch.isprintable() for ch in folders):
            return (
                "the path contains whitespace, a colon or a control character, "
                f"which CalculiX job folders must not: {path.name!r}"
            )
        return None

    def resolve_executable(self, executable: str | None = None) -> str | None:
        """The native program's path, or ``docker:<image>`` when docker is found."""
        asked = executable or self.default_executable
        image = _image(asked)
        if image is not None:
            return asked if image and shutil.which("docker") else None
        found = shutil.which(asked)
        # A job runs in its own folder, where a relative path means another file.
        return None if found is None else os.path.abspath(found)

    def probe_version(self, executable: str) -> str | None:
        """The release ``ccx -v`` states, or ``None`` when it states none."""
        image = _image(executable)
        command = (
            [executable, "-v"]
            if image is None
            else ["docker", "run", "--rm", image, "ccx", "-v"]
        )
        try:
            # The exit code says nothing: 2.24 prints its version and returns 201.
            said = subprocess.run(
                command,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=_PROBE_TIMEOUT_S,
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
        found = _VERSION.search(said)
        return found[1] if found else None

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        env = tuple((name, str(self.threads)) for name in _THREAD_POOLS)
        job = (*solver_args, "-i", case_id)
        image = _image(executable)
        if image is None:
            return LaunchSpec(command=(executable, *job), cwd=case_dir, env=env)
        name = _container_name(case_dir, case_id)
        user = (
            ()
            if sys.platform == "win32"
            else ("--user", f"{os.getuid()}:{os.getgid()}")
        )
        return LaunchSpec(
            command=(
                *("docker", "run", "--rm", "--init", *user, "--name", name),
                # Without a value, docker hands on the one in its own environment.
                *(word for pool in _THREAD_POOLS for word in ("--env", pool)),
                *("-v", f"{case_dir.resolve()}:/work", "-w", "/work"),
                *(image, "ccx", *job),
            ),
            cwd=case_dir,
            env=env,
            cleanup_commands=(("docker", "rm", "-f", name),),
        )

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]:
        if _image(executable) is None:
            return ()  # ``ccx`` has no command for it; a signal ends it
        name = _container_name(case_dir, case_id)
        return (LaunchSpec(command=("docker", "stop", name), cwd=case_dir),)

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        return bool(command) and not _SOLVER_NAME.match(Path(command[0]).name)
