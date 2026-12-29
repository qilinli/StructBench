"""The OpenCourant command lines, native and in a container."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import LaunchSpec

from ._files import ENGINE_HEADER, ENGINE_SUFFIX, STARTER_SUFFIX

#: ``docker:<image>`` in an executable's place runs that image's programs.
_DOCKER = "docker:"
_STARTER = "starter"
_ENGINE = "engine"
#: Both spellings the programs take for the number of threads.
_THREAD_FLAGS = ("-nt", "-nthread")
#: A name that is safe as a file and inside a container's name.
_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,37}")
#: The script's ``$0``, which marks a recorded command as this module's.
_LABEL = "opencourant"
#: Arguments: starter, engine, case id, then the options both programs get. The
#: engine deck is cut here, so a case that is never launched keeps no extra file.
_SCRIPT = f"""\
set -e
starter=$1 engine=$2 deck=$3{STARTER_SUFFIX} engine_deck=$3{ENGINE_SUFFIX}
shift 3
sed -n '/^{ENGINE_HEADER}/,$p' "$deck" > "$engine_deck"
if [ ! -s "$engine_deck" ]; then
  echo "$deck holds no engine deck ({ENGINE_HEADER})" >&2
  exit 2
fi
"$starter" -i "$deck" "$@"
exec "$engine" -i "$engine_deck" "$@"
"""
#: The programs are on the image's ``PATH``, or else in its install folder.
_CONTAINER_SCRIPT = (
    "PATH=$PATH:${OPENCOURANT_PATH:-${OPENRADIOSS_PATH:-/opt/OpenCourant}}/exec\n"
    + _SCRIPT
)


def _image(executable: str) -> str | None:
    """The image a ``docker:<image>`` executable names, or ``None`` for a native one."""
    if not executable.startswith(_DOCKER):
        return None
    return executable.removeprefix(_DOCKER)


def _engine_beside(starter: str) -> str | None:
    """The engine of the same build, or ``None`` when ``starter`` is not a starter."""
    folder, name = os.path.split(starter)
    if not name.startswith(_STARTER):
        return None
    return os.path.join(folder, _ENGINE + name.removeprefix(_STARTER))


def _container_name(case_dir: Path, case_id: str, attempt: int) -> str:
    """One name per case folder and attempt, so equal case ids do not clash."""
    folder = hashlib.sha256(str(case_dir.resolve()).encode()).hexdigest()
    return f"structbench-{case_id}-{attempt}-{folder[:8]}"


@dataclass(frozen=True)
class OpenCourantRunner:
    """Runs the starter, then the engine beside it, on one joined deck.

    An executable is a starter program or ``docker:<image>``. Any other program is
    a stand-in and gets the deck alone. ``threads`` is what both programs get
    unless the solver arguments set it.
    """

    threads: int = 1

    default_executable = _STARTER

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}{STARTER_SUFFIX}"

    def validate_case_id(self, case_id: str) -> str | None:
        if _CASE_ID.fullmatch(case_id):
            return None
        return f"case id {case_id!r} is not a safe OpenCourant job and container name"

    def validate_work_dir(self, path: Path) -> str | None:
        """Refuse what breaks a job's file names or a container's ``-v a:b``."""
        folders = "".join(path.resolve().parts[1:])
        if any(ch.isspace() or ch == ":" or not ch.isprintable() for ch in folders):
            return (
                "the path contains whitespace, a colon or a control character, "
                f"which OpenCourant job folders must not: {path.name!r}"
            )
        return None

    def resolve_executable(self, executable: str | None = None) -> str | None:
        """The native program's path, or ``docker:<image>`` when docker is found."""
        asked = executable or self.default_executable
        image = _image(asked)
        if image is not None:
            return asked if image.strip() and shutil.which("docker") else None
        found = shutil.which(asked)
        # A job runs in its own folder, where a relative path means another file.
        return None if found is None else os.path.abspath(found)

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        image = _image(executable)
        starter = executable if image is None else _STARTER
        engine = _engine_beside(starter)
        if engine is None:  # a stand-in
            deck = self.deck_filename(case_id)
            return LaunchSpec((executable, *solver_args, "-i", deck), cwd=case_dir)
        threads = (
            ()
            if any(flag in solver_args for flag in _THREAD_FLAGS)
            else ("-nt", str(self.threads))
        )
        job = (_LABEL, starter, engine, case_id, *solver_args, *threads)
        if image is None:
            return LaunchSpec(("sh", "-c", _SCRIPT, *job), cwd=case_dir)
        name = _container_name(case_dir, case_id, attempt)
        user = (
            ()
            if sys.platform == "win32"
            else ("--user", f"{os.getuid()}:{os.getgid()}")
        )
        return LaunchSpec(
            command=(
                *("docker", "run", "--rm", "--init", *user, "--name", name),
                *("-v", f"{case_dir.resolve()}:/work", "-w", "/work"),
                *(image, "sh", "-c", _CONTAINER_SCRIPT, *job),
            ),
            cwd=case_dir,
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
        """The container's removal; a native run has none, and a signal ends it.

        Without ``launched`` the container is taken to be the first attempt's.
        """
        spec = launched or self.build_run_command(executable, case_dir, case_id)
        return tuple(LaunchSpec(c, cwd=case_dir) for c in spec.cleanup_commands)

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        if not command:
            return False
        program = Path(command[0]).name
        if program == "sh" and list(command[3:4]) == [_LABEL]:
            program = Path("".join(command[4:5])).name
        return program != "docker" and not program.startswith(_STARTER)
