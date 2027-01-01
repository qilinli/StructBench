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
from structbench.solver.ports import RunOutcome

from ._files import ENGINE_HEADER, ENGINE_SUFFIX, STARTER_SUFFIX
from .evidence_reader import OpenCourantRunEvidenceReader

#: ``docker:<image>`` in an executable's place runs that image's programs.
_DOCKER = "docker:"
_STARTER = "starter"
_ENGINE = "engine"
#: A starter as its builds are named: ``starter``, ``starter_linux64_gf_sp``,
#: ``starter_win64.exe``. A script such as ``starter_fake.sh`` is a stand-in.
_STARTER_NAME = re.compile(r"starter(_\w+)?(\.exe)?", re.ASCII | re.IGNORECASE)
_DOCKER_NAME = re.compile(r"docker(\.exe)?", re.IGNORECASE)
#: The option for the number of threads, its value being the next argument. The
#: starter refuses ``-nt=<n>`` as an unknown one.
_THREAD_FLAG = re.compile(r"--?(nt|nthread)", re.IGNORECASE)
#: An OCI image reference: ``[registry[:port]/]repository[:tag][@digest]``.
_HOST_PART = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_PATH_PART = r"[a-z0-9]+(?:(?:\.|__?|-+)[a-z0-9]+)*"
_IMAGE = re.compile(
    rf"(?:{_HOST_PART}(?:\.{_HOST_PART})*(?::[0-9]+)?/)?"
    rf"{_PATH_PART}(?:/{_PATH_PART})*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?"
    r"(?:@(?:sha256:[0-9a-f]{64}|sha512:[0-9a-f]{128}))?"
)
#: A name that is safe as a file and inside a container's name.
_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,37}")
#: The script's ``$0``, which marks a recorded command as this module's.
_LABEL = "opencourant"
#: Arguments: starter, engine, case id, then the options both programs get. The
#: engine deck is cut here, so a case that is never launched keeps no extra file.
#: The headers are counted first, so a refused deck leaves no engine deck behind.
_SCRIPT = f"""\
set -e
starter=$1 engine=$2 deck=$3{STARTER_SUFFIX} engine_deck=$3{ENGINE_SUFFIX}
shift 3
headers=$(grep -c '^{ENGINE_HEADER}' "./$deck") || true
if [ "$headers" != 1 ]; then
  echo "$deck holds no engine deck or more than one ({ENGINE_HEADER})" >&2
  exit 2
fi
sed -n '/^{ENGINE_HEADER}/,$p' "./$deck" > "$engine_deck" || {{
  rm -f "./$engine_deck"
  exit 2
}}
"$starter" -i "$deck" "$@"
exec "$engine" -i "$engine_deck" "$@"
"""
#: The programs are on the image's ``PATH``, or else in its install folder.
_CONTAINER_SCRIPT = (
    "PATH=$PATH:${OPENCOURANT_PATH:-${OPENRADIOSS_PATH:-/opt/OpenCourant}}/exec\n"
    + _SCRIPT
)


def _image(executable: str) -> str | None:
    """The image a ``docker:<image>`` executable names, or ``None`` for a native one.

    Raises ``ValueError`` for anything but an image reference, which ``docker run``
    could read as one of its own options.
    """
    if not executable.startswith(_DOCKER):
        return None
    image = executable.removeprefix(_DOCKER)
    if not _IMAGE.fullmatch(image):
        raise ValueError(f"{image!r} is not a container image reference")
    return image


def _engine_beside(starter: str) -> str | None:
    """The engine of the same build, or ``None`` when ``starter`` is not a starter."""
    folder, name = os.path.split(starter)
    if not _STARTER_NAME.fullmatch(name):
        return None
    return os.path.join(folder, _ENGINE + name[len(_STARTER) :])


def _container_name(case_dir: Path, case_id: str, attempt: int) -> str:
    """One name per case folder and attempt, so equal case ids do not clash."""
    folder = hashlib.sha256(str(case_dir.resolve()).encode()).hexdigest()
    return f"structbench-{case_id}-{attempt}-{folder[:8]}"


@dataclass(frozen=True)
class OpenCourantJobRunner:
    """Runs the starter, then the engine beside it, on one joined deck.

    An executable is a starter program or ``docker:<image>``. Any other program is
    a stand-in and gets the deck alone. ``threads`` is what both programs get
    unless the solver arguments set it.
    """

    threads: int = 1

    default_executable = _STARTER

    def __post_init__(self) -> None:
        threads = self.threads
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError(f"threads must be a whole number from 1, not {threads!r}")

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
        """The native program's path, or ``docker:<image>`` when docker is found.

        A starter counts as found only with the engine of its build beside it.
        """
        asked = executable or self.default_executable
        try:
            image = _image(asked)
        except ValueError:
            return None
        if image is not None:
            return asked if shutil.which("docker") else None
        found = shutil.which(asked)
        if found is None:
            return None
        # A job runs in its own folder, where a relative path means another file.
        program = os.path.abspath(found)
        engine = _engine_beside(program)
        return program if engine is None or shutil.which(engine) else None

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
            if any(_THREAD_FLAG.fullmatch(arg) for arg in solver_args)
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
        """``docker stop`` for a container; a native run has none, a signal ends it.

        Without ``launched`` the container is taken to be the first attempt's.
        """
        spec = launched or self.build_run_command(executable, case_dir, case_id)
        return tuple(
            LaunchSpec(("docker", "stop", name), cwd=case_dir)
            for *_, name in spec.cleanup_commands
        )

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        if not command:
            return False
        program = Path(command[0]).name
        if (
            program == "sh"
            and len(command) >= 5
            and (command[1], command[3]) == ("-c", _LABEL)
        ):
            program = Path(command[4]).name
        return not (_DOCKER_NAME.fullmatch(program) or _STARTER_NAME.fullmatch(program))

    def classify_completion(self, case_dir: Path, case_id: str) -> RunOutcome:
        evidence = OpenCourantRunEvidenceReader().read_run_evidence(
            case_dir, source_units="g-mm-ms", include_ledger=False
        )
        records = evidence.termination or ()
        if any(record.status == "error" for record in records):
            return "failed"
        if records and all(record.status == "normal" for record in records):
            return "completed"
        return "incomplete"
