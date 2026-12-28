#!/usr/bin/env python3
"""Wait for orphaned CalculiX docker jobs, keep stdout, then score.

The production launchers can die while the container keeps running. This
watcher snapshots `docker logs` so evidence survives `--rm`, then scores.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import ccx_suite as s

ROOT = s.ROOT
IMAGE = "structbench-ccx:2.24-arm64"

JOBS = {
    "A1-4_2d_32x128_pen": "elastic",
    "C2-1_copper_12x96_dt_half": "plastic",
    "C2-2_copper_24x192": "plastic",
    "C3_copper_3d2deg_12x96x1": "plastic",
    "C3-2_copper_3d2deg_24x192x1": "plastic",
}


def docker_ps() -> list[dict[str, str]]:
    out = subprocess.check_output(
        ["docker", "ps", "--filter", f"ancestor={IMAGE}", "--format", "{{.ID}} {{.Names}}"],
        text=True,
    )
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        cid, name = line.split(None, 1)
        insp = subprocess.check_output(
            ["docker", "inspect", "-f", "{{range .Mounts}}{{.Source}}{{end}}", cid],
            text=True,
        ).strip()
        rows.append({"id": cid, "name": name, "mount": insp})
    return rows


def snapshot_logs(cid: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        subprocess.run(["docker", "logs", cid], stdout=f, stderr=subprocess.STDOUT, check=False)


def collect_outputs(run_dir: Path, job: str = "job") -> None:
    logs = run_dir / "logs"
    fields = run_dir / "fields"
    logs.mkdir(exist_ok=True)
    fields.mkdir(exist_ok=True)
    for ext in (".dat", ".frd", ".sta", ".cvg", ".12d"):
        src = run_dir / f"{job}{ext}"
        if src.exists() and src.stat().st_size > 0:
            dest_dir = fields if ext == ".frd" else logs
            shutil.copy2(src, dest_dir / src.name)
    stdout_root = run_dir / f"{job}.stdout"
    if stdout_root.exists() and stdout_root.stat().st_size > 0:
        shutil.copy2(stdout_root, logs / "job.stdout")
    for extra in run_dir.glob(f"{job}*"):
        if extra.suffix == ".nam" or extra.name.endswith("_WarnElementMassScaled.nam"):
            shutil.copy2(extra, logs / extra.name)


def already_scored(run_dir: Path) -> bool:
    summary = run_dir / "summary.json"
    stdout = run_dir / "logs" / "job.stdout"
    if not summary.exists() or not stdout.exists():
        return False
    text = stdout.read_text(errors="replace")
    return "Job finished" in text


def score_run(run_id: str, kind: str) -> dict:
    run_dir = ROOT / run_id
    collect_outputs(run_dir)
    deck_meta = json.loads((run_dir / "input" / "meta.json").read_text())
    meta_run = json.loads((run_dir / "input" / "meta_run.json").read_text())
    if kind == "elastic":
        dim = "2d" if meta_run["dim_formulation"] == "2d_axi" else "3d"
        s.build_history_csv(run_dir, deck_meta, dim)
        summary, row = s.score_gate1(run_dir, meta_run)
    else:
        summary, row = s.score_gate2(run_dir, meta_run, deck_meta)
    (run_dir / "logs" / "wait_and_score.json").write_text(
        json.dumps({"kind": kind, "gate1": summary.get("gate1_pass"),
                    "gate2": summary.get("gate2_pass"),
                    "failed": summary.get("failed_checks"),
                    "error": summary.get("error")}, indent=2, default=str) + "\n"
    )
    return summary


def parent_alive(run_id: str) -> bool:
    try:
        out = subprocess.check_output(["ps", "aux"], text=True)
    except Exception:
        return False
    needle = f"run_one.py {run_id.split('_')[0]}"
    # A1-4 launcher uses spec A1-4, B2-5 uses B2-5, etc.
    spec = {
        "A1-4_2d_32x128_pen": "A1-4",
        "B2-5_3d2deg_16x64x1_pen": "B2-5",
        "C2-1_copper_12x96_dt_half": "C2-1",
        "C2-2_copper_24x192": "C2-2",
        "C3_copper_3d2deg_12x96x1": "C3",
    }[run_id]
    return f"run_one.py {spec}" in out


def main() -> None:
    pending = dict(JOBS)
    log_path = ROOT / "logs_launch" / "wait_and_score.log"
    log_path.parent.mkdir(exist_ok=True)

    def log(msg: str) -> None:
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with log_path.open("a") as f:
            f.write(line + "\n")

    log(f"watching {sorted(pending)}")
    idle_rounds = 0
    while pending:
        containers = docker_ps()
        by_mount = {c["mount"]: c for c in containers}
        finished_now = []
        for run_id, kind in list(pending.items()):
            run_dir = ROOT / run_id
            mount = str(run_dir)
            if already_scored(run_dir) and not parent_alive(run_id):
                log(f"{run_id} already scored")
                finished_now.append(run_id)
                continue
            c = by_mount.get(mount)
            if c:
                snapshot_logs(c["id"], run_dir / "logs" / "job.stdout")
                text = (run_dir / "logs" / "job.stdout").read_text(errors="replace")
                idx = text.rfind("actual total time=")
                tstamp = text[idx:idx + 32].replace("\n", " ") if idx >= 0 else "no-time"
                log(f"{run_id} running {tstamp} bytes={len(text)}")
                continue
            # container gone
            stdout = run_dir / "logs" / "job.stdout"
            text = stdout.read_text(errors="replace") if stdout.exists() else ""
            root_stdout = run_dir / "job.stdout"
            if (not text or "Job finished" not in text) and root_stdout.exists():
                text = root_stdout.read_text(errors="replace")
            if parent_alive(run_id):
                log(f"{run_id} container gone; parent still scoring")
                continue
            if already_scored(run_dir):
                log(f"{run_id} scored by parent")
                finished_now.append(run_id)
                continue
            collect_outputs(run_dir)
            t_end_req = 0.80 if kind == "elastic" else 0.40
            if not s.job_completed(run_dir, text, t_end_req) and "*ERROR" not in text:
                dat = run_dir / "job.dat"
                t_last = s.dat_last_time(run_dir)
                log(f"{run_id} container gone incomplete t_last={t_last} dat={dat.exists()}")
                if dat.exists() and dat.stat().st_size > 0 and t_last is not None and t_last >= 0.995 * t_end_req:
                    log(f"{run_id} dat reached t_end; scoring with recovered completion")
                elif dat.exists() and dat.stat().st_size > 0:
                    log(f"{run_id} scoring incomplete run")
                else:
                    log(f"{run_id} container gone and no outputs yet")
                    continue
            try:
                summary = score_run(run_id, kind)
                log(f"{run_id} scored gate1={summary.get('gate1_pass')} gate2={summary.get('gate2_pass')} err={summary.get('error')}")
                finished_now.append(run_id)
            except Exception as exc:
                log(f"{run_id} score failed: {exc!r}")
        for run_id in finished_now:
            pending.pop(run_id, None)
        if pending:
            time.sleep(20)
        idle_rounds += 1
        if idle_rounds > 20000:
            log("watcher timeout")
            break
    log("watcher done")


if __name__ == "__main__":
    main()
