"""Live Mission Control Dashboard for Queens Kiss RL training (local & SZTU Slurm cluster).

Zero third-party dependencies (Python 3.10+ stdlib only): runs directly on Windows OR on the
SZTU Slurm login node. In SSH mode it polls the cluster over Windows OpenSSH in a single
lightweight round-trip (squeue + hist.json + checkpoint summaries + logs + media).

Usage:
    python rl/qk_dashboard.py                                # local outputs/rl (auto-detects squeue on Linux)
    python rl/qk_dashboard.py --ssh sztu-gpu                 # live remote polling of SZTU cluster from Windows
    python rl/qk_dashboard.py --port 8090 --no-browser       # headless / login-node mode
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

RL_DIR = Path(__file__).resolve().parent
REPO_DIR = RL_DIR.parent
DEFAULT_OUT_DIR = REPO_DIR / "outputs" / "rl"
DEFAULT_REMOTE_ROOT = "/data/keckmarius/queens_kiss"
DEFAULT_SSH_HOST = "sztu-gpu"
UI_HTML_PATH = RL_DIR / "qk_dashboard_ui.html"

WINDOWS_OPENSSH = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
RUN_FAMILY_ORDER = {"qk_bc": 0, "qk_sac": 1, "qk_residual": 2}
STEP_EVAL_RE = re.compile(r"^step_(\d+)_eval\.json$")
ALLOWED_MEDIA_EXTS = {".gif", ".png", ".jpg", ".jpeg", ".webp"}
# Log lines worth a look: real errors, non-zero unstable/dropped counts and warnings. Progress lines
# such as "0 unstable dropped" (collect) or "| dropped 0 |" (training evals) do not match.
LOG_PROBLEM_RE = re.compile(
    r"error|traceback|exception|\boom\b|out of memory|killed|cancelled|\bfail(ed|ure)?\b|warn"
    r"|dropped unstable|\b[1-9]\d* unstable|dropped [1-9]",
    re.I,
)


# -------------------------------------------------------------------------------------- helpers
def _sanitize(obj: Any) -> Any:
    """Replace NaN/Inf floats with None recursively for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    return obj


def _read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> int | None:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _find_ssh_binary() -> str:
    env_ssh = os.environ.get("SSH")
    if env_ssh and Path(env_ssh).exists():
        return env_ssh
    if os.name == "nt" and WINDOWS_OPENSSH.exists():
        return str(WINDOWS_OPENSSH)
    return shutil.which("ssh") or "ssh"


def _ssh_base_cmd(host: str, timeout: int = 8) -> list[str]:
    return [
        _find_ssh_binary(),
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={timeout}",
        "-o", "StrictHostKeyChecking=accept-new",
        host,
    ]


def _method_from_family(family: str, args_mode: str | None = None) -> str:
    if args_mode in ("bc", "sac", "residual"):
        return args_mode
    low = family.lower()
    if "residual" in low or "res" in low:
        return "residual"
    if "sac" in low:
        return "sac"
    if "bc" in low:
        return "bc"
    return "other"


def _parse_ckpt_eval_summary(path: Path) -> dict | None:
    data = _read_json(path)
    if not isinstance(data, dict):
        return None
    summary = data.get("summary")
    if isinstance(summary, dict):
        return _sanitize(summary)
    return None


def _compute_run_health(
    method: str,
    steps: list[int],
    succ: list[float | None],
    c_loss: list[float | None],
    discarded: int,
    target_steps: int | None,
    has_final_policy: bool,
    updated_age_s: float | None,
    active_job: bool,
) -> dict[str, Any]:
    """Classify run state and detect policy collapse / physics instability."""
    alerts: list[dict[str, str]] = []
    valid_succ = [(s, v) for s, v in zip(steps, succ) if v is not None]
    latest_step = steps[-1] if steps else 0
    latest_succ = valid_succ[-1][1] if valid_succ else None
    peak_step, peak_succ = max(valid_succ, key=lambda x: x[1]) if valid_succ else (None, None)

    if method != "bc" and peak_succ is not None and latest_succ is not None:
        drop = peak_succ - latest_succ
        if peak_succ >= 0.25 and drop >= 0.20:
            alerts.append({
                "level": "danger",
                "code": "collapse",
                "message": f"Policy-Drop: {latest_succ:.0%} aktuell vs. {peak_succ:.0%} Peak (Step {peak_step:,})",
            })
        elif peak_succ >= 0.25 and drop >= 0.12:
            alerts.append({
                "level": "warn",
                "code": "dip",
                "message": f"Rueckgang: -{drop:.0%} vom Peak ({peak_succ:.0%})",
            })

    if discarded >= 15:
        alerts.append({
            "level": "warn",
            "code": "physics",
            "message": f"{discarded} instabile Episoden verworfen",
        })

    valid_closs = [v for v in c_loss if v is not None]
    if valid_closs and valid_closs[-1] > 5.0:
        alerts.append({
            "level": "warn",
            "code": "critic_loss",
            "message": f"Hoher Critic-Loss ({valid_closs[-1]:.2f})",
        })

    if active_job:
        status = "running"
        if updated_age_s is not None and updated_age_s > 1800:
            alerts.append({
                "level": "warn",
                "code": "stale",
                "message": f"Keine neuen Eval-Daten seit {int(updated_age_s // 60)} min",
            })
    elif has_final_policy and (method == "bc" or not target_steps or latest_step >= target_steps):
        status = "completed"
    elif steps:
        status = "stopped"
    else:
        status = "initializing"

    severity = "ok"
    if any(a["level"] == "danger" for a in alerts):
        severity = "danger"
    elif any(a["level"] == "warn" for a in alerts):
        severity = "warn"

    return {
        "status": status,
        "severity": severity,
        "alerts": alerts,
        "peak_step": peak_step,
        "peak_succ": peak_succ,
        "latest_step": latest_step,
        "latest_succ": latest_succ,
    }


def _collect_run_dir(family: str, seed_name: str, run_dir: Path, now: float, active_names: set[str]) -> dict[str, Any] | None:
    args_data = _read_json(run_dir / "args.json")
    hist_data = _read_json(run_dir / "hist.json")
    bc_hist_data = _read_json(run_dir / "bc_hist.json")
    bc_eval_data = _read_json(run_dir / "bc_eval.json")
    if args_data is None and hist_data is None and bc_hist_data is None:
        return None

    args_dict = args_data if isinstance(args_data, dict) else {}
    hist_dict = _sanitize(hist_data) if isinstance(hist_data, dict) else {}
    bc_hist_dict = _sanitize(bc_hist_data) if isinstance(bc_hist_data, dict) else None
    method = _method_from_family(family, args_dict.get("mode"))

    steps = [_safe_int(x) or 0 for x in (hist_dict.get("steps") or [])]
    succ = [_safe_float(x) for x in (hist_dict.get("succ") or [])]
    ret = [_safe_float(x) for x in (hist_dict.get("ret") or [])]
    phase1 = [_safe_float(x) for x in (hist_dict.get("phase1") or [])]
    train_succ = [_safe_float(x) for x in (hist_dict.get("train_succ") or [])]
    c_loss = [_safe_float(x) for x in (hist_dict.get("c_loss") or [])]
    alpha = [_safe_float(x) for x in (hist_dict.get("alpha") or [])]
    q_vals = [_safe_float(x) for x in (hist_dict.get("q") or [])]
    minutes = [_safe_float(x) for x in (hist_dict.get("minutes") or [])]
    bc_weight = [_safe_float(x) for x in (hist_dict.get("bc_weight") or [])]
    bc_loss = [_safe_float(x) for x in (hist_dict.get("bc_loss") or [])]
    discarded = _safe_int(hist_dict.get("discarded")) or 0

    target_steps = _safe_int(args_dict.get("bc_steps" if method == "bc" else "steps"))
    actor_delay = _safe_int(args_dict.get("actor_delay"))
    utd = _safe_int(args_dict.get("utd")) or 1
    actor_release = (actor_delay // utd) if (actor_delay is not None and utd > 0) else None

    # Checkpoints & eval breakdown
    ckpt_dir = run_dir / "ckpt"
    ckpt_steps: list[int] = []
    if ckpt_dir.is_dir():
        for entry in ckpt_dir.iterdir():
            m = STEP_EVAL_RE.match(entry.name)
            if m:
                ckpt_steps.append(int(m.group(1)))
    ckpt_steps.sort()

    latest_eval_summary = None
    best_eval_summary = None
    if method == "bc" and isinstance(bc_eval_data, dict) and isinstance(bc_eval_data.get("summary"), dict):
        latest_eval_summary = _sanitize(bc_eval_data["summary"])
        best_eval_summary = latest_eval_summary
    elif ckpt_steps:
        latest_eval_summary = _parse_ckpt_eval_summary(ckpt_dir / f"step_{ckpt_steps[-1]:06d}_eval.json")

    mtimes = []
    for cand in (run_dir / "hist.json", run_dir / "bc_hist.json", run_dir / "args.json", run_dir / "policy.pt"):
        try:
            if cand.exists():
                mtimes.append(cand.stat().st_mtime)
        except OSError:
            pass
    updated_ts = max(mtimes) if mtimes else None
    updated_age_s = max(0.0, now - updated_ts) if updated_ts is not None else None

    seed_num = _safe_int(seed_name.replace("seed", ""))
    active_job = False
    if family in active_names:
        active_job = True
    elif seed_num is not None and f"{family}_{seed_num}" in active_names:
        active_job = True

    has_final_policy = (run_dir / "policy.pt").is_file()
    # Job names need not match the run dir (qk_r_real): an unfinished run with a fresh history is running
    if active_names and not has_final_policy and updated_age_s is not None and updated_age_s < 600:
        active_job = True
    health = _compute_run_health(
        method=method,
        steps=steps,
        succ=succ,
        c_loss=c_loss,
        discarded=discarded,
        target_steps=target_steps,
        has_final_policy=has_final_policy,
        updated_age_s=updated_age_s,
        active_job=active_job,
    )

    if best_eval_summary is None and health["peak_step"] is not None and health["peak_step"] in ckpt_steps:
        best_eval_summary = _parse_ckpt_eval_summary(ckpt_dir / f"step_{health['peak_step']:06d}_eval.json")

    # ETA estimate
    eta_minutes = None
    if method != "bc" and target_steps and steps and minutes and steps[-1] > 0 and steps[-1] < target_steps:
        last_min = minutes[-1]
        if last_min is not None and last_min > 0:
            rate = steps[-1] / last_min
            if rate > 0:
                eta_minutes = round((target_steps - steps[-1]) / rate, 1)

    return {
        "id": f"{family}/{seed_name}",
        "family": family,
        "seed": seed_name,
        "seed_num": seed_num,
        "method": method,
        "target_steps": target_steps,
        "actor_release": actor_release,
        "has_final_policy": has_final_policy,
        "updated_ts": updated_ts,
        "updated_age_s": round(updated_age_s, 1) if updated_age_s is not None else None,
        "eta_minutes": eta_minutes,
        "discarded": discarded,
        "args": args_dict,
        "health": health,
        "ckpt_steps": ckpt_steps,
        "latest_eval": latest_eval_summary,
        "best_eval": best_eval_summary,
        "series": {
            "steps": steps,
            "succ": succ,
            "ret": ret,
            "phase1": phase1,
            "train_succ": train_succ,
            "c_loss": c_loss,
            "alpha": alpha,
            "q": q_vals,
            "minutes": minutes,
            "bc_weight": bc_weight,
            "bc_loss": bc_loss,
        },
        "bc_hist": bc_hist_dict,
    }


def _collect_squeue() -> tuple[list[dict[str, str]], bool]:
    if shutil.which("squeue") is None:
        return [], False
    user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
    cmd = ["squeue", "-h", "-o", "%i|%j|%T|%M|%l|%R|%P"]
    if user:
        cmd[1:1] = ["-u", user]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if res.returncode != 0:
            return [], True
    except (OSError, subprocess.SubprocessError):
        return [], True

    jobs: list[dict[str, str]] = []
    for line in res.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 7:
            continue
        jobs.append({
            "id": parts[0].strip(),
            "name": parts[1].strip(),
            "state": parts[2].strip(),
            "elapsed": parts[3].strip(),
            "limit": parts[4].strip(),
            "reason": parts[5].strip(),
            "partition": parts[6].strip(),
        })
    return jobs, True


def _collect_logs_index(logs_dirs: list[Path], limit: int = 40) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for d in logs_dirs:
        if not d.is_dir():
            continue
        for entry in d.iterdir():
            if not entry.is_file() or entry.suffix not in (".log", ".err"):
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            # Prefer newer or primary logs_dir entry if duplicate name
            if entry.name in seen:
                continue
            last_eval = ""
            gpu_line = ""
            try:
                with entry.open("rb") as f:
                    head = f.read(1024).decode("utf-8", errors="replace")
                    for hl in head.splitlines():
                        if "NVIDIA" in hl or "MiB" in hl or "CUDA_VISIBLE_DEVICES" in hl:
                            gpu_line = hl.strip()
                            break
                    f.seek(max(0, st.st_size - 8192))
                    tail = f.read().decode("utf-8", errors="replace")
                    for tl in reversed(tail.splitlines()):
                        if "eval success" in tl or "Vision-BC seed" in tl or "done in" in tl:
                            last_eval = tl.strip()
                            break
            except OSError:
                pass
            seen[entry.name] = {
                "name": entry.name,
                "dir": str(d),
                "size": st.st_size,
                "mtime": st.st_mtime,
                "last_eval": last_eval,
                "gpu": gpu_line,
            }
    items = sorted(seen.values(), key=lambda x: x["mtime"], reverse=True)
    return items[:limit]


def _collect_media_index(out_dir: Path) -> list[dict[str, Any]]:
    media: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return media
    for entry in sorted(out_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in ALLOWED_MEDIA_EXTS and entry.name.startswith("qk_"):
            try:
                st = entry.stat()
                media.append({
                    "path": entry.name,
                    "name": entry.name,
                    "kind": "gif" if entry.suffix.lower() == ".gif" else "image",
                    "size": st.st_size,
                    "mtime": st.st_mtime,
                })
            except OSError:
                pass
    # Include BC curves inside qk_bc/seed*/bc_curve.png
    bc_root = out_dir / "qk_bc"
    if bc_root.is_dir():
        for seed_dir in sorted(bc_root.iterdir()):
            curve = seed_dir / "bc_curve.png"
            if curve.is_file():
                try:
                    st = curve.stat()
                    rel = f"qk_bc/{seed_dir.name}/bc_curve.png"
                    media.append({
                        "path": rel,
                        "name": f"BC Curve ({seed_dir.name})",
                        "kind": "image",
                        "size": st.st_size,
                        "mtime": st.st_mtime,
                    })
                except OSError:
                    pass
    return media


def collect_local_snapshot(out_dir: Path, logs_dir: Path | None = None) -> dict[str, Any]:
    """Scan local outputs/rl, logs, media, and Slurm queue (when available)."""
    now = time.time()
    jobs, has_slurm = _collect_squeue()
    active_names: set[str] = set()
    for j in jobs:
        if j["state"].upper() in ("RUNNING", "COMPLETING", "CONFIGURING"):
            active_names.add(j["name"])
            if "_" in j["id"]:
                _, arr_idx = j["id"].rsplit("_", 1)
                active_names.add(f"{j['name']}_{arr_idx}")

    runs: list[dict[str, Any]] = []
    if out_dir.is_dir():
        families = sorted(
            [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("qk_")],
            key=lambda p: (RUN_FAMILY_ORDER.get(p.name, 99), p.name),
        )
        for fam in families:
            seed_dirs = sorted([p for p in fam.iterdir() if p.is_dir() and p.name.startswith("seed")])
            if seed_dirs:
                for sd in seed_dirs:
                    rec = _collect_run_dir(fam.name, sd.name, sd, now, active_names)
                    if rec is not None:
                        runs.append(rec)
            else:
                rec = _collect_run_dir(fam.name, "main", fam, now, active_names)
                if rec is not None:
                    runs.append(rec)

    log_dirs: list[Path] = []
    if logs_dir is not None:
        log_dirs.append(logs_dir)
    cluster_logs = Path(DEFAULT_REMOTE_ROOT) / "logs"
    if cluster_logs.is_dir() and cluster_logs not in log_dirs:
        log_dirs.append(cluster_logs)
    if out_dir not in log_dirs:
        log_dirs.append(out_dir)

    logs = _collect_logs_index(log_dirs)
    media = _collect_media_index(out_dir)

    return _sanitize({
        "timestamp": now,
        "source": "local",
        "out_dir": str(out_dir),
        "has_slurm": has_slurm,
        "jobs": jobs,
        "runs": runs,
        "logs": logs,
        "media": media,
    })


def read_local_log(
    name: str,
    logs_dirs: list[Path],
    lines: int = 250,
    log_filter: str = "all",
) -> dict[str, Any]:
    """Read tail of a single log file (basename only; blocks path traversal)."""
    if not name or Path(name).name != name or ".." in name:
        raise ValueError("Invalid log filename")
    target: Path | None = None
    for d in logs_dirs:
        cand = d / name
        if cand.is_file():
            target = cand
            break
    if target is None:
        raise FileNotFoundError(f"Log not found: {name}")

    max_bytes = 256 * 1024
    st = target.stat()
    with target.open("rb") as f:
        if st.st_size > max_bytes:
            f.seek(st.st_size - max_bytes)
            f.readline()  # discard partial line
        raw = f.read().decode("utf-8", errors="replace")

    all_lines = raw.splitlines()
    if log_filter == "eval":
        filtered = [ln for ln in all_lines if ("eval success" in ln or "Vision-BC" in ln or "done in" in ln or "best checkpoint" in ln)]
    elif log_filter == "error":
        filtered = [ln for ln in all_lines if LOG_PROBLEM_RE.search(ln)]
    else:
        filtered = all_lines

    tail = filtered[-max(10, min(lines, 2000)):]
    return {
        "name": name,
        "size": st.st_size,
        "mtime": st.st_mtime,
        "total_matched": len(filtered),
        "lines": tail,
    }


def read_local_eval_detail(out_dir: Path, run_id: str, step: int | None) -> dict[str, Any]:
    """Load detailed per-episode eval JSON for a given run & checkpoint step."""
    parts = [p for p in run_id.split("/") if p]
    if len(parts) != 2 or any(".." in p or "/" in p or "\\" in p for p in parts):
        raise ValueError("Invalid run id")
    fam, seed = parts
    run_dir = (out_dir / fam / seed) if seed != "main" else (out_dir / fam)
    if not run_dir.resolve().is_relative_to(out_dir.resolve()):
        raise ValueError("Run outside out_dir")

    if step is None:
        cand = run_dir / "bc_eval.json"
    else:
        cand = run_dir / "ckpt" / f"step_{step:06d}_eval.json"
        if not cand.is_file() and step == 0 and (run_dir / "bc_eval.json").is_file():
            cand = run_dir / "bc_eval.json"

    data = _read_json(cand)
    if not isinstance(data, dict):
        raise FileNotFoundError(f"Eval file not found: {cand.name}")
    return _sanitize({"run_id": run_id, "step": step, **data})


def read_local_media(out_dir: Path, rel_path: str) -> tuple[bytes, str]:
    """Read an allowed GIF/image file strictly inside out_dir."""
    norm = Path(rel_path)
    if norm.is_absolute() or ".." in norm.parts or norm.suffix.lower() not in ALLOWED_MEDIA_EXTS:
        raise ValueError("Invalid media path")
    target = (out_dir / norm).resolve()
    if not target.is_relative_to(out_dir.resolve()) or not target.is_file():
        raise FileNotFoundError(f"Media not found: {rel_path}")
    mime, _ = mimetypes.guess_type(str(target))
    return target.read_bytes(), mime or "application/octet-stream"


# -------------------------------------------------------------------------------------- SSH remote
def _run_remote_python(host: str, remote_root: str, mode: str, payload: dict[str, Any], timeout: int = 12) -> Any:
    """Execute a read-only snippet over SSH using this module's helper logic or remote copy."""
    # Ship this file's pure-stdlib collector logic inline so it works even before sync_to_sztu.sh!
    driver = (
        "import base64, json, sys, types; from pathlib import Path\n"
        "src = base64.b64decode(sys.argv[1]).decode('utf-8')\n"
        "req = json.loads(base64.b64decode(sys.argv[2]).decode('utf-8'))\n"
        "mod = types.ModuleType('qk_dash_remote')\n"
        "mod.__file__ = '/tmp/qk_dashboard.py'\n"
        "exec(compile(src, 'qk_dashboard.py', 'exec'), mod.__dict__)\n"
        "root = Path(req['remote'])\n"
        "out_dir = root / 'nexarm-f3a' / 'outputs' / 'rl'\n"
        "logs_dir = root / 'logs'\n"
        "mode = req['mode']\n"
        "if mode == 'snapshot':\n"
        "    res = mod.collect_local_snapshot(out_dir, logs_dir)\n"
        "    res['source'] = 'ssh'\n"
        "    res['host'] = req['host']\n"
        "    res['remote_root'] = req['remote']\n"
        "    print(json.dumps(res))\n"
        "elif mode == 'log':\n"
        "    res = mod.read_local_log(req['name'], [logs_dir, out_dir], req.get('lines', 250), req.get('filter', 'all'))\n"
        "    print(json.dumps(res))\n"
        "elif mode == 'eval_detail':\n"
        "    res = mod.read_local_eval_detail(out_dir, req['run'], req.get('step'))\n"
        "    print(json.dumps(res))\n"
        "elif mode == 'media':\n"
        "    raw, mime = mod.read_local_media(out_dir, req['path'])\n"
        "    print(json.dumps({'mime': mime, 'b64': base64.b64encode(raw).decode('ascii')}))\n"
    )
    self_src = Path(__file__).read_text(encoding="utf-8")
    req_obj = {"mode": mode, "host": host, "remote": remote_root, **payload}
    # Pass via stdin to avoid Windows/POSIX command-line length limits
    stdin_script = (
        f"import sys\n"
        f"sys.argv = ['remote', {base64.b64encode(self_src.encode('utf-8')).decode('ascii')!r}, "
        f"{base64.b64encode(json.dumps(req_obj).encode('utf-8')).decode('ascii')!r}]\n"
        f"{driver}"
    )
    cmd = [*_ssh_base_cmd(host, timeout=min(timeout, 8)), "python3", "-"]
    res = subprocess.run(cmd, input=stdin_script, capture_output=True, text=True, timeout=timeout, check=False)
    if res.returncode != 0:
        err = (res.stderr or res.stdout or f"ssh exited {res.returncode}").strip()
        raise RuntimeError(err)
    return json.loads(res.stdout)


# -------------------------------------------------------------------------------------- HTTP server
class DashboardState:
    def __init__(self, out_dir: Path, logs_dir: Path | None, default_source: str, ssh_host: str, remote_root: str):
        self.out_dir = out_dir
        self.logs_dir = logs_dir
        self.default_source = default_source
        self.ssh_host = ssh_host
        self.remote_root = remote_root
        self._media_cache: dict[tuple[str, str], tuple[float, bytes, str]] = {}
        self._lock = threading.Lock()

    def local_log_dirs(self) -> list[Path]:
        dirs: list[Path] = []
        if self.logs_dir is not None:
            dirs.append(self.logs_dir)
        cluster_logs = Path(DEFAULT_REMOTE_ROOT) / "logs"
        if cluster_logs.is_dir() and cluster_logs not in dirs:
            dirs.append(cluster_logs)
        if self.out_dir not in dirs:
            dirs.append(self.out_dir)
        return dirs

    def get_snapshot(self, source: str, host: str, remote: str) -> dict[str, Any]:
        if source == "ssh":
            return _run_remote_python(host, remote, "snapshot", {}, timeout=15)
        snap = collect_local_snapshot(self.out_dir, self.logs_dir)
        snap["host"] = host
        snap["remote_root"] = remote
        return snap

    def get_log(self, source: str, host: str, remote: str, name: str, lines: int, log_filter: str) -> dict[str, Any]:
        if source == "ssh":
            return _run_remote_python(
                host, remote, "log", {"name": name, "lines": lines, "filter": log_filter}, timeout=12
            )
        return read_local_log(name, self.local_log_dirs(), lines=lines, log_filter=log_filter)

    def get_eval_detail(self, source: str, host: str, remote: str, run_id: str, step: int | None) -> dict[str, Any]:
        if source == "ssh":
            return _run_remote_python(host, remote, "eval_detail", {"run": run_id, "step": step}, timeout=12)
        return read_local_eval_detail(self.out_dir, run_id, step)

    def get_media(self, source: str, host: str, remote: str, rel_path: str) -> tuple[bytes, str]:
        if source != "ssh":
            return read_local_media(self.out_dir, rel_path)
        key = (f"{host}:{remote}", rel_path)
        now = time.time()
        with self._lock:
            cached = self._media_cache.get(key)
            if cached and now - cached[0] < 60.0:
                return cached[1], cached[2]
        res = _run_remote_python(host, remote, "media", {"path": rel_path}, timeout=20)
        raw = base64.b64decode(res["b64"])
        mime = res.get("mime") or "application/octet-stream"
        with self._lock:
            if len(self._media_cache) > 24:
                self._media_cache.clear()
            self._media_cache[key] = (now, raw, mime)
        return raw, mime


def make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # silence noisy access logs
            pass

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(_sanitize(obj), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, body: bytes, mime: str, status: int = 200, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)

            def q(key: str, default: str = "") -> str:
                return (qs.get(key) or [default])[0]

            source = q("source", state.default_source)
            host = q("host", state.ssh_host) or state.ssh_host
            remote = q("remote", state.remote_root) or state.remote_root

            try:
                if parsed.path in ("/", "/index.html"):
                    html = UI_HTML_PATH.read_text(encoding="utf-8")
                    boot = json.dumps({
                        "defaultSource": state.default_source,
                        "sshHost": state.ssh_host,
                        "remoteRoot": state.remote_root,
                    })
                    html = html.replace("__DASHBOARD_BOOT__", boot)
                    self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8")
                    return

                if parsed.path == "/api/snapshot":
                    self._send_json(state.get_snapshot(source, host, remote))
                    return

                if parsed.path == "/api/log":
                    name = q("name")
                    lines = _safe_int(q("lines", "250")) or 250
                    log_filter = q("filter", "all")
                    self._send_json(state.get_log(source, host, remote, name, lines, log_filter))
                    return

                if parsed.path == "/api/eval_detail":
                    run_id = q("run")
                    step_str = q("step")
                    step = _safe_int(step_str) if step_str not in ("", "bc") else None
                    self._send_json(state.get_eval_detail(source, host, remote, run_id, step))
                    return

                if parsed.path == "/api/media":
                    rel = q("path")
                    raw, mime = state.get_media(source, host, remote, rel)
                    self._send_bytes(raw, mime, cache="private, max-age=30")
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_GATEWAY)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="HTTP port (default 8090)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Local outputs/rl directory")
    parser.add_argument("--logs-dir", type=Path, default=None, help="Optional extra directory for *.log files")
    parser.add_argument("--ssh", default="", help="Start in SSH mode against this host alias (e.g. sztu-gpu)")
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help="Default SSH host alias shown in UI")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT, help="Remote project root on cluster")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser")
    args = parser.parse_args(argv)

    default_source = "ssh" if args.ssh else "local"
    ssh_host = args.ssh or args.ssh_host
    state = DashboardState(args.out_dir, args.logs_dir, default_source, ssh_host, args.remote_root)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    url = f"http://{args.host}:{args.port}/"
    print(f"Queens Kiss Training Dashboard -> {url}", flush=True)
    print(f"  Default source : {default_source} (local: {args.out_dir} | ssh: {ssh_host}:{args.remote_root})", flush=True)
    print("  Beenden mit Strg+C.", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard beendet.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
