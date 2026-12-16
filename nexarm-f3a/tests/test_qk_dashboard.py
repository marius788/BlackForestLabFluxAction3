"""Tests for the Queens Kiss live RL training dashboard (local collector, health checks, HTTP API)."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import qk_dashboard as dash  # noqa: E402


def _make_sample_tree(tmp_path: Path) -> tuple[Path, Path]:
    out_dir = tmp_path / "outputs" / "rl"
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True)

    # Vision-BC run
    bc = out_dir / "qk_bc" / "seed0"
    bc.mkdir(parents=True)
    (bc / "args.json").write_text(json.dumps({"mode": "bc", "seed": "0", "bc_steps": "20000"}), encoding="utf-8")
    (bc / "hist.json").write_text(json.dumps({"steps": [0], "succ": [0.46], "ret": [7.5], "phase1": [0.66]}), encoding="utf-8")
    (bc / "bc_hist.json").write_text(
        json.dumps({"step": [500, 1000], "train_mse": [0.05, 0.02], "val_mse": [0.06, 0.03], "best_step": 1000, "val_episodes": 4}),
        encoding="utf-8",
    )
    (bc / "bc_eval.json").write_text(
        json.dumps({
            "summary": {"episodes": 2, "success": 0.5, "phase1": 0.5, "ret": 10.0, "ret_std": 5.0, "king_lift_mm": 110.0,
                        "unstable": 0, "failed_checks": {"king_in_box": 1}},
            "episodes": [
                {"ep": 0, "ret": 15.0, "success": True, "phase1": True, "stable": True, "failed": "", "king_lift_mm": 150.0, "queen_e5_error_mm": 5.0},
                {"ep": 1, "ret": 5.0, "success": False, "phase1": False, "stable": True, "failed": "king_in_box", "king_lift_mm": 70.0, "queen_e5_error_mm": 12.0},
            ],
        }),
        encoding="utf-8",
    )
    (bc / "policy.pt").write_bytes(b"stub")

    # Vision-SAC run with collapse (peak 0.60 -> latest 0.10) + NaN value + discarded warning
    sac = out_dir / "qk_sac" / "seed0"
    (sac / "ckpt").mkdir(parents=True)
    (sac / "args.json").write_text(
        json.dumps({"mode": "sac", "seed": "0", "steps": "150000", "actor_delay": "20000", "utd": "1", "bc_reg": "1.0"}),
        encoding="utf-8",
    )
    (sac / "hist.json").write_text(
        '{"steps":[0,5000,10000],"succ":[0.46,0.60,0.10],"ret":[7.5,12.0,1.5],"phase1":[0.66,0.80,0.20],'
        '"train_succ":[0.0,0.3,0.05],"c_loss":[0.2,0.4,NaN],"alpha":[0.01,0.008,0.006],"q":[2.0,4.0,3.5],'
        '"minutes":[1.0,4.0,7.0],"bc_weight":[1.0,1.0,0.9],"bc_loss":[0.01,0.02,0.03],"discarded":18}',
        encoding="utf-8",
    )
    (sac / "ckpt" / "step_005000_eval.json").write_text(
        json.dumps({
            "summary": {"episodes": 50, "success": 0.60, "phase1": 0.80, "ret": 12.0, "ret_std": 4.2, "king_lift_mm": 135.0,
                        "unstable": 0, "failed_checks": {"king_in_box": 12, "queen_on_e5": 8}},
            "episodes": [{"ep": 0, "ret": 18.0, "success": True, "phase1": True, "stable": True, "failed": ""}],
        }),
        encoding="utf-8",
    )

    # Log file + GIF artifact
    (logs_dir / "qk_sac_123_0.log").write_text(
        "== 2026-12-16 job 123_0 on gpu0\n"
        "0, NVIDIA L20, 1024 MiB, 46068 MiB\n"
        "step   5000/150000 | eval success  60% | phase 1  80% | return  12.00\n"
        "step   7200: dropped unstable episode (frame 44)\n"
        "step  10000/150000 | eval success  10% | phase 1  20% | return   1.50\n",
        encoding="utf-8",
    )
    (out_dir / "qk_bc_vs_sac_seed0.gif").write_bytes(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;")
    return out_dir, logs_dir


def test_collect_local_snapshot_and_health(tmp_path: Path):
    out_dir, logs_dir = _make_sample_tree(tmp_path)
    snap = dash.collect_local_snapshot(out_dir, logs_dir)

    assert snap["source"] == "local"
    assert len(snap["runs"]) == 2
    by_id = {r["id"]: r for r in snap["runs"]}

    bc = by_id["qk_bc/seed0"]
    assert bc["method"] == "bc"
    assert bc["health"]["status"] == "completed"
    assert bc["bc_hist"]["best_step"] == 1000

    sac = by_id["qk_sac/seed0"]
    assert sac["method"] == "sac"
    assert sac["actor_release"] == 20000
    assert sac["series"]["c_loss"][2] is None  # NaN sanitized
    assert sac["health"]["severity"] == "danger"
    codes = {a["code"] for a in sac["health"]["alerts"]}
    assert "collapse" in codes
    assert "physics" in codes
    assert sac["eta_minutes"] is not None and sac["eta_minutes"] > 0
    assert sac["best_eval"]["failed_checks"]["king_in_box"] == 12

    assert any(l["name"] == "qk_sac_123_0.log" for l in snap["logs"])
    assert any(m["path"] == "qk_bc_vs_sac_seed0.gif" for m in snap["media"])


def test_log_filters_and_path_traversal_guards(tmp_path: Path):
    out_dir, logs_dir = _make_sample_tree(tmp_path)

    eval_only = dash.read_local_log("qk_sac_123_0.log", [logs_dir], lines=100, log_filter="eval")
    assert len(eval_only["lines"]) == 2
    assert all("eval success" in ln for ln in eval_only["lines"])

    err_only = dash.read_local_log("qk_sac_123_0.log", [logs_dir], lines=100, log_filter="error")
    assert len(err_only["lines"]) == 1
    assert "dropped unstable" in err_only["lines"][0]

    with pytest.raises(ValueError):
        dash.read_local_log("../secret.log", [logs_dir])
    with pytest.raises(ValueError):
        dash.read_local_media(out_dir, "../secret.gif")
    with pytest.raises(ValueError):
        dash.read_local_media(out_dir, "qk_sac/seed0/args.json")


def test_http_api_roundtrip(tmp_path: Path):
    out_dir, logs_dir = _make_sample_tree(tmp_path)
    state = dash.DashboardState(out_dir, logs_dir, "local", "sztu-gpu", "/data/keckmarius/queens_kiss")
    server = ThreadingHTTPServer(("127.0.0.1", 0), dash.make_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Queens Kiss" in html
        assert "__DASHBOARD_BOOT__" not in html

        snap = json.loads(urllib.request.urlopen(f"{base}/api/snapshot").read())
        assert len(snap["runs"]) == 2

        detail = json.loads(urllib.request.urlopen(f"{base}/api/eval_detail?run=qk_sac/seed0&step=5000").read())
        assert detail["summary"]["success"] == 0.60

        log_res = json.loads(urllib.request.urlopen(f"{base}/api/log?name=qk_sac_123_0.log&filter=eval").read())
        assert len(log_res["lines"]) == 2

        media = urllib.request.urlopen(f"{base}/api/media?path=qk_bc_vs_sac_seed0.gif")
        assert media.headers["Content-Type"].startswith("image/gif")
        assert media.read().startswith(b"GIF89a")

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{base}/api/media?path=../nope.gif")
        assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_problem_filter_ignores_zero_counts():
    normal = [
        "  120 episodes, 75 successful (62%), 0 unstable dropped, 1.1 min",
        "step   5000/300000 | eval success  40% | phase 1  70% | return 3.10 | alpha 0.010 | bc 0.96 (0.0210) | dropped 0 |  20.0 min",
        ' "failed_checks": {',
    ]
    problems = [
        "step 7200: dropped unstable episode (frame 44)",
        "  120 episodes, 75 successful (62%), 3 unstable dropped, 1.1 min",
        "step   5000/300000 | eval success  40% | dropped 2 |  20.0 min",
        "Traceback (most recent call last):",
        "torch.OutOfMemoryError: CUDA out of memory",
        "re-eval of outputs/rl/qk_sac/seed0/policy.pt failed",
        "slurmstepd: error: *** JOB 341 CANCELLED ***",
    ]
    assert not [ln for ln in normal if dash.LOG_PROBLEM_RE.search(ln)]
    assert all(dash.LOG_PROBLEM_RE.search(ln) for ln in problems)
