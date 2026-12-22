"""Queens Kiss vision RL: network shapes, n-step replay, residual band, env <-> real-arm runner parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

RL_DIR = Path(__file__).resolve().parents[1] / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

torch = pytest.importorskip("torch")

from qk_vision_models import (Encoder, PixelPolicy, PixelQ, PixelReplay, VisionSAC, bc_train, load_demos,  # noqa: E402
                              load_policy, random_shift, residual_policy, save_policy)


# ------------------------------------------------------------------------------------------ networks
def test_network_shapes():
    img = torch.randint(0, 256, (5, 6, 84, 84), dtype=torch.uint8)
    prop = torch.randn(5, 13)
    enc = Encoder(6)
    z = enc(img)
    assert z.shape == (5, 50) and float(z.detach().abs().max()) <= 1.0          # LayerNorm + tanh
    convs = [m for m in enc.conv if isinstance(m, torch.nn.Conv2d)]
    assert [c.stride[0] for c in convs] == [2, 2, 2, 1] and all(c.out_channels == 32 for c in convs)
    pi = PixelPolicy((6, 84, 84), 13, 6)
    mu, log_std = pi(img, prop)
    assert mu.shape == (5, 6) and log_std.shape == (5, 6)
    assert [m.out_features for m in pi.body if isinstance(m, torch.nn.Linear)] == [256, 256]
    q1, q2 = PixelQ((6, 84, 84), 13, 6, n_q=2)(img, prop, torch.tanh(mu))
    assert q1.shape == q2.shape == (5, 1)
    shifted = random_shift(img, pad=4)
    assert shifted.shape == img.shape and shifted.dtype == torch.float32
    a = pi.act({"img": img[0].numpy(), "prop": prop[0].numpy()})
    assert a.shape == (6,) and np.all(np.abs(a) <= 1.0)


def test_residual_policy_starts_near_zero():
    pi = residual_policy(19, 6, sigma=0.2)
    obs = {"img": np.random.default_rng(0).integers(0, 255, (6, 84, 84), dtype=np.uint8),
           "prop": np.random.default_rng(1).normal(size=19).astype(np.float32)}
    assert np.abs(pi.act(obs)).max() < 0.05
    assert torch.allclose(pi.log_std.bias, torch.full((6,), float(np.log(0.2))))


def test_save_load_roundtrip(tmp_path):
    pi = residual_policy(19)
    save_policy(pi, tmp_path / "p.pt", kind="residual", track_ids=[0, 3])
    back = load_policy(tmp_path / "p.pt")
    assert back.meta["kind"] == "residual" and back.meta["track_ids"] == [0, 3] and back.prop_dim == 19
    for k, v in pi.state_dict().items():
        assert torch.equal(v, back.state_dict()[k])


def test_critic_encoder_copied_from_actor():
    pi = PixelPolicy(prop_dim=13)
    agent = VisionSAC(pi, "cpu")
    for k, v in pi.enc.state_dict().items():
        assert torch.equal(v, agent.critic.enc.state_dict()[k])


# ------------------------------------------------------------------------------------------ replay
def _episode(T, prop_dim=13, start=0.0):
    imgs = np.zeros((T + 1, 6, 84, 84), np.uint8)
    imgs[:, 0, 0, 0] = np.arange(T + 1)                      # frame id in the first pixel
    props = np.zeros((T + 1, prop_dim), np.float32)
    props[:, 0] = start + np.arange(T + 1)
    acts = np.zeros((T, 6), np.float32)
    rews = np.arange(1, T + 1, dtype=np.float32)             # r_t = t + 1
    return imgs, props, acts, rews


def test_nstep_has_no_time_limit_done():
    rb = PixelReplay(64, (6, 84, 84), 13, 6, "cpu")
    rb.add_episode(*_episode(5))
    rb.add_episode(*_episode(4, start=100.0))
    gamma = 0.9
    idx = torch.arange(0, 5)
    R, disc, nxt = rb.nstep(idx, 3, gamma)
    # full windows: r_t + g r_t+1 + g^2 r_t+2, bootstrap gamma^3 from frame t+3
    assert np.allclose(R[:3].numpy(), [1 + .9 * 2 + .81 * 3, 2 + .9 * 3 + .81 * 4, 3 + .9 * 4 + .81 * 5])
    assert np.allclose(disc[:3].numpy(), 0.729)
    # truncated windows at the time limit still bootstrap (gamma^k, k < n), never disc = 0
    assert np.allclose(R[3:].numpy(), [4 + .9 * 5, 5]) and np.allclose(disc[3:].numpy(), [0.81, 0.9])
    assert nxt.tolist() == [3, 4, 5, 5, 5]
    # samples never start on a final frame and never cross into the next episode
    for _ in range(20):
        img, prop, a, R, img2, prop2, d = rb.sample(64, 3, gamma)
        assert (d > 0).all()
        same_episode = (prop2[:, 0] >= 100) == (prop[:, 0] >= 100)
        assert same_episode.all()
        steps = (prop2[:, 0] - prop[:, 0]).round()
        assert ((steps >= 1) & (steps <= 3)).all()
        assert torch.allclose(d[:, 0], gamma ** steps)


def test_load_demos_and_bc(tmp_path):
    E, H = 4, 6
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (E, H + 1, 6, 84, 84), dtype=np.uint8)
    prop = rng.normal(size=(E, H + 1, 13)).astype(np.float32)
    act = rng.uniform(-1, 1, (E, H, 6)).astype(np.float32)
    clean = np.clip(act * 0.5, -1, 1).astype(np.float32)
    length = np.array([6, 5, 6, 4], np.int32)
    np.savez(tmp_path / "d.npz", img=img, prop=prop, act=act, clean=clean, rew=np.ones((E, H), np.float32),
             ok=np.array([1, 0, 1, 1], bool), length=length)
    demos = load_demos(tmp_path / "d.npz", "cpu", prop_dim=13)
    assert len(demos.replay) == int(length.sum()) and demos.n_ok == 3
    assert len(demos.succ_idx) == 6 + 6 + 4
    assert torch.equal(demos.clean[demos.succ_idx[:6]], torch.as_tensor(clean[0, :6]))
    hist = bc_train(PixelPolicy(prop_dim=13), demos, steps=20, batch=8, eval_every=10, log=lambda *_: None)
    assert hist["val_episodes"] == 1 and len(hist["val_mse"]) == 2
    with pytest.raises(ValueError):
        load_demos(tmp_path / "d.npz", "cpu", prop_dim=19)
    # successful-demo mask (BC regulariser) and frame indices returned by sample()
    assert int(demos.succ_mask.sum()) == len(demos.succ_idx) and bool(demos.succ_mask[demos.succ_idx].all())
    failed_frames = (demos.episode_of == 1).nonzero().flatten()
    assert not bool(demos.succ_mask[failed_frames].any())
    *b, idx = demos.replay.sample(16, 3, 0.99, return_idx=True)
    assert len(b) == 7 and torch.equal(b[0], demos.replay.img[idx]) and torch.equal(b[2], demos.replay.act[idx])


# ------------------------------------------------------------------------------------------ collapse protection
def test_bc_reg_weight_schedule():
    from qk_vision_models import bc_reg_weight

    w = [bc_reg_weight(s, 1.0, 0.1, begin=20_000, duration=100_000) for s in (0, 20_000, 70_000, 120_000, 300_000)]
    assert np.allclose(w, [1.0, 1.0, 0.55, 0.1, 0.1])
    assert bc_reg_weight(5, 1.0, 0.0, begin=0, duration=0) == 0.0


def _batch(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 256, (n, 6, 84, 84), dtype=torch.uint8, generator=g)
    prop = torch.randn(n, 13, generator=g)
    a = torch.rand(n, 6, generator=g) * 2 - 1
    return img, prop, a, torch.zeros(n, 1), img.clone(), prop.clone(), torch.full((n, 1), 0.99)


def _bc_error(agent, batch, n_demo, clean, mask):
    with torch.no_grad():
        mu, _ = agent.actor(batch[0], batch[1])
        return float(((torch.tanh(mu[:n_demo]) - clean) ** 2).sum(-1)[mask].mean())


def test_bc_regulariser_masks_and_pulls_actor_to_demo_actions():
    n_demo = 6
    clean = torch.full((n_demo, 6), 0.6)
    clean[4:] = -0.9                                       # frames of a failed demo: must be ignored
    mask = torch.tensor([True, True, True, True, False, False])
    errors = {}
    for weight in (0.0, 20.0):
        torch.manual_seed(0)
        agent = VisionSAC(PixelPolicy(prop_dim=13), "cpu", actor_lr=1e-3)
        agent.bc_weight = weight
        batch = _batch()
        before = _bc_error(agent, batch, n_demo, clean, mask)
        stats = agent.update(batch, train_actor=True, bc=(n_demo, clean, mask))
        if weight > 0:
            assert np.isclose(stats["bc_loss"], before, rtol=1e-5)     # loss only over successful-demo rows
        else:
            assert np.isnan(stats["bc_loss"])
        for _ in range(40):
            agent.update(batch, train_actor=True, bc=(n_demo, clean, mask))
        errors[weight] = (before, _bc_error(agent, batch, n_demo, clean, mask))
    assert errors[20.0][1] < 0.25 * errors[20.0][0]                # pulled towards the clean demo actions
    assert errors[20.0][1] < 0.5 * errors[0.0][1]                  # plain SAC does not do that
    # a batch without successful-demo frames leaves the actor loss unchanged
    agent.bc_weight = 1.0
    assert np.isnan(agent.update(_batch(), bc=(n_demo, clean, torch.zeros(n_demo, dtype=torch.bool)))["bc_loss"])


# ------------------------------------------------------------------------------------------ residual band
class FakeTracks:
    """Two straight tracks at 30 Hz; release at step 10."""

    def __init__(self):
        n = 3 * 40
        ramp = np.linspace(0.0, 1.0, n)[:, None]
        self.tracks = [ramp * np.array([20.0, 30, 40, 50, 20, 100]), 5.0 + ramp * np.array([-20.0, 0, 0, 0, 0, 0])]
        self.release = [10, 12]

    def __len__(self):
        return len(self.tracks)

    def command(self, i, t):
        tr = self.tracks[i]
        return tr[min(3 * (t + 1), len(tr) - 1)]


MD = np.array([6.0, 12.7, 19.8, 24.5, 13.5, 41.8])
LOW, HIGH = np.array([-18.0, -62, -91, -47, -25, 0]), np.array([42.0, 71, 75, 100, 95, 100])


def _ctrl():
    from qk_residual_env import QKResidualController

    c = QKResidualController(FakeTracks(), MD, LOW, HIGH)
    track = c.reset(np.zeros(6), np.ones(6))
    assert track == 0 and c.split == 10 + 4 + 1
    return c


def test_residual_zero_follows_track_in_phase1():
    c = _ctrl()
    cmd = np.zeros(6)
    for t in range(c.split):
        assert not c.is_phase2(t)
        a = c.step(t, cmd, np.zeros(6))
        cmd = np.clip(cmd + a * MD, LOW, HIGH)
        assert np.allclose(cmd, c.ref)                 # zero residual = reference trajectory
    assert c.is_phase2(c.split)


def test_push_steps_drop_only_the_arm_residual_inside_the_window():
    from qk_residual_env import QKResidualController

    def run(push_steps, residual):
        c = QKResidualController(FakeTracks(), MD, LOW, HIGH, push_steps=push_steps)
        c.reset(np.zeros(6), np.ones(6))
        cmd, out = np.zeros(6), []
        for t in range(c.split):
            cmd = np.clip(cmd + c.step(t, cmd, residual) * MD, LOW, HIGH)
            out.append((cmd.copy(), c.ref.copy()))
        return out

    r = np.full(6, 0.5)
    trained, low = run(None, r), run((5, 9), r)
    for t in range(5):
        assert np.array_equal(trained[t][0], low[t][0])        # unchanged before the window
    assert np.allclose(low[8][0][:5], low[8][1][:5])           # arm back on the recorded track
    assert not np.allclose(trained[8][0][:5], trained[8][1][:5])
    assert all(np.isclose(a[0][5], b[0][5]) for a, b in zip(trained, low))   # gripper residual kept
    assert not np.allclose(low[-1][0][:5], low[-1][1][:5])     # residual active again afterwards
    with pytest.raises(ValueError):
        QKResidualController(FakeTracks(), MD, LOW, HIGH, push_steps=(9, 5))


def test_residual_band_phase1_and_phase2():
    c = _ctrl()
    cmd = np.zeros(6)
    # phase 1: step_scale 0.5 -> a full residual moves at most 0.5 max_delta beyond the base
    base = c.base(0, cmd)
    a = c.step(0, cmd, np.ones(6))
    assert np.allclose(a, np.clip(base + 0.5, -1, 1))
    # arm 1.2 max_delta behind the reference: band 1.5 around the reference caps the next step
    c2 = _ctrl()
    cmd_off = -1.2 * MD
    a = c2.step(0, cmd_off, -np.ones(6))
    center = (c2.ref - cmd_off) / MD
    assert np.all(a >= center - 1.5 - 1e-9)
    # phase 2: step_scale 1.0, band 8 (not binding at the start): desired = base + residual
    c3 = _ctrl()
    cmd = np.zeros(6)
    for t in range(c3.split):
        cmd = np.clip(cmd + c3.step(t, cmd, np.zeros(6)) * MD, LOW, HIGH)
    t = c3.split
    base = c3.base(t, cmd)
    r = np.array([0.3, -0.4, 0.2, -0.1, 0.5, -0.6])
    assert np.allclose(c3.step(t, cmd, r), np.clip(base + r, -1, 1))
    # far off the reference the phase-2 band (8 max_delta) still pulls back
    c4 = _ctrl()
    for t in range(c4.split):
        c4.step(t, c4.ref, np.zeros(6))
    far = c4.ref + 9.0 * MD
    a = c4.step(c4.split, far, np.ones(6))
    assert np.all(a <= (c4.ref - far) / MD + 8.0 + 1e-9)


def test_residual_for_inverts_step():
    c = _ctrl()
    cmd = np.zeros(6)
    for t in range(c.split + 5):
        desired = np.clip(c.base(t, cmd) + np.random.default_rng(t).uniform(-0.3, 0.3, 6) * c.band(t)[0], -1, 1)
        r = c.residual_for(t, cmd, desired)
        a = c.step(t, cmd, r)
        assert np.allclose(a, desired, atol=1e-9)
        cmd = np.clip(cmd + a * MD, LOW, HIGH)


# ------------------------------------------------------------------------------------------ env <-> runner
@pytest.fixture(scope="module")
def mujoco_ok():
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from qk_env import QK_TASK_FILE, QK_TRACKS_FILE

    if not (QK_TASK_FILE.is_file() and QK_TRACKS_FILE.is_file()):
        pytest.skip("qk_task.json / qk_tracks.npz missing")
    return True


@pytest.mark.parametrize("kind", ["sac", "residual"])
def test_env_runner_parity(mujoco_ok, tmp_path, kind):
    """Same policy, same start: the runner's observations and 30 Hz commands equal the simulator's."""
    from qk_env import QueensKissEnv
    from qk_residual_env import ResidualQueensKissEnv
    from qk_runtime import FRAME_STRIDE, QKVisionPolicyRunner

    torch.manual_seed(0)
    if kind == "residual":
        env = ResidualQueensKissEnv(randomize=False, render_images=False, seed=0)
        inner = env.env
        policy = residual_policy(19, sigma=0.2)
        torch.nn.init.normal_(policy.mu.weight, 0.0, 0.3)      # a residual that actually moves
    else:
        env = inner = QueensKissEnv(randomize=False, render_images=False, seed=0)
        policy = PixelPolicy(prop_dim=13)
    path = tmp_path / "p.pt"
    save_policy(policy, path, kind=kind, track_ids=None)
    runner = QKVisionPolicyRunner(path)
    rng = np.random.default_rng(3)
    scene = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    wrist = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    try:
        prop = env.reset(start_state=inner.task["start_poses"][4])
        runner.reset(inner.cmd)
        if kind == "residual":
            assert runner.ctrl.track == env.ctrl.track and runner.ctrl.split == env.ctrl.split
        for t in range(25):
            measured = prop[:6] * inner.scale + inner.center      # randomize=False: no noise, no latency
            obs = runner.observation(measured, scene, wrist)
            assert obs["img"].shape == (6, 84, 84) and obs["img"].dtype == np.uint8
            assert np.allclose(obs["prop"], prop, atol=1e-5), f"prop differs at step {t}"
            prev = inner.cmd.copy()
            commands = runner.step(measured, scene, wrist)
            a = policy.act(obs)
            prop, _, done, _ = env.step(a)
            assert len(commands) == FRAME_STRIDE
            assert np.allclose(commands[-1], inner.cmd, atol=1e-6), f"command differs at step {t}"
            assert np.allclose(commands[0], prev + (inner.cmd - prev) / 3, atol=1e-6)
            assert np.all(np.asarray(commands) >= inner.low - 1e-9) and np.all(np.asarray(commands) <= inner.high + 1e-9)
    finally:
        env.close()


def test_runner_rejects_wrong_policy(mujoco_ok, tmp_path):
    from qk_runtime import QKVisionPolicyRunner

    save_policy(PixelPolicy(prop_dim=13), tmp_path / "p.pt", kind="residual")
    with pytest.raises(ValueError):
        QKVisionPolicyRunner(tmp_path / "p.pt")


def test_reeval_table_pools_seeds_and_tests_against_bc(tmp_path, monkeypatch):
    import json

    import qk_evaluate as qe

    dirs = {k: tmp_path / f"qk_{k}" for k in ("bc", "sac", "residual")}
    monkeypatch.setattr(qe, "RUN_DIRS", dirs)
    monkeypatch.setattr(qe, "OUT", tmp_path)

    def write(path: Path, succ: float, n: int = 200):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"summary": {"success": succ, "phase1": 0.8, "episodes": n}}), encoding="utf-8")

    for s, v in enumerate((0.40, 0.50)):
        write(dirs["bc"] / f"seed{s}" / "policy_eval200.json", v)
    def hist(path: Path, steps, succ):
        path.mkdir(parents=True, exist_ok=True)
        (path / "hist.json").write_text(json.dumps({"steps": steps, "succ": succ}), encoding="utf-8")

    for s, (fin, best) in enumerate(((0.60, 0.70), (0.70, 0.75))):
        hist(dirs["residual"] / f"seed{s}", [0, 250000, 300000], [0.0, 0.8, 0.6])
        write(dirs["residual"] / f"seed{s}" / "policy_eval200.json", fin)
        write(dirs["residual"] / f"seed{s}" / "ckpt" / "step_250000_eval200.json", best)
    write(dirs["residual"] / "seed1" / "ckpt" / "step_250000_eval50.json", 0.99, n=50)   # other size: ignored

    table = qe.reeval_table(200, tmp_path / "qk_reeval.md")
    assert table["bc/final"]["succ"] == 180 and table["bc/final"]["episodes"] == 400
    assert table["residual/final"]["succ"] == 260
    assert table["residual/best"]["rate"] == pytest.approx(0.725)
    assert "sac/final" not in table and "bc/best" not in table
    assert table["residual/final"]["z_vs_bc"] > 5 and table["residual/final"]["p_vs_bc"] < 1e-6
    assert "| residual | best | 2 | 70 / 75 % |" in (tmp_path / "qk_reeval.md").read_text(encoding="utf-8")

    # a 600k run counts with its 300k checkpoint; its best is searched only up to 300k
    long = dirs["residual"] / "seed2"
    hist(long, [0, 200000, 300000, 500000, 600000], [0.0, 0.7, 0.6, 0.9, 0.8])
    write(long / "policy_eval200.json", 0.85)                    # policy at 600k: not used
    write(long / "ckpt" / "step_500000_eval200.json", 0.88)      # best over 600k: not used
    write(long / "ckpt" / "step_300000_eval200.json", 0.50)
    write(long / "ckpt" / "step_200000_eval200.json", 0.65)
    table = qe.reeval_table(200, tmp_path / "qk_reeval.md")
    assert table["residual/final"]["seeds"]["seed2"]["source"] == "step_300000_eval200.json"
    assert table["residual/final"]["succ"] == 260 + 100
    assert table["residual/best"]["seeds"]["seed2"]["source"] == "step_200000_eval200.json"
    assert table["residual/best"]["succ"] == 290 + 130
