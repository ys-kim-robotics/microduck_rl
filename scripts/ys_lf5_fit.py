"""ys_lf5_fit <policy> [n] [secs] (LFPLAN 1단계, LF5): the LF5 training env (play cfg, partner = the same policy, mirrored, as self-play)
run with <policy>; per step, on the trio's circle >= CLOCK_WAIT s after a command draw, the rope middle's phase minus the command clock
(rope_clock_dev). Prints the circular mean (deg) and its fit against the clock phase (36 bins, 3 harmonics: paste into CLOCK_REF when
fitting rope14 at 20 g), the per-step spread around the fit, the mean deviation from CLOCK_REF and rope_clock's mean where it pays.
With rope14 (lf3_init) at 20 g and CLOCK_REF set: the mean deviation must be ~0 (|.| < 3 deg, asserted)."""
import math, os, sys, numpy as np, torch
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from ys_eval import make_policy
import mjlab_microduck.tasks.ys_rope_duo_env_cfg as DU
T = os.environ.get("TASK", "Mjlab-YsRopeLF6-Flat-MicroDuck"); pol = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 256; secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20
cfg = load_env_cfg(T, play=True); cfg.scene.num_envs = n; cfg.actions["partner_joint_pos"].checkpoint = pol
for _k in ("rope_clock", "handle_path"): cfg.rewards.pop(_k, None); cfg.curriculum.pop(_k + "_ramp", None)  # read here, unweighted
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); venv = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(T).clip_actions)
policy = make_policy(T, pol, venv); cmd = env.command_manager.get_term("head_pose"); obs = venv.get_observations(); D, PH, R, HP, HR = [], [], [], [], []
with torch.inference_mode():
  for k in range(int(secs / env.step_dt)):
    obs, *_ = venv.step(policy(obs))
    d, on = DU.rope_clock_dev(env)
    HP.append(torch.where(on[:, None], DU.hc.tip_feet(cmd._robot, cmd._sid, cmd._feet)[0][:, 1:], math.nan)); HR.append(torch.where(on, DU.handle_path(env), math.nan))
    ref = sum((a * torch.cos(i * cmd.phase) + b * torch.sin(i * cmd.phase) for i, (a, b) in enumerate(DU.CLOCK_REF[1], 1)), torch.full_like(d, DU.CLOCK_REF[0]))
    D.append(torch.where(on, d + ref, math.nan)); PH.append(cmd.phase.remainder(2 * math.pi)); R.append(torch.where(on, 0.5 * (torch.exp(-(d / 0.8) ** 2) + torch.exp(-(d / 0.26) ** 2)), math.nan))
D, PH, R, HP, HR = (torch.stack(x).cpu().numpy() for x in (D, PH, R, HP, HR)); m = ~np.isnan(D); d, ph = D[m], PH[m]; hp = HP[m]
c0 = np.angle(np.exp(1j * d).mean()); b = np.minimum((ph / (2 * np.pi) * 36).astype(int), 35); cen = (np.arange(36) + 0.5) / 36 * 2 * np.pi
yb = np.array([c0 + np.angle(np.exp(1j * (d[b == i] - c0)).mean()) for i in range(36)])
A = np.stack([np.ones(36)] + [f(k * cen) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1); w = np.linalg.lstsq(A, yb, rcond=None)[0]
fit = lambda p: w[0] + sum(w[2 * k - 1] * np.cos(k * p) + w[2 * k] * np.sin(k * p) for k in (1, 2, 3))
res = np.angle(np.exp(1j * (d - fit(ph))))
ref_ = DU.CLOCK_REF[0] + sum(a * np.cos(i * ph) + bb * np.sin(i * ph) for i, (a, bb) in enumerate(DU.CLOCK_REF[1], 1)) if DU.CLOCK_REF[1] else np.full_like(ph, DU.CLOCK_REF[0])
dev = np.degrees(np.angle(np.exp(1j * (d - ref_)).mean()))
print(f"{T} {Path(pol).parent.name}/{Path(pol).name} rope {os.environ.get('YS_ROPE_MASS', 'default')}: {m.sum()} env-steps ({m.mean():.2f} of all)")
print(f"rope - clock circular mean {np.degrees(c0):+.1f} deg; fit vs clock phase: bins {np.degrees(yb.min()):+.1f}..{np.degrees(yb.max()):+.1f} deg, per-step spread around the fit sd {np.degrees(res.std()):.1f} deg")
print("CLOCK_REF = (%.4f, (%s))" % (w[0], ", ".join("(%.4f, %.4f)" % (w[2 * k - 1], w[2 * k]) for k in (1, 2, 3))))
print(f"mean deviation from the current CLOCK_REF {dev:+.1f} deg; rope_clock mean where it pays {np.nanmean(R):.3f}")
if DU.CLOCK_REF[1] and os.environ.get("YS_ROPE_MASS") == "0.020" and "lf3_init" in pol: assert abs(dev) < 3, "CLOCK_REF off at 20 g: refit it"
# LF6: the stem end's feet-frame y, z against the clock phase (36 bins, 3 harmonics) -> HANDLE_REF; the mean distance from the current one
H = []
for j in (0, 1):
  ybj = np.array([hp[b == i, j].mean() for i in range(36)]); wj = np.linalg.lstsq(A, ybj, rcond=None)[0]; H.append(wj)
  print(f"handle {'yz'[j]}: mean {1000 * hp[:, j].mean():+.1f} mm, bins {1000 * ybj.min():+.1f}..{1000 * ybj.max():+.1f} mm, sd around the fit {1000 * (hp[:, j] - (wj[0] + sum(wj[2 * k - 1] * np.cos(k * ph) + wj[2 * k] * np.sin(k * ph) for k in (1, 2, 3)))).std():.1f} mm")
print("HANDLE_REF = (%s)" % ", ".join("(%.4f, (%s))" % (w_[0], ", ".join("(%.4f, %.4f)" % (w_[2 * k - 1], w_[2 * k]) for k in (1, 2, 3))) for w_ in H))
if DU.HANDLE_REF[0][1]:
  rf = np.stack([c0 + sum(a * np.cos(k * ph) + b_ * np.sin(k * ph) for k, (a, b_) in enumerate(hm, 1)) for c0, hm in DU.HANDLE_REF], 1)
  print(f"handle distance from the current HANDLE_REF: mean {1000 * np.linalg.norm(hp - rf, axis=1).mean():.1f} mm, mean offset y {1000 * (hp - rf)[:, 0].mean():+.1f} z {1000 * (hp - rf)[:, 1].mean():+.1f} mm; handle_path mean where it pays {np.nanmean(HR):.3f}")
