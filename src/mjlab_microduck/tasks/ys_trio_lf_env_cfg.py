"""Stage 7-46 2단계 (ys): train the turners (L·F) inside J's own training scene, with J frozen.

User 2026-11-18: the turners must make a rope J can clear (J's jump is ~2 cm, ~40 deg of the turn), not the
other way round. 0단계 found no turner-only yardstick that predicts J's success, so J itself is the judge:
the trio scene of J's training (Enter3 + the R14 recipe through env vars) with the roles swapped.

- J ("robot"): a frozen action term (action_dim 0) running YS_LF_J_CKPT on its own "actor" group.
- L ("turner"): the learner. Its obs group is the duo layout (61-D); the command slots that TurnerAction used
  to overwrite are now obs terms (turner_cmd), so the policy sees what rope14 saw.
- F ("partner"): TurnerAction mirrored, driven by the live actor (self-play, as YsSelfPlayRunner in the duo).
- Rewards: J caught / touched / down (the user's rope rule, rope_state), L·F down, and a pull toward the
  starting L·F's actions (YS_LF_BC_W; keeps the accepted turning motion).
rsl_rl sees the turner: obs_groups actor -> turner, critic -> lf_critic (turner + a few sim-only signals).
"""

import copy
import os
from dataclasses import dataclass, replace

import torch
from tensordict import TensorDict
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg

import mjlab_microduck.tasks.ys_rope as R
import mjlab_microduck.tasks.ys_trio_env_cfg as T
from mjlab_microduck.tasks import MicroduckOnPolicyRunner
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg
from mjlab_microduck.tasks.ys_rope_duo_env_cfg import load_frozen_actor

J_CKPT = os.environ.get("YS_LF_J_CKPT", "logs/rsl_rl/ys_trio_jump/2026-11-13_07-49-34_R14/model_6950.pt")  # v6-1
LF_REF = os.environ.get("YS_LF_REF", T.TURNER_CKPT)  # the turning motion to stay near (rope14)
_CMD = {"command": slice(0, 3), "head_command": slice(3, 7), "body_command": slice(7, 13)}


def turner_cmd(env, part: str) -> torch.Tensor:
  """the turners' command block (ys_trio.turner_slots, with the start / stop circle size) - what TurnerAction wrote into slots 48:61."""
  s = T.turner_slots(env)
  amp = env.__dict__.get("_ys_amp")
  if amp is not None:
    s[:, 4:6] *= amp[:, None]
  if R.LF_MASS_IN:
    s[:, R.MASS_IN_SLOT - 48] = R.rope_mass_enc(env)
  return s[:, _CMD[part]]


def lf_priv(env) -> torch.Tensor:
  """critic only: rope phase (2), rope section at J's x relative to J (y, z), J's height and vertical speed, touch, caught."""
  rob = env.scene["robot"]
  st = T.rope_state(env)
  sec = T.rope_section(env.scene["rope"].data.body_link_pos_w, rob.data.root_link_pos_w[:, 0])
  sec = torch.nan_to_num(sec - torch.stack([rob.data.root_link_pos_w[:, 1], torch.zeros_like(sec[:, 1])], 1), nan=1.0).clamp(-1.0, 1.0)
  return torch.cat([T.rope_phase_obs(env), sec, rob.data.root_link_pos_w[:, 2:3], rob.data.root_link_lin_vel_w[:, 2:3],
                    st["touch"].float()[:, None], st["caught"].float()[:, None]], 1)


class FrozenJumperAction(T.LimitJointPositionAction):
  """J: no policy action; runs the frozen jumper on its own obs group."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self._actor = load_frozen_actor(cfg.checkpoint, self.device)
    self._built = True

  @property
  def action_dim(self) -> int:
    return 0 if getattr(self, "_built", False) else self._action_dim

  def process_actions(self, actions: torch.Tensor):
    obs = self._env.obs_buf
    if "actor" not in obs:
      return super().process_actions(torch.zeros_like(self._raw_actions))
    with torch.no_grad():
      super().process_actions(self._actor(obs["actor"]))


@dataclass(kw_only=True)
class FrozenJumperActionCfg(T.LimitJointPositionActionCfg):
  checkpoint: str = J_CKPT

  def build(self, env):
    return FrozenJumperAction(self, env)


def _grace(env):
  return (env.episode_length_buf > T.ROPE_GRACE_STEPS).float()


def lf_caught(env) -> torch.Tensor:
  return T.rope_state(env)["caught"].float() * _grace(env)


def lf_touch(env) -> torch.Tensor:
  return T.rope_state(env)["touch"].float() * _grace(env)


def lf_ok(env) -> torch.Tensor:
  """(>= 0, weight > 0) a step with J neither caught nor down, after the spin-up grace. LFJ2: with costs only, ending the episode by
  falling saved the turners J's later catches (falls 1 -> 9 per step, caught halved, it 20-60); a per-step pay makes the end cost."""
  st = T.rope_state(env)
  return (~st["caught"] & ~(env.scene["robot"].data.projected_gravity_b[:, 2] > -0.5)).float() * _grace(env)


def lf_jdown(env) -> torch.Tensor:
  return (env.scene["robot"].data.projected_gravity_b[:, 2] > -0.5).float()


def lf_down(env) -> torch.Tensor:
  return sum((env.scene[w].data.projected_gravity_b[:, 2] > -0.5).float() for w in ("turner", "partner"))


def lf_blowup(env) -> torch.Tensor:
  """a duck spinning faster than 30 rad/s (the sim blowing up, seen as base_ang_vel of hundreds of rad/s in LFJ3/4)."""
  return sum((env.scene[w].data.root_link_ang_vel_w.norm(dim=-1) > 30.0) for w in ("robot", "turner", "partner")).bool()


def lf_bc(env) -> torch.Tensor:
  """squared gap (mean over joints) between L's actions and the reference L·F's on the same obs."""
  if "_ys_lf_ref" not in env.__dict__:
    env._ys_lf_ref = load_frozen_actor(LF_REF, env.device)
  x = env.obs_buf.get("turner") if hasattr(env.obs_buf, "get") else None
  if x is None:
    return torch.zeros(env.num_envs, device=env.device)
  with torch.no_grad():
    ref = env._ys_lf_ref(x)
  a = env.action_manager.get_term("turner_joint_pos").raw_action
  return (a - ref).square().mean(-1).clamp(max=1.0)  # LFJ4: blow-up steps gave -57 / -142 per iteration


def make_ys_trio_lf_env_cfg(play: bool = False):
  _efrom = os.environ.get("YS_ENTER_FROM", "logs/rsl_rl/ys_trio_jump/2026-11-06_09-15-55_G1/model_12700.pt")
  cfg = T.make_ys_trio_jump_env_cfg(play=play, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True,
                                    head_w=float(os.environ.get("YS_HEAD_W", "0.5")), head_tol=float(os.environ.get("YS_HEAD_TOL", "0.015")),
                                    clock_fade=0, ball_obs=True, gaze_w=float(os.environ.get("YS_GAZE_W", "0.5")), enter=_efrom,
                                    enter_w=float(os.environ.get("YS_ENTER_W3", "3.0")), enter3=True)  # = Mjlab-YsTrioJumpEnter3 (J's R14 scene)
  a = cfg.actions["joint_pos"]
  base = {k: getattr(a, k) for k in a.__dataclass_fields__}
  if not isinstance(a, T.LimitJointPositionActionCfg):
    base["limit_joints"] = "head_roll|left_hip_yaw"
  cfg.actions["joint_pos"] = FrozenJumperActionCfg(**base)
  for grp in ("actor", "critic"):  # J's "last action" read the whole action vector (= J's alone in its scene); now that is L's
    t = cfg.observations[grp].terms["actions"]
    t.params = {**(t.params or {}), "action_name": "joint_pos"}
  t = cfg.actions["turner_joint_pos"]
  cfg.actions["turner_joint_pos"] = JointPositionActionCfg(**{k: getattr(t, k) for k in JointPositionActionCfg.__dataclass_fields__})
  g = cfg.observations["turner"]
  for k, sl in _CMD.items():
    g.terms[k] = ObservationTermCfg(func=turner_cmd, params={"part": k})
  c = copy.deepcopy(g)
  c.terms["lf_priv"] = ObservationTermCfg(func=lf_priv)
  c.enable_corruption = False
  cfg.observations["lf_critic"] = c
  for w in ("turner", "partner"):  # a turner down is the learner's failure now
    cfg.terminations[f"{w}_fell"].time_out = False
  cfg.terminations["lf_blowup"] = TerminationTermCfg(func=lf_blowup, time_out=True)  # not the learner's doing: no penalty, no bootstrap cut
  del cfg.curriculum["action_rate_weight"]  # J's reward schedule; J's DR ranges at their last stage (J trained there)
  for k in ("com_range", "head_com_range"):
    cfg.curriculum[k].params["range_stages"] = [{"step": 0, "range": cfg.curriculum[k].params["range_stages"][-1]["range"]}]
  bc_w = float(os.environ.get("YS_LF_BC_W", "1.0"))
  jr = dict(cfg.rewards) if os.environ.get("YS_LF_KEEPJ") == "1" else {}  # debug: J's own reward terms kept (side effects?)
  cfg.rewards = {**jr,
    "lf_caught": RewardTermCfg(func=lf_caught, weight=-float(os.environ.get("YS_LF_CAUGHT_W", "2.0"))),
    "lf_touch": RewardTermCfg(func=lf_touch, weight=-0.2),
    "lf_jdown": RewardTermCfg(func=lf_jdown, weight=-2.0),
    "lf_down": RewardTermCfg(func=lf_down, weight=-float(os.environ.get("YS_LF_DOWN_W", "50.0"))),
    "lf_ok": RewardTermCfg(func=lf_ok, weight=float(os.environ.get("YS_LF_OK_W", "1.0"))),
  }
  if bc_w:
    cfg.rewards["lf_bc"] = RewardTermCfg(func=lf_bc, weight=-bc_w)
  return cfg


# a fine-tune of an accepted policy under a fresh critic: small fixed step (the adaptive one rises x1.5 per quiet iteration while the actor is
# frozen), little entropy push (std grew 0.18 -> 0.22 in LFJ1's first 60 it)
YsTrioLfRlCfg = replace(MicroduckRlCfg, experiment_name="ys_trio_lf", obs_groups={"actor": ("turner",), "critic": ("lf_critic",)},
                        algorithm=replace(MicroduckRlCfg.algorithm, learning_rate=float(os.environ.get("YS_LF_LR", "1e-4")), schedule="fixed",
                                          entropy_coef=float(os.environ.get("YS_LF_ENT", "0.002"))))


class YsTrioLfRunner(MicroduckOnPolicyRunner):
  """F runs the live actor (mirrored, deterministic); `load` warm-starts the actor only (the critic's input differs)."""

  def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
    super().__init__(env, train_cfg, log_dir, device, **kwargs)
    actor = self.alg.actor
    term = env.unwrapped.action_manager.get_term("partner_joint_pos")
    if os.environ.get("YS_LF_LIVE", "1") == "1":
      term._actor = lambda x: actor(TensorDict({"turner": x}, batch_size=[x.shape[0]]))
    print("[ys trio-lf] F -> live actor; J frozen:", J_CKPT)
    # LFJ1: with the critic fresh, the first updates wrecked rope14 (episodes 1000 -> 70 steps by it 3, turners down). The actor waits
    # YS_LF_WARM updates while the critic learns.
    warm, upd, n = int(os.environ.get("YS_LF_WARM", "20")), self.alg.update, [0]

    def update(*a, **k):
      actor.requires_grad_(n[0] >= warm); n[0] += 1
      if os.environ.get("YS_LF_STD_FIX") == "1":  # LFJ3: std 0.18 -> 0.24 and falls x10 by it 100
        actor.distribution.std_param.requires_grad_(False)
      return upd(*a, **k)
    self.alg.update = update

  def load(self, path, load_optimizer=False, map_location=None):
    d = torch.load(path, map_location=self.device, weights_only=False)
    self.alg.actor.load_state_dict(d["actor_state_dict"])
    nz = getattr(self.alg.actor, "obs_normalizer", None)
    if nz is not None and hasattr(nz, "until"):  # LFJ3/4: blow-up steps in J's scene (body spin of hundreds of rad/s) inflated
      nz.until = int(nz.count)  # base_ang_vel's std x100 by it 100 and the turners fell; rope14's statistics are kept as they are
    print(f"[ys trio-lf] actor warm-started from {path} (critic fresh)")
    return d.get("infos")
