"""ys personal: 7-48 small-move ("nudge") skill on the velocity recipe, resumed from full2500.

Why: the turners' last placement step needs moves of a few mm / degrees, and velstand, alpha_walking and full2500
do not step on commands under ~0.1 m/s / 0.1 rad/s (STAGES-ys.md 7-48). Here the twist slots carry a P controller
of a pose goal in the body frame, [K_XY ex, K_XY ey, K_YAW eyaw] clipped to small speeds (what the walk-out sends
from the camera), and the reward pays standing ON the goal (mm / deg Gaussians), so the policy has to take small
steps and stop on the spot. The obs layout (61-D) is the velocity one: the ONNX drops into the walk-out.
"""

import math
from dataclasses import dataclass, replace

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

K_XY, K_YAW = 2.0, 2.0  # 1/s: the walk-out's gains
V_MAX, W_MAX = 0.1, 0.3  # m/s, rad/s caps
GOAL = (0.08, 0.04, 0.35)  # m, m, rad: each goal drawn uniform +- this in the body frame (x, y, yaw)
GOAL_ON = 0.6  # each component non-zero with this chance (pure moves, pure turns, mixes)
HOLD_PROB = 0.25  # zero goal: stand still where you are
COARSE_STD, FINE_STD = (0.03, 0.10), (0.005, 0.03)  # (m, rad)
DONE = (0.003, math.radians(1.5))  # nudge2: inside this the command latches to exactly zero for the rest of the goal (as the walk-out does)
READY_STD = 0.1  # rad: joints vs default while latched (the stance rope14 / velstand start from)


class NudgeCommand(microduck_mdp.VelocityCommandCommandOnly):
  """Twist command = P controller of a world-fixed pose goal, resampled every 4-6 s."""

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.goal = torch.zeros(self.num_envs, 3, device=self.device)  # world x, y, heading
    self.delta = torch.zeros(self.num_envs, 3, device=self.device)  # the drawn goal, body frame, anchored on the next update
    self.pending = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)  # (right after a reset the pose data is stale)
    self.latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # nudge2: goal reached, command zero until the next goal
    self.metrics["goal_err_mm"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["goal_err_deg"] = torch.zeros(self.num_envs, device=self.device)

  def error_b(self):
    """(ex, ey, eyaw): the goal in the body frame (m, m, rad)."""
    h = self.robot.data.heading_w; d = self.goal[:, :2] - self.robot.data.root_link_pos_w[:, :2]; c, s = h.cos(), h.sin()
    return c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap_to_pi(self.goal[:, 2] - h)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    ex, ey, ez = self.error_b()  # the finished goal's final error (not right after a reset: the goal is stale)
    live = env_ids[self._env.episode_length_buf[env_ids] > 0]
    self.metrics["goal_err_mm"][live] = 1000 * torch.sqrt(ex[live] ** 2 + ey[live] ** 2)
    self.metrics["goal_err_deg"][live] = torch.rad2deg(ez[live].abs())
    n = len(env_ids)
    d = (2 * torch.rand(n, 3, device=self.device) - 1) * torch.tensor(GOAL, device=self.device)
    d = d * (torch.rand(n, 3, device=self.device) < GOAL_ON).float()
    d[torch.rand(n, device=self.device) < HOLD_PROB] = 0.0
    self.delta[env_ids] = d; self.pending[env_ids] = True; self.vel_command_b[env_ids] = 0.0; self.latched[env_ids] = False
    for f in (self.is_standing_env, self.is_heading_env, self.is_world_env, self.is_forward_env):
      f[env_ids] = False

  def _update_command(self) -> None:
    if self.pending.any():  # anchor the drawn goals on the current pose
      i = self.pending.nonzero()[:, 0]; d = self.delta[i]
      h = self.robot.data.heading_w[i]; c, s = h.cos(), h.sin(); p = self.robot.data.root_link_pos_w[i, :2]
      self.goal[i] = torch.stack([p[:, 0] + c * d[:, 0] - s * d[:, 1], p[:, 1] + s * d[:, 0] + c * d[:, 1], h + d[:, 2]], 1)
      self.pending[i] = False
    ex, ey, ez = self.error_b()
    self.vel_command_b[:] = torch.stack([(K_XY * ex).clamp(-V_MAX, V_MAX), (K_XY * ey).clamp(-V_MAX, V_MAX), (K_YAW * ez).clamp(-W_MAX, W_MAX)], 1)
    if self.cfg.latch:
      still = (self.robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1) < 0.02) & (self.robot.data.root_link_ang_vel_w[:, 2].abs() < 0.1)  # as the walk-out's look
      self.latched |= (torch.sqrt(ex ** 2 + ey ** 2) < DONE[0]) & (ez.abs() < DONE[1]) & still & ~self.pending
      self.vel_command_b[self.latched] = 0.0


@dataclass(kw_only=True)
class NudgeCommandCfg(microduck_mdp.VelocityCommandCommandOnlyCfg):
  latch: bool = False  # a field: the train CLI rebuilds cfgs from their fields

  def build(self, env):
    return NudgeCommand(self, env)


def nudge_on_goal(env: ManagerBasedRlEnv, command_name: str, std: tuple) -> torch.Tensor:
  """Standing on the goal: exp(-(pos err / std)^2) * exp(-(yaw err / std)^2) (multiplicative: both must be right)."""
  ex, ey, ez = env.command_manager.get_term(command_name).error_b()
  return torch.exp(-(ex ** 2 + ey ** 2) / std[0] ** 2) * torch.exp(-(ez ** 2) / std[1] ** 2)


def stand_ready(env: ManagerBasedRlEnv, command_name: str, std: float) -> torch.Tensor:
  """While the goal is latched: exp(-mean (joint - default)^2 / std^2) over the actuated joints (legs and head back to the standing stance)."""
  r = env.scene["robot"]; ji = [i for i, n in enumerate(r.joint_names) if not n.startswith("passive")]
  e = ((r.data.joint_pos - r.data.default_joint_pos)[:, ji] ** 2).mean(-1)
  return torch.exp(-e / std ** 2) * env.command_manager.get_term(command_name).latched.float()


def make_ys_nudge_env_cfg(play: bool = False, latch: bool = False):
  cfg = make_microduck_velocity_env_cfg(play=play)
  cfg.commands["twist"] = NudgeCommandCfg(**{k: v for k, v in vars(cfg.commands["twist"]).items()})
  cfg.commands["twist"].resampling_time_range = (4.0, 6.0)
  cfg.curriculum.pop("standing_envs")  # rel_standing_envs is unused (hold goals instead)
  cfg.rewards["nudge_coarse"] = RewardTermCfg(func=nudge_on_goal, weight=1.0, params={"command_name": "twist", "std": COARSE_STD})
  cfg.rewards["nudge_fine"] = RewardTermCfg(func=nudge_on_goal, weight=2.0, params={"command_name": "twist", "std": FINE_STD})
  if latch:  # nudge2 (7-48): nudge1 ended the walk-out in a split stance, neck pitched -0.4 rad, and rope14 turned worse from it
    cfg.commands["twist"].latch = True
    cfg.rewards["stand_ready"] = RewardTermCfg(func=stand_ready, weight=2.0, params={"command_name": "twist", "std": READY_STD})
  return cfg


YsNudgeRlCfg = replace(MicroduckRlCfg, experiment_name="ys_nudge")
