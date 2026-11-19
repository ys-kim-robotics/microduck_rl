from mjlab_microduck.train_hook import maybe_init_checkpoint, maybe_submit_to_hf_jobs

# `train <task> ... --hf-jobs` submits to HF Jobs and exits here, before any
# of the cfg imports below: this module is what mjlab's plugin loader pulls
# in, and it is the only train path no install order can take from us (see
# train_hook.py). A no-op without the flag.
maybe_submit_to_hf_jobs()
# `--init-checkpoint <path | hf://bundle>`: resume/warm-start from a shared training bundle
# (checkpoints.py, docs/training_checkpoints.md). A no-op without the flag.
maybe_init_checkpoint()

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_velstand_env_cfg import (
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)
from .microduck_ground_pick_env_cfg import (
    make_microduck_ground_pick_env_cfg,
    MicroduckGroundPickRlCfg,
)
from .microduck_ball_kick_env_cfg import (
    make_microduck_ball_kick_env_cfg,
    MicroduckBallKickRlCfg,
)
from .microduck_sitstand_env_cfg import (
    make_microduck_sitstand_env_cfg,
    MicroduckSitStandRlCfg,
)
from .microduck_velocity_rollers_env_cfg import (
    make_microduck_velocity_rollers_env_cfg,
    MicroduckRollersRlCfg,
)
from .microduck_velocity_swizzle_env_cfg import (
    make_microduck_velocity_swizzle_env_cfg,
    MicroduckSwizzleRlCfg,
)
from .microduck_roller_crouch_env_cfg import (
    make_microduck_roller_crouch_env_cfg,
    MicroduckRollerCrouchRlCfg,
)
from .microduck_roller_slope_env_cfg import (
    make_microduck_roller_slope_env_cfg,
    MicroduckRollerSlopeRlCfg,
)
from .microduck_roller_standup_env_cfg import (
    make_microduck_roller_standup_env_cfg,
    MicroduckRollerStandUpRlCfg,
)
from .microduck_spin_env_cfg import (
    make_microduck_spin_env_cfg,
    MicroduckSpinRlCfg,
)
from .microduck_roulade_env_cfg import (
    make_microduck_roulade_env_cfg,
    MicroduckRouladeRlCfg,
)
from .backlash import make_backlash_variant

# Standard velocity task
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Rough-MicroDuck",
    env_cfg=make_microduck_velocity_env_cfg(rough=True),
    play_env_cfg=make_microduck_velocity_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# VelStand — walking + fall recovery + body pose control in one policy.
register_mjlab_task(
    task_id="Mjlab-VelStand-Flat-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-MicroDuck",
    env_cfg=make_microduck_velstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_velstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckVelStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Stand-up task — robot starts inverted (lying on back) and must stand up
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(),
    play_env_cfg=make_microduck_standup_env_cfg(play=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-StandUp-Rough-MicroDuck",
    env_cfg=make_microduck_standup_env_cfg(rough=True),
    play_env_cfg=make_microduck_standup_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# SitStand task — commanded sit ↔ stand in one policy, gently, head commandable
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-SitStand-Rough-MicroDuck",
    env_cfg=make_microduck_sitstand_env_cfg(rough=True),
    play_env_cfg=make_microduck_sitstand_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckSitStandRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Ground-pick task — crouch, touch the ground with the mouth tip, return to stand
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# BallKick task — kick a 70mm/15g ball forward hard with the right foot from a
# standing start (flat terrain only — a ball on rough terrain is another task).
register_mjlab_task(
    task_id="Mjlab-BallKick-Flat-MicroDuck",
    env_cfg=make_microduck_ball_kick_env_cfg(),
    play_env_cfg=make_microduck_ball_kick_env_cfg(play=True),
    rl_cfg=MicroduckBallKickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-GroundPick-Rough-MicroDuck",
    env_cfg=make_microduck_ground_pick_env_cfg(rough=True),
    play_env_cfg=make_microduck_ground_pick_env_cfg(play=True, rough=True),
    rl_cfg=MicroduckGroundPickRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller skate velocity task (passive-wheel model; historical task id kept)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-MicroDuck-Rollers",
    env_cfg=make_microduck_velocity_rollers_env_cfg(),
    play_env_cfg=make_microduck_velocity_rollers_env_cfg(play=True),
    rl_cfg=MicroduckRollersRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller SWIZZLE task — clean classic swizzle (symmetric, feet grounded).
register_mjlab_task(
    task_id="Mjlab-Velocity-Swizzle-MicroDuck",
    env_cfg=make_microduck_velocity_swizzle_env_cfg(),
    play_env_cfg=make_microduck_velocity_swizzle_env_cfg(play=True),
    rl_cfg=MicroduckSwizzleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerCrouch-Flat-MicroDuck",
    env_cfg=make_microduck_roller_crouch_env_cfg(),
    play_env_cfg=make_microduck_roller_crouch_env_cfg(play=True),
    rl_cfg=MicroduckRollerCrouchRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-RollerSlope-Flat-MicroDuck",
    env_cfg=make_microduck_roller_slope_env_cfg(),
    play_env_cfg=make_microduck_roller_slope_env_cfg(play=True),
    rl_cfg=MicroduckRollerSlopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roller STANDUP — se relever sur rollers (policy dédiée, départ au sol).
register_mjlab_task(
    task_id="Mjlab-RollerStandUp-Flat-MicroDuck",
    env_cfg=make_microduck_roller_standup_env_cfg(),
    play_env_cfg=make_microduck_roller_standup_env_cfg(play=True),
    rl_cfg=MicroduckRollerStandUpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Spin task — rotation rapide sur place, sur rollers (slot ground-pick).
register_mjlab_task(
    task_id="Mjlab-Spin-Flat-MicroDuck",
    env_cfg=make_microduck_spin_env_cfg(),
    play_env_cfg=make_microduck_spin_env_cfg(play=True),
    rl_cfg=MicroduckSpinRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Roulade — forward roll over the flat head top, land back on the feet.
register_mjlab_task(
    task_id="Mjlab-Roulade-Flat-MicroDuck",
    env_cfg=make_microduck_roulade_env_cfg(),
    play_env_cfg=make_microduck_roulade_env_cfg(play=True),
    rl_cfg=MicroduckRouladeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# Backlash variants — ±1° serial gear play per servo + encoder-through-backlash
# actuator feedback and joint obs (see tasks/backlash.py). Each family keeps its
# base task's collision model: Velocity → robot_walk_backlash.xml,
# VelStand → robot_allcollisions_backlash.xml, StandUp → robot_groundcontact_backlash.xml. Obs/action dims are
# unchanged vs the base tasks.
from mjlab_microduck.robot.microduck_constants import (
    MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
    MICRODUCK_BACKLASH_ROBOT_CFG,
    MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG,
    MICRODUCK_WALK_BACKLASH_ROBOT_CFG,
)

# (task_id, make_fn, make_kwargs, rl_cfg, backlash robot cfg). Task ids mirror
# the base ids with "-Backlash" inserted. Walk-model tasks get the walk
# backlash robot, roller tasks the wheels+backlash robot, the rest the
# groundcontact backlash robot — same model as their base task in each case.
_BL_GROUNDCONTACT = MICRODUCK_BACKLASH_ROBOT_CFG
_BL_WALK = MICRODUCK_WALK_BACKLASH_ROBOT_CFG
_BL_ROLLERS = MICRODUCK_ROLLERS_BACKLASH_ROBOT_CFG
_BL_ALLCOLLISIONS = MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG
_BACKLASH_TASKS = (
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-Velocity-Rough-Backlash-MicroDuck", make_microduck_velocity_env_cfg, {"rough": True}, MicroduckRlCfg, _BL_WALK),
    ("Mjlab-VelStand-Flat-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-VelStand-Rough-Backlash-MicroDuck", make_microduck_velstand_env_cfg, {"rough": True}, MicroduckVelStandRlCfg, _BL_ALLCOLLISIONS),
    ("Mjlab-StandUp-Flat-Backlash-MicroDuck", make_microduck_standup_env_cfg, {}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-StandUp-Rough-Backlash-MicroDuck", make_microduck_standup_env_cfg, {"rough": True}, MicroduckStandUpRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Flat-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-SitStand-Rough-Backlash-MicroDuck", make_microduck_sitstand_env_cfg, {"rough": True}, MicroduckSitStandRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Flat-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-GroundPick-Rough-Backlash-MicroDuck", make_microduck_ground_pick_env_cfg, {"rough": True}, MicroduckGroundPickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-BallKick-Flat-Backlash-MicroDuck", make_microduck_ball_kick_env_cfg, {}, MicroduckBallKickRlCfg, _BL_GROUNDCONTACT),
    ("Mjlab-Velocity-Flat-Backlash-MicroDuck-Rollers", make_microduck_velocity_rollers_env_cfg, {}, MicroduckRollersRlCfg, _BL_ROLLERS),
    ("Mjlab-Velocity-Swizzle-Backlash-MicroDuck", make_microduck_velocity_swizzle_env_cfg, {}, MicroduckSwizzleRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerCrouch-Flat-Backlash-MicroDuck", make_microduck_roller_crouch_env_cfg, {}, MicroduckRollerCrouchRlCfg, _BL_ROLLERS),
    ("Mjlab-RollerSlope-Flat-Backlash-MicroDuck", make_microduck_roller_slope_env_cfg, {}, MicroduckRollerSlopeRlCfg, _BL_ROLLERS),
)
for _task_id, _make_cfg, _kw, _rl_cfg, _robot_cfg in _BACKLASH_TASKS:
    register_mjlab_task(
        task_id=_task_id,
        env_cfg=make_backlash_variant(_make_cfg(**_kw), _robot_cfg),
        play_env_cfg=make_backlash_variant(_make_cfg(play=True, **_kw), _robot_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=MicroduckOnPolicyRunner,
    )

# ys personal: stage 4b head circle (STAGES-ys.md)
from .ys_head_circle_env_cfg import YsHeadCircleRlCfg, make_ys_head_circle_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsHeadCircle-Flat-MicroDuck",
    env_cfg=make_ys_head_circle_env_cfg(),
    play_env_cfg=make_ys_head_circle_env_cfg(play=True),
    rl_cfg=YsHeadCircleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsHeadCircleTip-Flat-MicroDuck",
    env_cfg=make_ys_head_circle_env_cfg(tip_space=True),
    play_env_cfg=make_ys_head_circle_env_cfg(play=True, tip_space=True),
    rl_cfg=YsHeadCircleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsHeadCircleTipLoad-Flat-MicroDuck",
    env_cfg=make_ys_head_circle_env_cfg(tip_space=True, tip_load=True),
    play_env_cfg=make_ys_head_circle_env_cfg(play=True, tip_space=True, tip_load=True),
    rl_cfg=YsHeadCircleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsBodyCircle-Flat-MicroDuck",
    env_cfg=make_ys_head_circle_env_cfg(tip_space=True, tip_load=True, whole_body=True),
    play_env_cfg=make_ys_head_circle_env_cfg(play=True, tip_space=True, tip_load=True, whole_body=True),
    rl_cfg=YsHeadCircleRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import YsRopeRlCfg, make_ys_rope_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRope-Flat-MicroDuck",
    env_cfg=make_ys_rope_env_cfg(),
    play_env_cfg=make_ys_rope_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import make_ys_rope_bob_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeBob-Flat-MicroDuck",
    env_cfg=make_ys_rope_bob_env_cfg(),
    play_env_cfg=make_ys_rope_bob_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeLoop-Flat-MicroDuck",
    env_cfg=make_ys_rope_bob_env_cfg(loop=True),
    play_env_cfg=make_ys_rope_bob_env_cfg(play=True, loop=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeStay-Flat-MicroDuck",
    env_cfg=make_ys_rope_bob_env_cfg(stay=True),
    play_env_cfg=make_ys_rope_bob_env_cfg(play=True, stay=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeBoth-Flat-MicroDuck",
    env_cfg=make_ys_rope_bob_env_cfg(stay=True, reverse=True),
    play_env_cfg=make_ys_rope_bob_env_cfg(play=True, stay=True, reverse=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import make_ys_rope_partner_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopePartner-Flat-MicroDuck",
    env_cfg=make_ys_rope_partner_env_cfg(),
    play_env_cfg=make_ys_rope_partner_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import make_ys_rope_lock_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeLock-Flat-MicroDuck",
    env_cfg=make_ys_rope_lock_env_cfg(),
    play_env_cfg=make_ys_rope_lock_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import make_ys_rope_soft_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeSoft-Flat-MicroDuck",
    env_cfg=make_ys_rope_soft_env_cfg(),
    play_env_cfg=make_ys_rope_soft_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_env_cfg import make_ys_rope_slack_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeSlack-Flat-MicroDuck",
    env_cfg=make_ys_rope_slack_env_cfg(),
    play_env_cfg=make_ys_rope_slack_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_duo_env_cfg import make_ys_rope_duo_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeDuo-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from mjlab_microduck.tasks.ys_rope_duo_env_cfg import YsSelfPlayRunner  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeSelf-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeSelfNoisy-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(stochastic=True),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, stochastic=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeSelfBob-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(bob=2.0),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, bob=2.0),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeSelfShort-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsRopeSelfBobShort-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(bob=2.0, span=0.60),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, bob=2.0, span=0.60),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(  # 7.2 rope16: rope14 + handle-circle centre 5 cm lower (214 -> 164 mm)
    task_id="Mjlab-YsRope16-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, axis_z=0.164),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, axis_z=0.164),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(  # 7-38 LF2: rope14 + keep its 20 g stem-to-stem distance on the trio's circle (half the draws); train with YS_ROPE_DR
    task_id="Mjlab-YsRopeLF2-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, sep_w=2.0, trio_frac=0.5),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, sep_w=2.0, trio_frac=0.5),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(  # 7-39 LF3 (3-a): LF2 + the rope's mass in the L·F input (twist vx slot, 20 g = 0); train with YS_ROPE_DR
    task_id="Mjlab-YsRopeLF3-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(  # 7-40 LF4: LF3's mass input, the rope's timing paid directly (rope_timing) instead of handle_sep; train with YS_ROPE_DR
    task_id="Mjlab-YsRopeLF4-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, time_w=2.0, trio_frac=0.5, mass_in=True),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, time_w=2.0, trio_frac=0.5, mass_in=True),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

register_mjlab_task(  # LFPLAN 1단계 LF5: LF3 + the rope's timing anchored to the command clock (rope_clock) + the full game's start ramp
    task_id="Mjlab-YsRopeLF5-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=2.0, start_ramp=1.0),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=2.0, start_ramp=1.0),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

for _id, _pw, _cw in (("LF6", 6.0, 4.0), ("LF6s", 12.0, 8.0)):  # LFPLAN 1단계 LF6: LF5 + the handle path pinned to rope14's 20 g one (two strengths)
  register_mjlab_task(
      task_id=f"Mjlab-YsRope{_id}-Flat-MicroDuck",
      env_cfg=make_ys_rope_duo_env_cfg(span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=_cw, start_ramp=1.0, path_w=_pw),
      play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=_cw, start_ramp=1.0, path_w=_pw),
      rl_cfg=YsRopeRlCfg,
      runner_cls=YsSelfPlayRunner,
  )

register_mjlab_task(  # 7-45 LF7: LF6s + the rope middle's path pinned to rope14's 20 g one (rope_path)
    task_id="Mjlab-YsRopeLF7-Flat-MicroDuck",
    env_cfg=make_ys_rope_duo_env_cfg(span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=8.0, start_ramp=1.0, path_w=12.0, rope_w=8.0),
    play_env_cfg=make_ys_rope_duo_env_cfg(play=True, span=0.60, sep_w=2.0, trio_frac=0.5, mass_in=True, clock_w=8.0, start_ramp=1.0, path_w=12.0, rope_w=8.0),
    rl_cfg=YsRopeRlCfg,
    runner_cls=YsSelfPlayRunner,
)

from .ys_jump_env_cfg import YsJumpRlCfg, make_ys_jump_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsJump-Flat-MicroDuck",
    env_cfg=make_ys_jump_env_cfg(),
    play_env_cfg=make_ys_jump_env_cfg(play=True),
    rl_cfg=YsJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from .ys_jump_env_cfg import YsSideJumpRlCfg, make_ys_side_jump_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsSideJump-Flat-MicroDuck",
    env_cfg=make_ys_side_jump_env_cfg(),
    play_env_cfg=make_ys_side_jump_env_cfg(play=True),
    rl_cfg=YsSideJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from .ys_jump_env_cfg import SIDE_OVERLAP_HALF_W, SIDE_SHORT_GAP

register_mjlab_task(
    task_id="Mjlab-YsSideJumpOverlap-Flat-MicroDuck",
    env_cfg=make_ys_side_jump_env_cfg(half_w=SIDE_OVERLAP_HALF_W, both=3.0),
    play_env_cfg=make_ys_side_jump_env_cfg(play=True, half_w=SIDE_OVERLAP_HALF_W, both=3.0),
    rl_cfg=YsSideJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsSideJumpGap-Flat-MicroDuck",
    env_cfg=make_ys_side_jump_env_cfg(gap=SIDE_SHORT_GAP),
    play_env_cfg=make_ys_side_jump_env_cfg(play=True, gap=SIDE_SHORT_GAP),
    rl_cfg=YsSideJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

from .ys_trio_env_cfg import YsTrioJumpRlCfg, make_ys_trio_jump_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsTrioJump-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsTrioJumpRand-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349),  # 20 deg
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsTrioJumpCam-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsTrioJumpCam2-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsTrioJumpCamOnly-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-4 (ys): trio6 + head_back; weight / tolerance per run from the env (default H1)
import os as _os
_hw, _ht = float(_os.environ.get("YS_HEAD_W", "0.5")), float(_os.environ.get("YS_HEAD_TOL", "0.015"))
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpHead-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-4 (2): + the leader's red ball on the jumper's tracker (head_back as the chosen stage-1 run)
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpBall-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, cam_age=bool(_os.environ.get("YS_AGE"))),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, cam_age=bool(_os.environ.get("YS_AGE"))),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-4 (3): follower turner synced to the frozen rope14 leader by watching its ball
from mjlab_microduck.tasks.ys_follow_env_cfg import make_ys_follow_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="Mjlab-YsRopeFollow-Flat-MicroDuck",
    env_cfg=make_ys_follow_env_cfg(sync_w=float(_os.environ.get("YS_SYNC_W", "2.0")), age=bool(_os.environ.get("YS_AGE"))),
    play_env_cfg=make_ys_follow_env_cfg(play=True, sync_w=float(_os.environ.get("YS_SYNC_W", "2.0")), age=bool(_os.environ.get("YS_AGE"))),
    rl_cfg=YsRopeRlCfg,  # experiment ys_rope (rope14 lives there too)
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-4 (integration): B1-style jumper, rope14 leader in FRONT (red ball, the duck the jumper watches), a 61-D
# follower (YS_FOLLOWER ckpt, default rope14) behind on a clock off by FOFF / a random +-60 deg
_fol = _os.environ.get("YS_FOLLOWER", "logs/rsl_rl/ys_rope/2026-11-03_23-03-17_rope14_short/model_19200.pt")
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpFollow-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, cam_age=bool(_os.environ.get("YS_AGE")), follower=_fol),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, cam_age=bool(_os.environ.get("YS_AGE")), follower=_fol),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-6: both turners start on the jumper's start sound (YS_BEAT_START=ear, default: a few deg off; random:
# anywhere in +-180 deg); the follower behind is rope14 on its own clock, corrected only by the jumper's
# left-landing beeps (ys_beat) once the jumper is in: no camera, its motion unchanged (beat_need: the camera
# added wobble, the beeps hold the clock against drift and skipped ticks). YS_BEAT_FOLLOWER=<F1> YS_BEAT_CAM=1:
# the camera follower F1 instead
# 7-45: the follower defaults to the leader's checkpoint (YS_TURNER_CKPT): L and F are one pair (7-41 / 7-44 ran a new L with a rope14 F)
_bfol = _os.environ.get("YS_BEAT_FOLLOWER", _os.environ.get("YS_TURNER_CKPT", "logs/rsl_rl/ys_rope/2026-11-03_23-03-17_rope14_short/model_19200.pt"))
_bcam = _os.environ.get("YS_BEAT_CAM", "0") == "1"
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpBeat-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, follower=_bfol, follower_off=3.1416, beat=True, follower_cam=_bcam, beat_start=_os.environ.get("YS_BEAT_START", "ear")),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, follower=_bfol, follower_off=3.1416, beat=True, follower_cam=_bcam, beat_start=_os.environ.get("YS_BEAT_START", "ear")),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-5 (1): YsTrioJumpBall + gaze (keep the leader's head in the camera's central band, YS_GAZE_W)
_gw = float(_os.environ.get("YS_GAZE_W", "0.5"))
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpGaze-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-9 (user 2026-11-06, walk-in): the jumper waits beside the rope and comes in on the leader's phase; warm from
# G1@12700 (YS_ENTER_FROM), whose actions anchor the in-place motion once it is at its spot (stay_g1, YS_ENTER_W)
_efrom = _os.environ.get("YS_ENTER_FROM", "logs/rsl_rl/ys_trio_jump/2026-11-06_09-15-55_G1/model_12700.pt")
_ew = float(_os.environ.get("YS_ENTER_W", "1.0"))
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpEnter-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=_ew),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=_ew),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-10 (user 2026-11-06, 2 (a)): YsTrioJumpBeat whose rope ends start in holders; the scenario (scripts/ys_trio_scn.py
# BEAT_PICK) bows both turners on a standing ONNX, moves each rope end from its holder to the beak, then starts rope14
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpBeatPick-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, follower=_bfol, follower_off=3.1416, beat=True, follower_cam=_bcam, beat_start=_os.environ.get("YS_BEAT_START", "ear"), pick=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, follower=_bfol, follower_off=3.1416, beat=True, follower_cam=_bcam, beat_start=_os.environ.get("YS_BEAT_START", "ear"), pick=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-9 E3 (user 2026-11-06 (a)(b)(c)): + hurry-in and first-passes-clear rewards, stay_g1 x3 also while waiting
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpEnter3-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=float(_os.environ.get("YS_ENTER_W3", "3.0")), enter3=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=float(_os.environ.get("YS_ENTER_W3", "3.0")), enter3=True),
    rl_cfg=YsTrioJumpRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-12 (3) (user 2026-11-07 evening): Enter3 + routed behavior cloning: settled at the spot -> E5 (YS_BC_EXPERT),
# waiting / running in -> the student's start (YS_BC_ANCHOR), the transition -> PPO alone (ys_trio_env_cfg.bc_gate)
from .ys_trio_env_cfg import YsTrioJumpBcRlCfg  # noqa: E402
register_mjlab_task(
    task_id="Mjlab-YsTrioJumpEnterBc-Flat-MicroDuck",
    env_cfg=make_ys_trio_jump_env_cfg(delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=float(_os.environ.get("YS_ENTER_W3", "3.0")), enter3=True, bc=True),
    play_env_cfg=make_ys_trio_jump_env_cfg(play=True, delta_half=0.349, cam_obs=True, rope_windows=True, no_clock=True, head_w=_hw, head_tol=_ht, clock_fade=0, ball_obs=True, gaze_w=_gw, enter=_efrom, enter_w=float(_os.environ.get("YS_ENTER_W3", "3.0")), enter3=True, bc=True),
    rl_cfg=YsTrioJumpBcRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

# stage 7-46 2단계 (user 2026-11-18): L·F learn inside J's training scene with J frozen (YS_LF_J_CKPT); rsl_rl sees the turner
from .ys_trio_lf_env_cfg import YsTrioLfRlCfg, YsTrioLfRunner, make_ys_trio_lf_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsTrioLF-Flat-MicroDuck",
    env_cfg=make_ys_trio_lf_env_cfg(),
    play_env_cfg=make_ys_trio_lf_env_cfg(play=True),
    rl_cfg=YsTrioLfRlCfg,
    runner_cls=YsTrioLfRunner,
)

# ys personal: 7-48 small-move ("nudge") skill for the walk-out's last placement (STAGES-ys.md)
from .ys_nudge_env_cfg import YsNudgeRlCfg, make_ys_nudge_env_cfg

register_mjlab_task(
    task_id="Mjlab-YsNudge-Flat-MicroDuck",
    env_cfg=make_ys_nudge_env_cfg(),
    play_env_cfg=make_ys_nudge_env_cfg(play=True),
    rl_cfg=YsNudgeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-YsNudgeLatch-Flat-MicroDuck",
    env_cfg=make_ys_nudge_env_cfg(latch=True),
    play_env_cfg=make_ys_nudge_env_cfg(play=True, latch=True),
    rl_cfg=YsNudgeRlCfg,
    runner_cls=MicroduckOnPolicyRunner,
)
