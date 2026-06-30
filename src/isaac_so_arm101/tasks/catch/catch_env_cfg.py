# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import (
    FrameTransformerCfg,
    OffsetCfg,
)
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.markers.config import FRAME_MARKER_CFG

from . import mdp as catch_mdp


##
# Scene definition
##


@configclass
class CatchSceneCfg(InteractiveSceneCfg):
    """Configuration for the catch scene with a robotic arm and a ball."""

    # ground
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    # table
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.55, 0.0, 0.0), rot=(0.70711, 0.0, 0.0, 0.70711)
        ),
    )

    # robot: will be populated by agent env cfg
    robot: ArticulationCfg = MISSING

    # end-effector sensor: will be populated by agent env cfg
    ee_frame: FrameTransformerCfg = MISSING

    # ball
    ball: RigidObjectCfg = MISSING

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    arm_action: ActionTerm = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # robot state
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))

        # ball state
        ball_position = ObsTerm(
            func=catch_mdp.ball_position_in_robot_root_frame,
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )
        ball_velocity = ObsTerm(
            func=catch_mdp.ball_relative_velocity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        # end-effector
        ee_position = ObsTerm(func=catch_mdp.ee_position)

        # actions
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset robot joints at episode start
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )

    # reset ball to initial state
    reset_ball = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (0.2, 0.5),
                "y": (-0.2, 0.2),
                "z": (0.4, 0.6),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("ball"),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # sparse reward for catching
    ball_caught = RewTerm(
        func=catch_mdp.ball_caught,
        weight=10.0,
        params={
            "threshold": 0.08,
            "vel_threshold": 0.5,
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper_link"]),
        },
    )

    # dense shaping: distance to ball
    ee_ball_distance = RewTerm(
        func=catch_mdp.ee_ball_distance_tanh,
        weight=1.0,
        params={
            "std": 0.2,
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper_link"]),
        },
    )

    # reward moving toward ball
    ee_toward_ball = RewTerm(
        func=catch_mdp.ee_velocity_toward_ball,
        weight=0.5,
        params={
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper_link"]),
        },
    )

    # action penalty
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.001)

    # joint velocity penalty
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    ball_ground = DoneTerm(
        func=catch_mdp.ball_hit_ground,
        params={"min_height": 0.02},
    )

    ball_out = DoneTerm(
        func=catch_mdp.ball_out_of_bounds,
        params={
            "x_range": (-0.5, 1.0),
            "y_range": (-0.5, 0.5),
            "z_max": 1.0,
        },
    )

    caught = DoneTerm(
        func=catch_mdp.ball_caught_termination,
        params={
            "threshold": 0.08,
            "vel_threshold": 0.5,
            "robot_cfg": SceneEntityCfg("robot", body_names=["gripper_link"]),
        },
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -0.005, "num_steps": 4500},
    )

    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 4500},
    )


##
# Environment configuration
##


@configclass
class CatchEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the SO-ARM101 ball catch environment."""

    # Scene settings
    scene: CatchSceneCfg = CatchSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 4.0  # ball flight time ~2-3s
        self.viewer.eye = (2.5, 2.5, 1.5)
        # simulation settings
        self.sim.dt = 1.0 / 60.0
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.friction_correlation_distance = 0.00625
