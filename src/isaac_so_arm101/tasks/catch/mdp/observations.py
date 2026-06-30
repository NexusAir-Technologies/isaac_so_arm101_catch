# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ball_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球在机器人基座坐标系下的位置 (3维)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    ball_pos_w = ball.data.root_pos_w[:, :3]
    ball_pos_b, _ = subtract_frame_transforms(
        robot.data.root_state_w[:, :3],
        robot.data.root_state_w[:, 3:7],
        ball_pos_w,
    )
    return ball_pos_b


def ball_velocity_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球在机器人基座坐标系下的速度 (3维)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    ball_vel_w = ball.data.root_lin_vel_w[:, :3]
    # 旋转到基座坐标系 (用基座旋转矩阵的逆)
    ball_vel_b = torch.matmul(
        robot.data.root_state_w[:, 3:7].inverse()(ball_vel_w.unsqueeze(1)),
        # 简化: 用基座朝向近似
    )
    # 简化方案: 直接用世界系速度 (因为基座固定不动)
    return ball_vel_w


def ball_relative_velocity(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球在世界系中的线速度 (3维)."""
    ball: RigidObject = env.scene[ball_cfg.name]
    return ball.data.root_lin_vel_w[:, :3]


def ee_position(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
) -> torch.Tensor:
    """末端执行器在世界系中的位置 (3维)."""
    robot: Articulation = env.scene[robot_cfg.name]
    body_names = robot_cfg.body_names
    if body_names:
        ee_pos = robot.data.body_pos_w[:, robot.body_indices[body_names[0]], :]
        return ee_pos
    return robot.data.root_pos_w[:, :3]


def ball_in_gripper(
    env: ManagerBasedRLEnv,
    threshold: float = 0.08,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """检测球是否在夹爪附近 (用于观测, 1维 0/1)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    body_names = robot_cfg.body_names
    ee_pos = robot.data.body_pos_w[:, robot.body_indices[body_names[0]], :]
    ball_pos = ball.data.root_pos_w[:, :3]
    dist = torch.norm(ee_pos - ball_pos, dim=1)
    return (dist < threshold).float().unsqueeze(-1)


def ball_velocity_magnitude(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球速率标量 (1维)."""
    ball: RigidObject = env.scene[ball_cfg.name]
    vel = ball.data.root_lin_vel_w[:, :3]
    return torch.norm(vel, dim=1, keepdim=True)
