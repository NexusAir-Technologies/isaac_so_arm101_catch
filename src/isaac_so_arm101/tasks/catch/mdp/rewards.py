# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject, Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def ball_caught(
    env: ManagerBasedRLEnv,
    threshold: float = 0.08,
    vel_threshold: float = 0.5,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """[稀疏大奖励] 球被夹爪接住 (距离近 + 速度低)."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    body_names = robot_cfg.body_names
    ee_pos = robot.data.body_pos_w[:, robot.body_indices[body_names[0]], :]
    ball_pos = ball.data.root_pos_w[:, :3]
    ball_vel = ball.data.root_lin_vel_w[:, :3]

    dist = torch.norm(ee_pos - ball_pos, dim=1)
    speed = torch.norm(ball_vel, dim=1)

    caught = (dist < threshold) & (speed < vel_threshold)
    return caught.float()


def ee_ball_distance(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """[密集 shaping] 末端与球的距离惩罚."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    body_names = robot_cfg.body_names
    ee_pos = robot.data.body_pos_w[:, robot.body_indices[body_names[0]], :]
    ball_pos = ball.data.root_pos_w[:, :3]
    dist = torch.norm(ee_pos - ball_pos, dim=1)
    return dist


def ee_ball_distance_tanh(
    env: ManagerBasedRLEnv,
    std: float = 0.2,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """[密集 shaping] 末端与球的距离 (tanh 缩放到 0~1, 越小越好)."""
    dist = ee_ball_distance(env, robot_cfg, ball_cfg)
    return 1 - torch.tanh(dist / std)


def ee_velocity_toward_ball(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """[奖励/惩罚] 末端朝向球的运动速度分量."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    body_names = robot_cfg.body_names
    body_idx = robot.body_indices[body_names[0]]
    ee_pos = robot.data.body_pos_w[:, body_idx, :]
    ee_vel = robot.data.body_lin_vel_w[:, body_idx, :]
    ball_pos = ball.data.root_pos_w[:, :3]

    dir_to_ball = ball_pos - ee_pos
    dir_norm = torch.norm(dir_to_ball, dim=1, keepdim=True)
    dir_to_ball = dir_to_ball / (dir_norm + 1e-8)

    vel_toward = torch.sum(ee_vel * dir_to_ball, dim=1)
    # 用 sigmoid 把速度映射到 (0,1), 正向运动给正奖励
    return torch.sigmoid(vel_toward * 2.0)
