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


def ball_hit_ground(
    env: ManagerBasedRLEnv,
    min_height: float = 0.02,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球落地终止."""
    ball: RigidObject = env.scene[ball_cfg.name]
    return ball.data.root_pos_w[:, 2] < min_height


def ball_out_of_bounds(
    env: ManagerBasedRLEnv,
    x_range: tuple = (-0.5, 1.0),
    y_range: tuple = (-0.5, 0.5),
    z_max: float = 1.0,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """球超出范围终止."""
    ball: RigidObject = env.scene[ball_cfg.name]
    pos = ball.data.root_pos_w
    out_x = (pos[:, 0] < x_range[0]) | (pos[:, 0] > x_range[1])
    out_y = (pos[:, 1] < y_range[0]) | (pos[:, 1] > y_range[1])
    out_z = pos[:, 2] > z_max
    return out_x | out_y | out_z


def ball_caught_termination(
    env: ManagerBasedRLEnv,
    threshold: float = 0.08,
    vel_threshold: float = 0.5,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["gripper_link"]),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """接到球成功终止."""
    robot: Articulation = env.scene[robot_cfg.name]
    ball: RigidObject = env.scene[ball_cfg.name]
    body_names = robot_cfg.body_names
    ee_pos = robot.data.body_pos_w[:, robot.body_indices[body_names[0]], :]
    ball_pos = ball.data.root_pos_w[:, :3]
    ball_vel = ball.data.root_lin_vel_w[:, :3]

    dist = torch.norm(ee_pos - ball_pos, dim=1)
    speed = torch.norm(ball_vel, dim=1)

    return (dist < threshold) & (speed < vel_threshold)
