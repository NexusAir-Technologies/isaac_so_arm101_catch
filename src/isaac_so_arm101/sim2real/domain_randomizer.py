# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Domain randomization configuration for sim2real transfer.

在训练时随机化物理参数，使策略对真实世界的变化更鲁棒。
"""


# 训练时注入的域随机化参数范围
DOMAIN_RANDOMIZATION_RANGES = {
    # 球物理属性
    "ball": {
        "mass": (0.019, 0.035),  # 乒乓球质量 ±30%
        "radius_scale": (0.8, 1.2),  # 球大小 ±20%
    },
    # 关节属性
    "robot": {
        "joint_stiffness": (0.7, 1.3),  # 关节刚度 ±30%
        "joint_damping": (0.5, 1.5),  # 关节阻尼 ±50%
    },
    # 物理引擎
    "physics": {
        "gravity": (9.5, 10.2),  # 重力 ±5%
        "friction": (0.2, 1.0),  # 摩擦力系数
        "restitution": (0.6, 0.95),  # 弹性系数
    },
    # 观测噪声
    "observation_noise": {
        "ball_position": 0.03,  # 球位置噪声 (m)
        "ball_velocity": 0.05,  # 球速度噪声 (m/s)
        "joint_position": 0.01,  # 关节位置噪声 (rad)
    },
    # 动作延迟 (模拟通讯和电机延迟)
    "action": {
        "latency_steps": (0, 3),  # 动作延迟步数
    },
}
