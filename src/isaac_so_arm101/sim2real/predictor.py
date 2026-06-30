# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sim2Real utilities for the SO-ARM101 catch task."""


class BallisticPredictor:
    """解析法弹道预测器.

    基于球当前的位置和速度，用物理方程预测未来轨迹和落点。
    独立于 RL 策略，在推理时外挂运行。
    """

    def __init__(self, gravity: float = 9.81, dt: float = 0.01):
        self.gravity = gravity
        self.dt = dt

    def predict(
        self,
        ball_pos,
        ball_vel,
        horizon: int = 50,
    ):
        """预测未来 N 步的球轨迹.

        Args:
            ball_pos: (x, y, z) 当前位置
            ball_vel: (vx, vy, vz) 当前速度
            horizon: 预测步数

        Returns:
            trajectory: [(x, y, z), ...] 预测轨迹点列表
        """
        import numpy as np

        pos = np.array(ball_pos, dtype=float)
        vel = np.array(ball_vel, dtype=float)
        gravity = np.array([0.0, 0.0, -self.gravity])
        trajectory = []

        for _ in range(horizon):
            vel += gravity * self.dt
            pos += vel * self.dt
            if pos[2] <= 0.0:  # 触地停止
                pos[2] = 0.0
                trajectory.append(pos.copy())
                break
            trajectory.append(pos.copy())

        return trajectory

    def get_landing_point(self, ball_pos, ball_vel):
        """计算球落点 (地面接触点)."""
        traj = self.predict(ball_pos, ball_vel, horizon=200)
        return traj[-1] if traj else ball_pos

    def get_time_to_impact(self, ball_pos, ball_vel):
        """预估剩余飞行时间 (秒)."""
        import numpy as np

        z, vz = ball_pos[2], ball_vel[2]
        if vz >= 0 and z <= 0.01:
            return 0.0
        # 从 z 轴运动方程求解: z + vz*t - 0.5*g*t^2 = 0
        a = -0.5 * self.gravity
        b = vz
        c = z
        disc = b * b - 4 * a * c
        if disc < 0:
            return 999.0
        t1 = (-b + np.sqrt(disc)) / (2 * a)
        t2 = (-b - np.sqrt(disc)) / (2 * a)
        t = max(t1, t2)
        return max(t, 0.0)

    def get_future_position_at(self, ball_pos, ball_vel, t: float):
        """计算 t 秒后的球位置."""
        import numpy as np

        pos = np.array(ball_pos, dtype=float)
        vel = np.array(ball_vel, dtype=float)
        # p(t) = p0 + v0*t + 0.5*g*t^2
        pos += vel * t
        pos[2] -= 0.5 * self.gravity * t * t
        pos[2] = max(pos[2], 0.0)
        return pos
