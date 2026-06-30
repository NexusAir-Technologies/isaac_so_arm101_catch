# Copyright (c) 2024-2025, LycheeAI Hub Contributors
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real robot bridge for deploying trained policy to physical SO-ARM101.

训练完成后:
  1. 从 checkpoint 导出 ONNX
  2. 连接真机 (串口 / ROS2)
  3. 外挂视觉追踪 + 弹道预测器
  4. 运行推理循环
"""

from pathlib import Path
from typing import Optional

import numpy as np
import torch


class RealRobotBridge:
    """真机推理桥接器.

    加载训练好的策略, 接收外部视觉输入, 输出关节指令.
    """

    def __init__(
        self,
        policy_path: str,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.policy = self._load_policy(policy_path)

    def _load_policy(self, path: str):
        """加载训练好的策略 checkpoint."""
        import rsl_rl

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        # 从 checkpoint 重建策略网络
        model_dict = checkpoint["model_state_dict"]
        # 需要匹配训练时的网络结构
        return model_dict

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> np.ndarray:
        """输入观测, 输出关节动作.

        Args:
            observation: (obs_dim,) 观测向量

        Returns:
            action: (action_dim,) 关节位置增量
        """
        obs_tensor = torch.from_numpy(observation).float().to(self.device)
        # 通过策略网络前向推理
        with torch.no_grad():
            action = self.policy(obs_tensor)
        return action.cpu().numpy()

    def export_onnx(self, save_path: str):
        """导出策略为 ONNX 格式, 用于边缘部署."""
        dummy_input = torch.randn(1, 32)  # 观测维度
        torch.onnx.export(
            self.policy,
            dummy_input,
            save_path,
            input_names=["observation"],
            output_names=["action"],
            dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
            opset_version=11,
        )
        print(f"[INFO] Policy exported to ONNX: {save_path}")
