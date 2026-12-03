import math

import numpy as np


NATURAL_FREQUENCY_HZ = 60.0    # 自然频率，越大跟随越快
DAMPING_RATIO = 0.9            # 阻尼比，1 表示临界阻尼
MAX_SPEED_M_S = 2.5           # 最大直线速度，m/s
MAX_ACCELERATION_M_S2 = 2.0   # 最大直线加速度，m/s²
CONTROL_PERIOD_S = 0.05        # 默认控制周期，s


# 保持方向，限制三维向量的模长。
def _limit_norm(vector, limit):
    magnitude = np.linalg.norm(vector)
    if magnitude > limit:
        vector = vector * (limit / magnitude)
    return vector


class AccelerationLimitedTrajectory:
    """用二阶阻尼响应跟踪移动目标，生成限速、限加速度的 TCP 参考位置。"""

    # 从实际 TCP 起点静止启动。
    def __init__(self, start_xyz):
        self.position_xyz = np.array(start_xyz, dtype=float)
        self.velocity_xyz = np.zeros(3)
        omega = 2.0 * math.pi * NATURAL_FREQUENCY_HZ
        self._stiffness = omega ** 2
        self._damping = 2.0 * DAMPING_RATIO * omega

    # 根据最新目标和控制周期，生成下一步参考位置。
    def step(self, target_xyz, dt=CONTROL_PERIOD_S):
        error = np.asarray(target_xyz, dtype=float) - self.position_xyz

        # 按周期末的位置误差和速度求二阶模型的期望加速度。
        acceleration = (
            self._stiffness * (error - self.velocity_xyz * dt)
            - self._damping * self.velocity_xyz
        ) / (1.0 + self._damping * dt + 0.5 * self._stiffness * dt ** 2)
        desired_velocity = self.velocity_xyz + acceleration * dt

        # 剩余距离越短，允许的制动速度越低。
        braking_speed = math.sqrt(2.0 * MAX_ACCELERATION_M_S2 * np.linalg.norm(error))
        desired_velocity = _limit_norm(desired_velocity, min(MAX_SPEED_M_S, braking_speed))

        # 对三轴合成速度的变化量限幅，目标换向时也沿用上一帧速度。
        velocity_change = _limit_norm(desired_velocity - self.velocity_xyz, MAX_ACCELERATION_M_S2 * dt)
        next_velocity = self.velocity_xyz + velocity_change
        self.position_xyz = self.position_xyz + 0.5 * (self.velocity_xyz + next_velocity) * dt
        self.velocity_xyz = next_velocity
        return self.position_xyz
