import logging
import math

import numpy as np

logging.basicConfig(level=logging.INFO)


class EkfKfHybridKalman:
    """用 EKF 估计质心运动，再用线性 KF 预测位置。"""

    # 用首帧质心初始化滤波状态和噪声参数。
    def __init__(self, centroid_xyz, dt):
        self.centroid_xyz = centroid_xyz
        self.dt = dt
        self._prediction_sec = 0.01
        measurement_variance = 5e-3
        initial_position_variance = 5e-3

        # 状态顺序为位置、沿方向的速度和加速度、水平角与俯仰角。
        self._state = np.zeros(7)
        self._state[:3] = centroid_xyz
        self._has_motion = False
        self._covariance = np.diag([initial_position_variance] * 3 + [0.1, 1.0, 0.25, 0.25])

        # 过程噪声按每秒方差配置，角度量使用弧度。
        self._process_noise = np.diag([1e-4, 1e-4, 1e-4, 1e-2, 1e-1, 1e-2, 1e-2])
        self._measurement_noise = np.eye(3) * measurement_variance
        self._measurement_matrix = np.eye(3, 7)
        self._identity = np.eye(7)

        self._kf_position = np.array(centroid_xyz, dtype=float)
        self._kf_velocity = np.zeros(3)
        self._kf_acceleration = np.zeros(3)
        self._kf_variance = initial_position_variance
        self._kf_process_noise = 1e-2
        self._kf_measurement_variance = measurement_variance

    # 预测质心的三轴速度、切向加速度和运动方向。
    def ekf_kalman_filter(self):
        measurement = np.asarray(self.centroid_xyz, dtype=float)
        if self._has_motion:
            self._ekf_update(measurement)
        else:
            self._ekf_initialize_motion(measurement)

        speed, acceleration, yaw, pitch = self._state[3:]
        predicted_speed = speed + acceleration * self._prediction_sec
        heading = self._ekf_direction(yaw, pitch)
        motion_sign = math.copysign(1.0, predicted_speed)
        velocity_xyz = predicted_speed * heading
        tangential_acceleration = motion_sign * acceleration
        direction_xyz = motion_sign * heading
        logging.debug(
            "EKF 预测（%g 秒后）：速度 xyz=%s，切向加速度=%g，运动方向 xyz=%s",
            self._prediction_sec, velocity_xyz, tangential_acceleration, direction_xyz,
        )
        return velocity_xyz, tangential_acceleration, direction_xyz

    # 用首次位移估计初始速度和方向。
    def _ekf_initialize_motion(self, measurement):
        dx, dy, dz = measurement - self._state[:3]
        horizontal_distance = math.hypot(dx, dy)
        distance = math.hypot(horizontal_distance, dz)
        self._state[:3] = measurement
        self._state[3] = distance / self.dt
        self._state[5] = math.atan2(dy, dx)
        self._state[6] = math.atan2(dz, horizontal_distance)
        self._has_motion = distance > 0.0

    # 按当前方向预测状态，并计算雅可比矩阵。
    def _ekf_predict(self, dt):
        speed, acceleration, yaw, pitch = self._state[3:]
        direction = self._ekf_direction(yaw, pitch)
        distance = (speed + 0.5 * acceleration * dt) * dt

        predicted_state = self._state.copy()
        predicted_state[:3] += distance * direction
        predicted_state[3] += acceleration * dt

        yaw_derivative = np.array([-direction[1], direction[0], 0.0])
        sin_pitch = math.sin(pitch)
        pitch_derivative = np.array([
            -sin_pitch * math.cos(yaw),
            -sin_pitch * math.sin(yaw),
            math.cos(pitch),
        ])
        jacobian = self._identity.copy()
        jacobian[:3, 3] = dt * direction
        jacobian[:3, 4] = 0.5 * dt * jacobian[:3, 3]
        jacobian[:3, 5] = distance * yaw_derivative
        jacobian[:3, 6] = distance * pitch_derivative
        jacobian[3, 4] = dt
        return predicted_state, jacobian

    # 用位置观测联合修正状态和协方差。
    def _ekf_update(self, measurement):
        predicted_state, jacobian = self._ekf_predict(self.dt)
        predicted_covariance = jacobian @ self._covariance @ jacobian.T
        predicted_covariance += self._process_noise * self.dt

        observation = self._measurement_matrix
        innovation = measurement - observation @ predicted_state
        cross_covariance = predicted_covariance @ observation.T
        innovation_covariance = observation @ cross_covariance + self._measurement_noise
        gain = np.linalg.solve(innovation_covariance, cross_covariance.T).T

        self._state = predicted_state + gain @ innovation
        correction = self._identity - gain @ observation
        self._covariance = (
            correction @ predicted_covariance @ correction.T
            + gain @ self._measurement_noise @ gain.T
        )

    # 将水平角和俯仰角转换为三维单位向量。
    @staticmethod
    def _ekf_direction(yaw, pitch):
        cos_pitch = math.cos(pitch)
        direction_xyz = np.array([
            cos_pitch * math.cos(yaw),
            cos_pitch * math.sin(yaw),
            math.sin(pitch),
        ])
        return direction_xyz


    # 修正当前质心位置，再用 EKF 的运动估计外推。
    def kf_kalman_filter(self, velocity_xyz, tangential_acceleration, direction_xyz):
        self._kf_predict(self.dt)
        self._kf_update(self.centroid_xyz)

        # EKF 返回未来速度，先换算为当前速度。
        self._kf_acceleration = tangential_acceleration * direction_xyz
        self._kf_velocity = velocity_xyz - self._kf_acceleration * self._prediction_sec
        predicted_position = self._kf_extrapolate(self._prediction_sec)
        logging.debug(
            "KF dt=%.6f s，当前估计位置 xyz=%s，%g 秒后预测位置 xyz=%s",
            self.dt, self._kf_position, self._prediction_sec, predicted_position,
        )
        return predicted_position

    # 用上一帧的运动估计推进位置和方差。
    def _kf_predict(self, dt):
        self._kf_position = self._kf_extrapolate(dt)
        self._kf_variance += self._kf_process_noise * dt

    # 用实测质心修正位置和方差。
    def _kf_update(self, centroid_xyz):
        measurement = np.asarray(centroid_xyz, dtype=float)
        gain = self._kf_variance / (self._kf_variance + self._kf_measurement_variance)
        self._kf_position += gain * (measurement - self._kf_position)
        self._kf_variance *= 1.0 - gain

    # 按当前速度和加速度外推位置。
    def _kf_extrapolate(self, dt):
        mean_velocity = self._kf_velocity + 0.5 * self._kf_acceleration * dt
        predicted_position = self._kf_position + mean_velocity * dt
        return predicted_position

    # 依次调用 EKF 和 KF，返回滤波后的预测位置。
    def hybrid_filtering_pre(self):
        velocity_xyz, tangential_acceleration, direction_xyz = self.ekf_kalman_filter()
        predicted_position = self.kf_kalman_filter(velocity_xyz, tangential_acceleration, direction_xyz)
        return predicted_position
