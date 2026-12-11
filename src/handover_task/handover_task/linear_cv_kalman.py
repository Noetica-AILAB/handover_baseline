class LinearCvKalmanFilter:
    def __init__(
        self,
        process_noise_pos,
        process_noise_vel,
        measure_noise_pos,
        adaptive_threshold=1.0,
        adaptive_gain=6.0,
        max_adaptive_scale=100.0,
    ):
        self._q_pos = float(process_noise_pos)
        self._q_vel = float(process_noise_vel)
        self._r_pos = float(measure_noise_pos)
        self._adaptive_threshold = float(adaptive_threshold)
        self._adaptive_gain = float(adaptive_gain)
        self._max_adaptive_scale = float(max_adaptive_scale)
        if self._q_pos < 0.0 or self._q_vel < 0.0 or self._r_pos <= 0.0:
            raise ValueError("invalid kalman noise parameters")
        if (
            self._adaptive_threshold <= 0.0
            or self._adaptive_gain < 0.0
            or self._max_adaptive_scale < 0.0
        ):
            raise ValueError("invalid adaptive noise parameters")
        self._ema_alpha = 0.5
        self._last_dt = 0.05
        self._x = [[0.0, 0.0] for _ in range(3)]
        self._p = [[[self._r_pos, 0.0], [0.0, 1.0]] for _ in range(3)]
        self._y_ema = [0.0, 0.0, 0.0]

    def reset(self, p_xyz):
        for i in range(3):
            self._x[i][0] = float(p_xyz[i])
            self._x[i][1] = 0.0
            self._p[i] = [[self._r_pos, 0.0], [0.0, 1.0]]
            self._y_ema[i] = 0.0

    def predict(self, dt):
        dt = float(dt)
        if dt < 0.0:
            raise ValueError("dt must be >= 0")
        self._last_dt = dt
        dt2 = dt * dt
        q_pos_step = self._q_pos * dt
        q_vel_step = self._q_vel * dt
        for i in range(3):
            p00, p01 = self._p[i][0]
            p10, p11 = self._p[i][1]
            self._x[i][0] += dt * self._x[i][1]
            p11_new = p11 + q_vel_step
            p00_new = p00 + dt * (p01 + p10) + dt2 * p11_new + q_pos_step
            p01_new = p01 + dt * p11_new
            self._p[i] = [[p00_new, p01_new], [p01_new, p11_new]]

    def update(self, z_xyz):
        dt = max(self._last_dt, 1e-3)
        dt2 = dt * dt
        alpha = self._ema_alpha
        ema_var_factor = alpha / (2.0 - alpha)
        for i in range(3):
            z = float(z_xyz[i])
            p00, p01 = self._p[i][0]
            p10, p11 = self._p[i][1]
            y = z - self._x[i][0]
            s = p00 + self._r_pos
            if s <= 1e-12:
                raise ValueError("invalid innovation covariance")

            # 结合单帧归一化新息平方与平滑新息，区分高频零均值抖动与真实机动/急停
            y_ema = (1.0 - alpha) * self._y_ema[i] + alpha * y
            nis_inst = (y * y) / s
            nis_ema = (y_ema * y_ema) / (ema_var_factor * s)
            nis = max(nis_inst, nis_ema)

            if nis > self._adaptive_threshold and self._adaptive_gain > 0.0:
                scale = min(
                    (nis - self._adaptive_threshold) * self._adaptive_gain,
                    self._max_adaptive_scale,
                )
                dq_pos = self._q_pos * dt * scale
                dq_vel = max(
                    self._q_vel * dt * scale,
                    (y * y) / dt2 * (scale / (1.0 + scale)),
                )
                p00 += dt2 * dq_vel + dq_pos
                p01 += dt * dq_vel
                p10 = p01
                p11 += dq_vel
                s = p00 + self._r_pos

            k0 = p00 / s
            k1 = p10 / s
            self._x[i][0] += k0 * y
            self._x[i][1] += k1 * y
            self._y_ema[i] = (1.0 - k0) * y_ema
            p00_new = (1.0 - k0) * p00
            p01_new = (1.0 - k0) * p01
            p11_new = p11 - k1 * p01
            self._p[i] = [[p00_new, p01_new], [p01_new, p11_new]]

    def position(self):
        return [self._x[i][0] for i in range(3)]

    def velocity(self):
        return [self._x[i][1] for i in range(3)]
