"""UR5 RTDE 控制模块。

统一接口（r 为 connect() 返回的连接，内部包含 control 和 receive）:
    connect(ip)                 → 创建并连接机械臂
    move_j(r, q)                → 关节运动，q 为六个关节角，单位 rad
    move_l(r, target)           → TCP 直线运动，target 为 [x, y, z, rx, ry, rz]
    pose(r)                     → 读取 TCP 在基座坐标系中的实际位姿
    joints(r)                   → 读取六个实际关节角，单位 rad
    state(r)                    → 读取带时间戳的位姿、关节角和 TCP 速度
    tcp_offset(r)               → 读取当前法兰到 TCP 的偏移
    set_tcp(r, tcp)             → 设置工具相对于法兰的 TCP 偏移
    teach_mode(r)               → 进入自由拖动示教模式
    end_teach_mode(r)           → 退出自由拖动示教模式
    stop_j(r) / stop_l(r)       → 停止关节运动 / 直线运动
    disconnect(r)              → 结束控制脚本并断开连接

位姿中的位置单位为 m；rx、ry、rz 为旋转向量（轴角），单位 rad，不是欧拉角。
本模块仅提供接口，导入时不会连接机械臂。
"""

import math
import time

import rtde_control
import rtde_receive

ROBOT_IP = "192.168.100.2"  # 机械臂 IP（示例，需修改）
JOINT_SPEED = 0.3          # 关节速度（rad/s）
JOINT_ACCELERATION = 0.5   # 关节加速度（rad/s²）
LINEAR_SPEED = 0.05        # TCP 直线速度（m/s）
LINEAR_ACCELERATION = 0.1  # TCP 直线加速度（m/s²）


def _vector6(values, name):
    values = [float(value) for value in values]
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} 必须包含 6 个有限数值")
    return values


def _positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须是有限正数")
    return value


def connect(ip=ROBOT_IP):
    """创建 RTDE 连接，返回 (control, receive)，连接时不发送运动指令。"""
    receive = rtde_receive.RTDEReceiveInterface(ip)
    try:
        control = rtde_control.RTDEControlInterface(ip)
    except Exception:
        receive.disconnect()
        raise
    return control, receive


def move_j(r, q, speed=JOINT_SPEED, acceleration=JOINT_ACCELERATION,
           asynchronous=False):
    """移动到六个目标关节角（rad），默认等待运动完成，返回 RTDE 执行结果。"""
    return r[0].moveJ(
        _vector6(q, "q"), _positive(speed, "speed"),
        _positive(acceleration, "acceleration"), asynchronous,
    )


def move_l(r, target, speed=LINEAR_SPEED, acceleration=LINEAR_ACCELERATION,
           asynchronous=False):
    """TCP 沿直线移动到基座坐标系中的目标位姿，默认等待运动完成。

    target: [x, y, z, rx, ry, rz]，单位 m / rad；速度 m/s，加速度 m/s²。
    """
    return r[0].moveL(
        _vector6(target, "target"), _positive(speed, "speed"),
        _positive(acceleration, "acceleration"), asynchronous,
    )


def pose(r):
    """读取实际 TCP 位姿 [x, y, z, rx, ry, rz]，相对于机械臂基座。"""
    return r[1].getActualTCPPose()


def joints(r):
    """读取实际关节角 [q1, q2, q3, q4, q5, q6]，单位 rad。"""
    return r[1].getActualQ()


# 读取同一短时间段内的机器人状态，时间戳差表示读取跨度。
def state(r):
    receive = r[1]
    timestamp = receive.getTimestamp()
    tcp_pose = receive.getActualTCPPose()
    joint_positions = receive.getActualQ()
    tcp_speed = receive.getActualTCPSpeed()
    timestamp_end = receive.getTimestamp()
    return {
        "timestamp_s": timestamp,
        "timestamp_end_s": timestamp_end,
        "tcp_pose_m_rad": list(tcp_pose),
        "joints_rad": list(joint_positions),
        "tcp_speed": list(tcp_speed),
        "host_monotonic_s": time.monotonic(),
    }


# 读取控制器当前生效的 TCP 偏移。
def tcp_offset(r):
    return r[0].getTCPOffset()


def set_tcp(r, tcp):
    """设置法兰到 TCP 的偏移 [x, y, z, rx, ry, rz]，单位 m / rad。

    此设置会影响 pose() 和 move_l()；同一轮手眼标定采集期间应保持不变。
    """
    return r[0].setTcp(_vector6(tcp, "tcp"))


def teach_mode(r):
    """进入自由拖动模式；该模式下不能执行 move_j / move_l。"""
    return r[0].teachMode()


def end_teach_mode(r):
    """退出自由拖动模式，恢复位置控制。"""
    return r[0].endTeachMode()


def stop_j(r, acceleration=2.0):
    """停止关节运动，减速度单位 rad/s²，可用于停止异步 move_j。"""
    return r[0].stopJ(_positive(acceleration, "acceleration"))


def stop_l(r, acceleration=1.0):
    """停止直线运动，减速度单位 m/s²，可用于停止异步 move_l。"""
    return r[0].stopL(_positive(acceleration, "acceleration"))


def disconnect(r):
    """结束 RTDE 控制脚本并断开两个连接，任一清理失败仍尝试清理其余连接。"""
    try:
        r[0].stopScript()
    finally:
        try:
            r[0].disconnect()
        finally:
            r[1].disconnect()
