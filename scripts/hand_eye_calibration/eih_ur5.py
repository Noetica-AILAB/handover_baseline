import json
import select
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

import ur5_control


PATTERN_SIZE = (7, 10)
SQUARE_LENGTH_M = 0.020
SAMPLE_COUNT = 40
CORNER_THRESHOLD = 25


class EyeInHandCalibration(Node):
    """订阅右目图像，采集标定板与 TCP 位姿并求手眼变换。"""

    # 建立订阅并定义标定板坐标。
    def __init__(self, robot):
        super().__init__("eih_ur5")
        self.robot = robot
        self.bridge = CvBridge()
        self.camera_info = None
        self.capture_requested = False
        self.samples = []

        columns, rows = PATTERN_SIZE
        self.board_points = np.zeros((rows, columns, 3), dtype=np.float32)
        self.board_points[:, :, :2] = np.mgrid[:columns, :rows].T * SQUARE_LENGTH_M

        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.marker_cells = {}
        marker_id = ((columns + 1) // 2) * (rows + 1) - 1
        for row in range(rows + 1):
            for column in range(row % 2, columns + 1, 2):
                marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 8, borderBits=2)
                bits = np.rot90(marker[2:6, 2:6], 2)
                self.marker_cells[bits.tobytes()] = (row, column)
                marker_id -= 1

        self.create_subscription(CameraInfo, "/zed_mini/right/camera_info", self.on_info, 1)
        self.create_subscription(Image, "/zed_mini/cam_right", self.on_image, 1)

    # 读取右目内参和畸变系数。
    def on_info(self, msg):
        self.camera_info = (
            np.array(msg.k).reshape(3, 3),
            np.array(msg.d),
            msg.header.frame_id,
        )

    # 检测局部棋盘并匹配整板角点坐标。
    def detect_corners(self, gray):
        found, corners, meta = cv2.findChessboardCornersSBWithMeta(
            gray, (3, 3), cv2.CALIB_CB_LARGER | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not found:
            return None, None

        grid = corners.reshape(*meta.shape, 2)
        best_votes = 0
        best_match = None, None
        for layout in (grid, grid[:, ::-1]):
            for turns in range(4):
                ordered = np.rot90(layout, turns)
                rows, columns = ordered.shape[:2]
                for (top, left), votes in self.grid_origins(gray, ordered).items():
                    if votes > best_votes:
                        board = self.board_points[top:top + rows, left:left + columns]
                        best_match = (
                            np.ascontiguousarray(board.reshape(-1, 3)),
                            np.ascontiguousarray(ordered.reshape(-1, 2)),
                        )
                        best_votes = votes
        return best_match

    # 用可见标记的编码定位局部网格。
    def grid_origins(self, gray, grid):
        rows, columns = grid.shape[:2]
        votes = Counter()
        if columns > PATTERN_SIZE[0] or rows > PATTERN_SIZE[1]:
            return votes

        width, height = 8 * (columns - 1), 8 * (rows - 1)
        quad = np.float32([grid[0, 0], grid[0, -1], grid[-1, -1], grid[-1, 0]])
        rectified_quad = np.float32([
            [-0.5, -0.5], [width - 0.5, -0.5],
            [width - 0.5, height - 0.5], [-0.5, height - 0.5],
        ])
        transform = cv2.getPerspectiveTransform(quad, rectified_quad)
        rectified = cv2.warpPerspective(gray, transform, (width, height))

        for row in range(rows - 1):
            for column in range(columns - 1):
                y, x = 8 * row + 2, 8 * column + 2
                _, bits = cv2.threshold(
                    rectified[y:y + 4, x:x + 4], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
                )
                marker_cell = self.marker_cells.get(bits.tobytes())
                if marker_cell is not None:
                    marker_row, marker_column = marker_cell
                    top, left = marker_row - row - 1, marker_column - column - 1
                    if 0 <= top <= PATTERN_SIZE[1] - rows and 0 <= left <= PATTERN_SIZE[0] - columns:
                        votes[top, left] += 1
        return votes

    # 计算标定板位姿和像素重投影 RMS。
    def measure_board(self, board_points, corners):
        camera_matrix, distortion, _ = self.camera_info
        solved, rvec, tvec = cv2.solvePnP(
            board_points, corners, camera_matrix, distortion
        )
        if not solved:
            return None

        projected, _ = cv2.projectPoints(
            board_points, rvec, tvec, camera_matrix, distortion
        )
        residual = projected.reshape(-1, 2) - corners
        rms_px = np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
        return {
            "board_to_camera_rvec_rad": rvec.ravel().tolist(),
            "board_to_camera_tvec_m": tvec.ravel().tolist(),
            "reprojection_rms_px": float(rms_px),
        }

    # 刷新终端数据，并在回车后采集一组位姿。
    def on_image(self, msg):
        if self.camera_info is None:
            return

        capture = self.capture_requested
        self.capture_requested = False
        tcp_pose = ur5_control.pose(self.robot) if capture else None
        gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
        board_points, corners = self.detect_corners(gray)
        measurement = self.measure_board(board_points, corners) if corners is not None else None

        count = 0 if corners is None else len(corners)
        error = "--" if measurement is None else f"{measurement['reprojection_rms_px']:.3f} px"
        status = ""
        if capture:
            if count <= CORNER_THRESHOLD:
                status = f" | 需超过 {CORNER_THRESHOLD} 个角点"
            elif measurement is not None:
                self.samples.append({
                    "tcp_pose_m_rad": tcp_pose, "corner_count": count, **measurement,
                })
                status = " | 已采集"
            else:
                status = " | 本帧未采集"
        print(
            f"\r有效角点 {count} | 重投影 RMS {error} | "
            f"样本 {len(self.samples)}/{SAMPLE_COUNT}{status}\033[K",
            end="\n" if capture else "",
            flush=True,
        )

    # 求相机到 TCP 的变换并保存结果。
    def save_calibration(self):
        tcp_poses = [sample["tcp_pose_m_rad"] for sample in self.samples]
        rotation, translation = cv2.calibrateHandEye(
            [cv2.Rodrigues(np.array(pose[3:]))[0] for pose in tcp_poses],
            [np.array(pose[:3]) for pose in tcp_poses],
            [np.array(sample["board_to_camera_rvec_rad"]) for sample in self.samples],
            [np.array(sample["board_to_camera_tvec_m"]) for sample in self.samples],
            method=cv2.CALIB_HAND_EYE_PARK,
        )
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation.ravel()

        camera_matrix, distortion, camera_frame = self.camera_info
        result = {
            "method": "PARK",
            "camera_frame": camera_frame,
            "T_tcp_from_camera": transform.tolist(),
            "camera_matrix": camera_matrix.tolist(),
            "distortion_coefficients": distortion.tolist(),
            "pattern_size": PATTERN_SIZE,
            "square_length_m": SQUARE_LENGTH_M,
            "samples": self.samples,
        }
        output_dir = Path(__file__).resolve().parent / "output"
        output_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = output_dir / f"hand_eye_{timestamp}.json"
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"标定结果已保存到 {output_path}")


# 开启拖拽，回车采集，采满后保存。
def main():
    rclpy.init()
    robot = ur5_control.connect()
    node = EyeInHandCalibration(robot)
    ur5_control.teach_mode(robot)
    print(
        f"拖动 UR5 并停稳后按回车采集，共需 {SAMPLE_COUNT} 组，"
        f"每组需超过 {CORNER_THRESHOLD} 个角点。按 q 再回车退出。"
    )

    while rclpy.ok() and len(node.samples) < SAMPLE_COUNT:
        if select.select([sys.stdin], [], [], 0)[0]:
            command = sys.stdin.readline()
            if not command or command.strip().lower() == "q":
                break
            if not command.strip():
                node.capture_requested = True
        rclpy.spin_once(node, timeout_sec=0.05)

    ur5_control.end_teach_mode(robot)
    ur5_control.disconnect(robot)
    print()
    if len(node.samples) == SAMPLE_COUNT:
        node.save_calibration()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
