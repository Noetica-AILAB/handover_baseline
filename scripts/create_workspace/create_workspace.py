#!/usr/bin/env python3
import json
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformListener


# FastFoundation 输出的深度图话题。
DEPTH_TOPIC = '/fastfoundation/depth_img'
# 与深度图对应的左目相机内参话题。
CAMERA_INFO_TOPIC = '/zed_mini/left/camera_info'
# 工作区使用的坐标系，通常为机械臂基座坐标系。
TARGET_FRAME = 'base_link'
# 工作区底面在目标坐标系中的 Z 坐标，单位米。
WORKSPACE_Z_MIN_M = 0.1
# 工作区从底面向上延伸的高度，单位米。
WORKSPACE_HEIGHT_M = 1.4
# 灰度显示的深度范围，单位米；近处较亮，远处较暗。
DISPLAY_MIN_DEPTH_M = 0.5
DISPLAY_MAX_DEPTH_M = 1.5
# 生成的工作区 JSON 文件路径，保存时会覆盖原文件。
WORKSPACE_PATH = Path(__file__).resolve().parents[2] / 'src/handover_task/config/workspace.json'
# 深度图窗口的名称。
WINDOW_NAME = 'Create workspace'


class WorkspaceCreator(Node):
    """选择深度图中的四个点，生成机械臂坐标系下的工作区。"""

    # 订阅深度图、相机内参和坐标变换。
    def __init__(self):
        super().__init__('create_workspace')
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.depth = None
        self.depth_header = None
        self.camera_info = None
        self.image_points = []
        self.workspace_points = []
        self.cursor = None
        self.status = 'Click 4 points, Enter: save, R: reset, U: undo'

        self.create_subscription(Image, DEPTH_TOPIC, self.on_depth, 10)
        self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self.on_camera_info, 10)
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)

    # 保存最新深度图及其时间和坐标系。
    def on_depth(self, msg):
        self.depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        self.depth_header = msg.header

    # 保存深度图对应的相机内参。
    def on_camera_info(self, msg):
        self.camera_info = msg

    # 将点击位置的深度点转换到机械臂基座坐标系。
    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            self.cursor = (x, y)
        if event != cv2.EVENT_LBUTTONDOWN or len(self.workspace_points) == 4:
            return
        if self.depth is None or self.camera_info is None:
            self.status = 'Waiting for depth and camera info'
            return

        depth = float(self.depth[y, x])
        if not np.isfinite(depth) or depth <= 0:
            self.status = 'Invalid depth at clicked point'
            return

        stamp = Time.from_msg(self.depth_header.stamp)
        if not self.tf_buffer.can_transform(TARGET_FRAME, self.depth_header.frame_id, stamp):
            self.status = 'Waiting for camera to base_link TF'
            return

        k = self.camera_info.k
        point = PointStamped()
        point.header = self.depth_header
        point.point.x = (x - k[2]) * depth / k[0]
        point.point.y = (y - k[5]) * depth / k[4]
        point.point.z = depth
        transform = self.tf_buffer.lookup_transform(TARGET_FRAME, point.header.frame_id, stamp)
        point = do_transform_point(point, transform)
        self.image_points.append((x, y))
        self.workspace_points.append((point.point.x, point.point.y))
        self.status = f'{len(self.workspace_points)}/4 points selected'

    # 实时显示深度图和已经选择的位置。
    def show(self):
        if self.depth is None:
            return

        valid = np.isfinite(self.depth) & (self.depth > 0)
        depth = np.where(valid, self.depth, DISPLAY_MAX_DEPTH_M)
        depth = np.clip((depth - DISPLAY_MIN_DEPTH_M) / (DISPLAY_MAX_DEPTH_M - DISPLAY_MIN_DEPTH_M), 0, 1)
        depth = ((1 - depth) * 255).astype(np.uint8)
        image = cv2.cvtColor(depth, cv2.COLOR_GRAY2BGR)
        image[~valid] = 0
        for index, (x, y) in enumerate(self.image_points, start=1):
            cv2.circle(image, (x, y), 7, (0, 0, 0), -1)
            cv2.circle(image, (x, y), 4, (255, 255, 255), -1)
            cv2.putText(image, str(index), (x + 7, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(image, str(index), (x + 7, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.rectangle(image, (0, 0), (image.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(image, self.status, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        depth_text = f'Depth range: {DISPLAY_MIN_DEPTH_M:.2f}m - {DISPLAY_MAX_DEPTH_M:.2f}m'
        if self.cursor is not None:
            x, y = self.cursor
            depth_text += f'  Depth: {self.depth[y, x]:.2f}m'
        cv2.putText(image, depth_text, (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WINDOW_NAME, image)

    # 使用四点的水平包围矩形和指定高度写入工作区。
    def save_workspace(self):
        points = np.asarray(self.workspace_points, dtype=np.float32)
        (center_x, center_y), (width, length), yaw = cv2.minAreaRect(points)
        workspace = {
            'center': [float(center_x), float(center_y), WORKSPACE_Z_MIN_M + WORKSPACE_HEIGHT_M / 2],
            'half_extents': [float(width / 2), float(length / 2), WORKSPACE_HEIGHT_M / 2],
            'yaw_deg': float(yaw),
            'pitch_deg': 0.0,
            'roll_deg': 0.0,
            'euler_deg_order': 'ZYX',
        }
        with WORKSPACE_PATH.open('w', encoding='utf-8') as file:
            json.dump(workspace, file, indent=2, ensure_ascii=False)
            file.write('\n')
        self.get_logger().info(f'Workspace saved to {WORKSPACE_PATH}')

    # 处理确认、撤销和重选操作。
    def handle_key(self, key):
        if key in (10, 13) and len(self.workspace_points) == 4:
            self.save_workspace()
            return False
        if key == ord('r'):
            self.image_points.clear()
            self.workspace_points.clear()
            self.status = 'Click 4 points, Enter: save, R: reset, U: undo'
        if key == ord('u') and self.workspace_points:
            self.image_points.pop()
            self.workspace_points.pop()
            self.status = f'{len(self.workspace_points)}/4 points selected'
        return key != 27


# 运行节点和图像窗口。
def main():
    rclpy.init()
    node = WorkspaceCreator()
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.01)
        node.show()
        if not node.handle_key(cv2.waitKey(1) & 0xff):
            break
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
