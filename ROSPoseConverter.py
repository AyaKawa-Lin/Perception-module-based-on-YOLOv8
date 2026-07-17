
# coding:utf-8
"""
ROS消息转换模块
将检测数据转换为ROS geometry_msgs/PoseWithCovariance格式
"""

import math
import time
import numpy as np
from collections import namedtuple

# 定义ROS兼容的数据结构
Point = namedtuple('Point', ['x', 'y', 'z'])
Quaternion = namedtuple('Quaternion', ['x', 'y', 'z', 'w'])
Pose = namedtuple('Pose', ['position', 'orientation'])
PoseWithCovariance = namedtuple('PoseWithCovariance', ['pose', 'covariance'])


class ROSPoseConverter:
    """
    ROS位姿转换器
    将锥形桶检测数据转换为ROS PoseWithCovariance消息格式

    坐标系说明：
    - 原点：相机位置（车辆后轴中心投影到地面）
    - X轴：朝前（车辆前进方向）
    - Y轴：朝左（车辆左侧）
    - Z轴：朝上（垂直向上）
    - 右手坐标系
    """

    def __init__(self, camera_height=1.24, camera_pitch=0.0, image_width=640, horizontal_fov_deg=57.0):
        """
        初始化转换器

        Args:
            camera_height: 相机安装高度（米），默认1.24m
            camera_pitch: 相机俯仰角（度），默认0度
            image_width: 图像宽度（像素），用于计算角度分辨率
            horizontal_fov_deg: 水平视场角（度），用于计算角度测量不确定度
        """
        self.camera_height = camera_height
        self.camera_pitch = math.radians(camera_pitch)  # 转换为弧度
        self.camera_pitch_deg = camera_pitch

        # 角度测量不确定度（弧度）
        # 假设检测框中心点有约2像素的定位误差
        horizontal_fov_rad = math.radians(horizontal_fov_deg)
        angle_per_pixel = horizontal_fov_rad / image_width
        self.angle_std_rad = 2.0 * angle_per_pixel  # 2像素误差对应的角度标准差

        # 协方差矩阵初始值（6x6矩阵，展平为36个元素）
        # 状态顺序: [x, y, z, rot_x, rot_y, rot_z]
        self.default_covariance = self._create_default_covariance()

    def _create_default_covariance(self):
        """
        创建默认协方差矩阵

        对于静态目标（锥形桶），我们假设：
        - 位置不确定性：距离越远，不确定性越大
        - 角度不确定性：较小且相对固定
        - Z轴（高度）不确定性：较小（因为锥形桶在地面上）

        Returns:
            list: 36个浮点数的协方差数组（行主序）
        """
        # 初始化6x6协方差矩阵
        cov = np.zeros((6, 6))

        # 位置协方差 (x, y, z)
        cov[0, 0] = 0.1  # x方向方差 (m²)
        cov[1, 1] = 0.1  # y方向方差 (m²)
        cov[2, 2] = 0.05  # z方向方差 (m²) - 高度较确定

        # 旋转协方差 (rot_x, rot_y, rot_z)
        cov[3, 3] = 0.01  # roll方差 (rad²)
        cov[4, 4] = 0.01  # pitch方差 (rad²)
        cov[5, 5] = 0.02  # yaw方差 (rad²) - 航向角不确定性较大

        # 展平为36个元素（行主序）
        return cov.flatten().tolist()

    def update_covariance_with_distance(self, distance, angle_deg=0.0):
        """
        根据距离和角度动态更新协方差矩阵

        使用雅可比矩阵将测量空间（距离d, 角度θ）的不确定度
        正确传播到笛卡尔空间（x, y）：
            Σ_xy = J · Σ_dθ · J^T

        其中:
            x = d·cos(θ),  y = d·sin(θ)
            J = [[cos(θ), -d·sin(θ)],
                 [sin(θ),  d·cos(θ)]]

        Args:
            distance: 目标距离（米）
            angle_deg: 水平角度（度），用于计算方向相关的协方差

        Returns:
            list: 更新后的36个元素的协方差数组
        """
        if distance is None or distance <= 0:
            return self.default_covariance

        # === 测量空间的不确定度 ===

        # 角度测量标准差（弧度）：由像素分辨率决定，基本恒定
        sigma_theta = self.angle_std_rad

        # 距离测量标准差（米）：
        # 对于基于像素大小的距离估计 d = H*f/h_px，
        # 像素误差 δh 导致 δd ≈ (H*f/h²)·δh ∝ d²
        # 建模为 σ_d = k * d²，k 取 0.02（在10m处σ_d≈2m，合理）
        sigma_d = 0.02 * distance ** 2
        # 设置最小值，避免近距离时不确定度过小
        sigma_d = max(sigma_d, 0.05)

        # 测量空间协方差矩阵（d和θ假设独立）
        var_d = sigma_d ** 2
        var_theta = sigma_theta ** 2

        # === 雅可比矩阵（极坐标→笛卡尔） ===
        theta = math.radians(-angle_deg)  # 与calculate_3d_position一致
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # J = [[∂x/∂d, ∂x/∂θ],   = [[cos(θ), -d·sin(θ)],
        #      [∂y/∂d, ∂y/∂θ]]      [sin(θ),  d·cos(θ)]]
        J = np.array([
            [cos_t, -distance * sin_t],
            [sin_t,  distance * cos_t]
        ])

        # 测量空间协方差矩阵
        Sigma_meas = np.array([
            [var_d, 0.0],
            [0.0, var_theta]
        ])

        # 误差传播：Σ_xy = J · Σ_meas · J^T
        Sigma_xy = J @ Sigma_meas @ J.T

        # === 构建完整的6x6协方差矩阵 ===
        cov = np.zeros((6, 6))

        # 位置协方差 (x, y) — 来自雅可比传播
        cov[0, 0] = Sigma_xy[0, 0]  # var(x)
        cov[0, 1] = Sigma_xy[0, 1]  # cov(x, y)
        cov[1, 0] = Sigma_xy[1, 0]  # cov(y, x)
        cov[1, 1] = Sigma_xy[1, 1]  # var(y)

        # Z方向协方差：来自垂直角度三角测量
        # z = -camera_height, 但不确定度取决于俯仰角估计精度
        # 俯仰角误差约1度 → σ_z ≈ distance * tan(σ_pitch)
        sigma_pitch_rad = math.radians(1.0)  # 俯仰角不确定度1度
        sigma_z = distance * math.tan(sigma_pitch_rad)
        sigma_z = max(sigma_z, 0.02)  # 最小值
        cov[2, 2] = sigma_z ** 2

        # 角度协方差（相对固定，与距离关系较小）
        cov[3, 3] = 0.01   # roll方差 (rad²)
        cov[4, 4] = 0.01   # pitch方差 (rad²)
        # yaw不确定度随距离略增（远距离时朝向更难确定）
        cov[5, 5] = 0.02 * (1.0 + distance / 20.0)

        return cov.flatten().tolist()

    def calculate_3d_position(self, distance, angle_deg):
        # 将检测的距离和角度转换为笛卡尔坐标
        """
        计算目标的3D位置坐标

        将极坐标（距离、角度）转换为笛卡尔坐标（x, y, z）

        Args:
            distance: 目标距离（米）
            angle_deg: 水平角度（度），正值为右侧，负值为左侧

        Returns:
            Point: 3D位置坐标 (x, y, z)
        """
        if distance is None or distance <= 0:
            return Point(x=0.0, y=0.0, z=0.0)

        # 角度转换：从相机坐标系到ROS坐标系
        # 相机：角度正值表示右侧，ROS：Y轴向左为正
        angle_rad = math.radians(-angle_deg)  # 取反以匹配ROS坐标系

        # 计算水平面上的x, y坐标
        x = distance * math.cos(angle_rad)  # 前方距离
        y = distance * math.sin(angle_rad)  # 左右偏移（左正右负）

        # Z坐标：锥形桶底部在地面上，相对于相机高度的位置
        # 如果相机俯仰角为0，且锥形桶在地面，则z = -camera_height
        z = -self.camera_height * math.cos(self.camera_pitch)

        return Point(x=float(x), y=float(y), z=float(z))

    def calculate_orientation(self, angle_deg, facing_camera=True):
        """
        计算目标的朝向（四元数）

        对于静态锥形桶，通常假设其垂直于地面，朝向可以根据场景设定

        Args:
            angle_deg: 水平角度（度）
            facing_camera: 是否面向相机（默认True）

        Returns:
            Quaternion: 四元数 (x, y, z, w)
        """
        # 对于锥形桶这样的对称物体，朝向可能不重要
        # 这里假设锥形桶垂直站立，朝向相机

        if facing_camera:
            # 朝向相机的四元数（绕Z轴旋转180度）
            yaw = math.radians(180 - angle_deg)
        else:
            # 背向相机
            yaw = math.radians(-angle_deg)

        # 将欧拉角转换为四元数
        # 假设roll=0, pitch=0（垂直站立）
        roll = 0.0
        pitch = 0.0

        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        q = Quaternion(
            x=float(sr * cp * cy - cr * sp * sy),
            y=float(cr * sp * cy + sr * cp * sy),
            z=float(cr * cp * sy - sr * sp * cy),
            w=float(cr * cp * cy + sr * sp * sy)
        )

        return q

    def convert_detection_to_pose(self, detection):
        """
        将单个检测结果转换为ROS PoseWithCovariance格式

        Args:
            detection: 检测字典，包含：
                - distance: 距离（米）
                - angle: 角度（度）
                - target_id: 目标ID

        Returns:
            dict: 包含以下字段：
                - target_id: 目标ID
                - pose: Pose对象（包含position和orientation）
                - covariance: 36个元素的协方差数组
                - raw_data: 原始检测数据
        """
        distance = detection.get('distance', None)
        angle = detection.get('angle', 0.0)
        target_id = detection.get('target_id', -1)

        # 计算3D位置
        position = self.calculate_3d_position(distance, angle)

        # 计算朝向
        orientation = self.calculate_orientation(angle, facing_camera=True)

        # 创建Pose对象
        pose = Pose(position=position, orientation=orientation)

        # 更新协方差矩阵（传入角度以计算方向相关的交叉协方差）
        covariance = self.update_covariance_with_distance(distance, angle)

        # 构建完整的PoseWithCovariance
        pose_with_cov = PoseWithCovariance(pose=pose, covariance=covariance)

        return {
            'target_id': target_id,
            'pose_with_covariance': pose_with_cov,
            'raw_detection': detection
        }

    def convert_detections_batch(self, detections):
        """
        批量转换检测结果

        Args:
            detections: 检测结果列表

        Returns:
            list: 转换后的PoseWithCovariance列表
        """
        results = []
        for detection in detections:
            try:
                result = self.convert_detection_to_pose(detection)
                results.append(result)
            except Exception as e:
                print(f"[ROS转换] 转换目标ID {detection.get('target_id', 'unknown')} 失败: {e}")
                continue

        return results

    def format_for_ros_publish(self, pose_data, frame_id="map", timestamp=None):
        """
        格式化数据以便发布到ROS话题

        Args:
            pose_data: 单个转换后的姿态数据
            frame_id: ROS坐标系ID（默认"map"）
            timestamp: 时间戳（可选）

        Returns:
            dict: 符合ROS消息格式的字典
        """
        pose_with_cov = pose_data['pose_with_covariance']

        ros_message = {
            'header': {
                'frame_id': frame_id,
                'stamp': timestamp if timestamp else time.time()
            },
            'pose': {
                'position': {
                    'x': pose_with_cov.pose.position.x,
                    'y': pose_with_cov.pose.position.y,
                    'z': pose_with_cov.pose.position.z
                },
                'orientation': {
                    'x': pose_with_cov.pose.orientation.x,
                    'y': pose_with_cov.pose.orientation.y,
                    'z': pose_with_cov.pose.orientation.z,
                    'w': pose_with_cov.pose.orientation.w
                }
            },
            'covariance': pose_with_cov.covariance
        }

        return ros_message

    def print_pose_info(self, pose_data):
        """
        打印位姿信息（用于调试）

        Args:
            pose_data: 转换后的姿态数据
        """
        pose_with_cov = pose_data['pose_with_covariance']
        target_id = pose_data['target_id']

        print(f"\n[ROS位姿] 目标 ID: {target_id}")
        print(f"  位置 (x, y, z):")
        print(f"    x: {pose_with_cov.pose.position.x:.3f} m (前方)")
        print(f"    y: {pose_with_cov.pose.position.y:.3f} m (左正右负)")
        print(f"    z: {pose_with_cov.pose.position.z:.3f} m (高度)")
        print(f"  朝向 (四元数):")
        print(f"    x: {pose_with_cov.pose.orientation.x:.4f}")
        print(f"    y: {pose_with_cov.pose.orientation.y:.4f}")
        print(f"    z: {pose_with_cov.pose.orientation.z:.4f}")
        print(f"    w: {pose_with_cov.pose.orientation.w:.4f}")
        print(f"  协方差矩阵 (关键元素):")
        cov = pose_with_cov.covariance
        print(f"    σx²={cov[0]:.4f}, σy²={cov[7]:.4f}, σz²={cov[14]:.4f}")
        print(f"    cov(x,y)={cov[1]:.4f}")
        print(f"    σrx²={cov[21]:.4f}, σry²={cov[28]:.4f}, σrz²={cov[35]:.4f}")


# 创建全局转换器实例
ros_converter = ROSPoseConverter(camera_height=1.24, camera_pitch=0.0)
