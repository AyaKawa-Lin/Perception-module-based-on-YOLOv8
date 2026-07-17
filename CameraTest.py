# coding:utf-8

import cv2
import numpy as np
from ultralytics import YOLO
import math
import pytesseract
from PIL import Image
import threading
import queue
import time
import sys
import os
from datetime import datetime
from collections import defaultdict
# from deep_sort_realtime.deepsort_tracker import DeepSort
from ROSPoseConverter import ROSPoseConverter, ros_converter

# 新增：导入 BoT-SORT 跟踪器
try:
    from boxmot.trackers import BotSort
    BOT_SORT_AVAILABLE = True
except ImportError:
    print("[警告] BoT-SORT 跟踪器不可用，请确保已安装 boxmot: pip install boxmot")
    BOT_SORT_AVAILABLE = False

'''
【项目说明】交通锥形桶实时检测与跟踪系统
【架构】多线程版本：YOLO 检测线程 + OCR 识别线程 + 主显示线程
【功能】
  1. 实时检测交通锥形桶（路障）
  2. 使用 ByteTrack 持续跟踪每个路障（分配唯一ID）
  3. 计算路障的距离和角度
  4. 识别蓝色停车标志牌上的文字（OCR）
  5. 可视化显示检测结果、距离、角度、跟踪ID
  6. 转换为ROS PoseWithCovariance消息格式
'''

# ==================== 加载 YOLO 模型 ====================
path = '../models/best.pt'
model = YOLO(path).to('cuda')

# ==================== 相机参数配置（用于测距）====================
FOCAL_LENGTH_MM = 4.0 # 镜头焦距：4毫米
SENSOR_WIDTH_MM = 4.30 # 相机传感器宽度：4.30毫米
IMAGE_WIDTH_PIXELS = 640
IMAGE_HEIGHT_PIXELS = 480
FOCAL_LENGTH_PIXELS = (FOCAL_LENGTH_MM * IMAGE_WIDTH_PIXELS) / SENSOR_WIDTH_MM
CONE_REAL_HEIGHT = 0.7 # 交通锥真实高度：0.7米
CAMERA_HEIGHT = 1.24 # 相机安装高度：1.24米
CAMERA_PITCH_ANGLE = 0 # 相机俯仰角：0度

# ==================== ByteTrack 跟踪器配置 ====================
# TRACKER_CONFIG = {
#     'track_high_thresh': 0.5,      # 高置信度阈值（降低以减少ID切换）
#     'track_low_thresh': 0.1,       # 低置信度阈值
#     'new_track_thresh': 0.6,       # 新轨迹阈值（提高以避免重复创建）
#     'track_buffer': 60,            # 跟踪缓冲帧数（增加以容忍短暂遮挡）
#     'match_thresh': 0.8,           # 匹配阈值（提高以确保更严格的匹配）
#     'fuse_score': True,            # 融合得分
#     'with_reid': False             # 不使用ReID特征（提高速度）
# }

# ==================== BoT-SORT 跟踪器配置 ====================
BOT_SORT_CONFIG = {
    'track_high_thresh': 0.5,      # 高置信度阈值（用于确认轨迹）
    'track_low_thresh': 0.1,       # 低置信度阈值（用于关联）
    'new_track_thresh': 0.6,       # 新轨迹创建阈值
    'track_buffer': 30,            # 跟踪缓冲帧数（目标消失后保留的帧数）
    'match_thresh': 0.8,           # 匹配阈值（IoU匹配阈值）
    'cam_motion_compensation': True, # 相机运动补偿
    'use_reid': False,             # 是否使用ReID（外观特征），设为False以提高速度
    'proximity_thresh': 0.5,       # 位置相似度阈值
    'appearance_thresh': 0.25,     # 外观相似度阈值（当use_reid=True时生效）
    'with_reid': False,            # 是否使用ReID特征
}

# 初始化 BoT-SORT 跟踪器
if BOT_SORT_AVAILABLE:
    botsort_tracker = BotSort(
        track_high_thresh=BOT_SORT_CONFIG['track_high_thresh'],
        track_low_thresh=BOT_SORT_CONFIG['track_low_thresh'],
        new_track_thresh=BOT_SORT_CONFIG['new_track_thresh'],
        track_buffer=BOT_SORT_CONFIG['track_buffer'],
        match_thresh=BOT_SORT_CONFIG['match_thresh'],
        proximity_thresh=BOT_SORT_CONFIG['proximity_thresh'],
        appearance_thresh=BOT_SORT_CONFIG['appearance_thresh'],
        with_reid=BOT_SORT_CONFIG['with_reid'],
        cam_motion_compensation=BOT_SORT_CONFIG['cam_motion_compensation']
    )
else:
    botsort_tracker = None

# ==================== 线程间通信队列 ====================
raw_frame_queue = queue.Queue(maxsize=2)
detection_result_queue = queue.Queue(maxsize=2)
ocr_task_queue = queue.Queue(maxsize=5)
ocr_result_dict = {}
latest_display_frame = [None]

# 线程控制
stop_event = threading.Event()
frame_lock = threading.Lock()

# ==================== 检测结果共享队列（10Hz更新）====================
detection_data_queue = queue.Queue(maxsize=10)  # 存储最新的检测结果字典
detection_data_lock = threading.Lock()  # 保护数据访问的锁
last_update_time = [0]  # 上次更新时间戳
UPDATE_INTERVAL = 0.1  # 更新间隔：0.1秒 = 10Hz

# ==================== 新增：ROS消息队列 ====================
ros_pose_queue = queue.Queue(maxsize=10)  # 存储ROS PoseWithCovariance消息
ros_converter = ROSPoseConverter(
    camera_height=CAMERA_HEIGHT,
    camera_pitch=CAMERA_PITCH_ANGLE,
    image_width=IMAGE_WIDTH_PIXELS,
    horizontal_fov_deg=math.degrees(2 * math.atan(IMAGE_WIDTH_PIXELS / (2 * FOCAL_LENGTH_PIXELS)))
)


# ==================== OCR 调试图像保存目录 ====================
OCR_DEBUG_DIR = '../ocr_debug_images'
if not os.path.exists(OCR_DEBUG_DIR):
    os.makedirs(OCR_DEBUG_DIR)
    print(f"[系统] 创建OCR调试图像目录: {OCR_DEBUG_DIR}")

# ==================== 图像计数器（线程安全）====================
image_counter = [0] # 全局图像ID计数器（用于生成唯一文件名）
counter_lock = threading.Lock() # 计数器锁：保护多线程并发访问

# ==================== 路障跟踪管理 ====================
tracked_objects = defaultdict(lambda: {
    'first_seen': None,
    'last_seen': None,
    'track_history': [],
    'distance_history': [],
    'angle_history': [],
    'bbox_history': []  # 新增：记录边界框历史用于稳定性判断
})
TRACK_TIMEOUT = 0.4  # 超过3秒未检测到则视为消失（从2秒增加到3秒）
MIN_TRACK_DURATION = 0.5  # 最小跟踪持续时间（秒），过滤误检


# id的定义
def uuid128_to_object_id(uuid_bytes: bytes) -> int:
    # object_id 需要控制为最多 16 位十进制数。
    return int.from_bytes(uuid_bytes, byteorder='big', signed=False) % (10 ** 16)


def get_next_image_id():
    """获取下一个图像ID"""
    with counter_lock:
        image_counter[0] += 1
        return image_counter[0]


def recognize_text(roi):
    """OCR 识别函数"""
    try:
        image_id = get_next_image_id()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        original_roi_path = os.path.join(OCR_DEBUG_DIR, f"{timestamp}_{image_id:04d}_original_roi.png")
        cv2.imwrite(original_roi_path, roi)

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 分两次提取
        # 第一次提取纯白色
        lower_white1 = np.array([0, 0, 140])
        upper_white1 = np.array([180, 20, 255])
        mask1 = cv2.inRange(hsv, lower_white1, upper_white1)

        # 第二次提取浅灰色
        lower_white2 = np.array([0, 0, 100])
        upper_white2 = np.array([180, 40, 255])
        mask2 = cv2.inRange(hsv, lower_white2, upper_white2)

        # 合并两次结果
        white_mask = cv2.bitwise_or(mask1, mask2)

        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        if len(roi.shape) == 3:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray_roi = roi

        _, gray_threshold = cv2.threshold(gray_roi, 140, 255, cv2.THRESH_BINARY)
        combined_mask = cv2.bitwise_or(white_mask, gray_threshold)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = []
        img_area = combined_mask.shape[0] * combined_mask.shape[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 500 < area < img_area * 0.4:
                valid_contours.append(cnt)

        if valid_contours:
            all_points = np.vstack(valid_contours)
            x, y, w, h = cv2.boundingRect(all_points)
            margin = 10
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(combined_mask.shape[1], x + w + margin)
            y2 = min(combined_mask.shape[0], y + h + margin)
            cropped = combined_mask[y1:y2, x1:x2]
        else:
            coords = cv2.findNonZero(combined_mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                cropped = combined_mask[y:y + h, x:x + w]
            else:
                cropped = combined_mask

        cropped = cv2.bitwise_not(cropped)
        scale_factor = 5
        scaled = cv2.resize(cropped, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
        border_size = 60
        bordered = cv2.copyMakeBorder(scaled, border_size, border_size, border_size, border_size,
                                      cv2.BORDER_CONSTANT, value=[255])

        processed_path = os.path.join(OCR_DEBUG_DIR, f"{timestamp}_{image_id:04d}_processed.png")
        cv2.imwrite(processed_path, bordered)

        pil_image = Image.fromarray(bordered)

        best_text = ""
        best_confidence = 0
        psm_modes = [7, 6, 8]

        for psm in psm_modes:
            try:
                custom_config = f'--psm {psm} -l chi_sim+eng --oem 1'
                text = pytesseract.image_to_string(pil_image, config=custom_config)
                data = pytesseract.image_to_data(pil_image, config=custom_config, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                if confidences:
                    avg_confidence = sum(confidences) / len(confidences)
                else:
                    avg_confidence = 0

                if avg_confidence > best_confidence:
                    best_confidence = avg_confidence
                    best_text = text.strip()
            except:
                continue

        text = best_text
        text = ' '.join(text.split())

        if text and len(text) > 0:
            result_dict = {'has_parking': False, 'point': None}

            parking_keywords = ['停', '车', '停车', '停车位', '泊车', 'PARK', 'P']
            for keyword in parking_keywords:
                if keyword.upper() in text.upper():
                    result_dict['has_parking'] = True
                    break

            point_chars = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                           '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
            for char in point_chars:
                if char in text.upper():
                    result_dict['point'] = char
                    break

            print(f"     → Tesseract识别原文: '{text}'")
            print(f"     → 置信度: {best_confidence:.1f}%")
            print(f"     → 已保存图像: ID={image_id:04d}")

            return result_dict
        else:
            return None
    except Exception as e:
        print(f"OCR 错误：{e}")
        import traceback
        traceback.print_exc()
        return None


def detect_end_sign(frame):
    """蓝色标志检测"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([28, 65, 112])
    upper_blue = np.array([130, 255, 255])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    signs = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 1000:
            continue

        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)

        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = float(w) / h
            if 0.5 < aspect_ratio < 2.0:
                signs.append({'bbox': (x, y, w, h), 'contour': contour})

    return signs


def calculate_distance_and_angle(bbox, image_shape):
    """计算距离和角度"""
    x1, y1, x2, y2 = bbox
    img_height, img_width = image_shape[:2]
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    image_center_x = img_width / 2
    pixel_offset_x = center_x - image_center_x
    horizontal_fov = 2 * math.atan(img_width / (2 * FOCAL_LENGTH_PIXELS))
    angle_per_pixel = horizontal_fov / img_width
    angle_rad = pixel_offset_x * angle_per_pixel
    angle_deg = math.degrees(angle_rad)

    image_center_y = img_height / 2
    pixel_offset_y = center_y - image_center_y
    vertical_fov = 2 * math.atan(img_height / (2 * FOCAL_LENGTH_PIXELS))
    vertical_angle_per_pixel = vertical_fov / img_height
    vertical_angle_rad = pixel_offset_y * vertical_angle_per_pixel

    camera_pitch_rad = math.radians(CAMERA_PITCH_ANGLE)
    total_vertical_angle = camera_pitch_rad + vertical_angle_rad

    if abs(total_vertical_angle) > 0.01:
        # 通过相机俯仰角和物体在画面中的垂直位置计算距离
        horizontal_distance = CAMERA_HEIGHT / math.tan(total_vertical_angle)
    else:
        horizontal_distance = None

    pixel_height = y2 - y1
    if pixel_height > 0:
        distance_similarity = (CONE_REAL_HEIGHT * FOCAL_LENGTH_PIXELS) / pixel_height
    else:
        distance_similarity = None

    if horizontal_distance is not None and horizontal_distance > 0:
        distance = horizontal_distance
        if distance_similarity is not None:
            weight = max(0.3, min(0.7, 1.0 - distance / 50.0))
            distance = weight * horizontal_distance + (1 - weight) * distance_similarity
    elif distance_similarity is not None:
        distance = distance_similarity
    else:
        distance = None

    return distance, angle_deg


def draw_distance_info(frame, bbox, distance, angle, class_id=0, track_id=None):
    """
    【功能】在图像上绘制距离、角度、跟踪ID等信息
    【优化】增强多目标显示效果，避免文本重叠
    """
    x1, y1, x2, y2 = map(int, bbox)
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    if distance is not None:
        # 根据距离选择颜色（更明显地区分）
        if distance < 3:
            color = (0, 0, 255)  # 红色：极近距离警告
        elif distance < 7:
            color = (0, 165, 255)  # 橙色：近距离
        elif distance < 15:
            color = (0, 255, 255)  # 黄色：中距离
        else:
            color = (0, 255, 0)  # 绿色：远距离安全

        # 绘制检测框（线宽2像素）
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 准备文本内容
        dist_text = f"D:{distance:.2f}m"
        angle_text = f"A:{angle:+.1f}deg"
        track_text = f"ID:{track_id}" if track_id is not None else ""

        # 计算文本位置（智能避让）
        text_x = x1
        text_y = y1 - 10

        # 如果上方空间不足，改到下方
        if text_y < 30:
            text_y = y2 + 25

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1

        texts = [track_text, dist_text, angle_text] if track_text else [dist_text, angle_text]
        texts = [t for t in texts if t]  # 过滤空字符串

        # 计算文本背景框尺寸
        line_height = 18
        box_height = len(texts) * line_height + 5

        # 计算最大文本宽度
        max_w = 0
        for text in texts:
            (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
            max_w = max(max_w, w)

        # 绘制半透明背景框
        overlay = frame.copy()
        cv2.rectangle(overlay, (text_x - 3, text_y - box_height),
                      (text_x + max_w + 3, text_y + 3), color, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # 逐行绘制文本
        for i, text in enumerate(texts):
            y_pos = text_y - box_height + (i + 1) * line_height + 2
            cv2.putText(frame, text, (text_x, y_pos), font, font_scale, (255, 255, 255), thickness)

        # 只在第一个路障上绘制引导线和准星（避免画面混乱）
        # 如果需要所有路障都显示，可以注释掉下面的条件判断
        img_height, img_width = frame.shape[:2]

        # 绘制十字准星（标记中心点）
        cross_size = 8
        cv2.line(frame, (center_x - cross_size, center_y),
                 (center_x + cross_size, center_y), color, 1)
        cv2.line(frame, (center_x, center_y - cross_size),
                 (center_x, center_y + cross_size), color, 1)
    else:
        # 距离计算失败时，绘制蓝色框
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)


def yolo_detection_worker(cap):
    """YOLO 检测工作线程"""
    print("[线程] YOLO 检测线程启动")

    while not stop_event.is_set():
        try:
            success, frame = cap.read()
            if not success:
                print("[线程] YOLO 检测线程 - 读取帧失败")
                break

            if raw_frame_queue.full():
                try:
                    raw_frame_queue.get_nowait()
                except:
                    pass

            raw_frame_queue.put(frame.copy())

        except Exception as e:
            print(f"[线程] YOLO 检测错误：{e}")
            break

    print("[线程] YOLO 检测线程退出")


def ocr_worker():
    """OCR 识别工作线程"""
    print("[线程] OCR 识别线程启动")

    while not stop_event.is_set():
        try:
            task = ocr_task_queue.get(timeout=1)
            frame, signs = task

            for sign in signs:
                x, y, w, h = sign['bbox']
                sign_roi = frame[y:y + h, x:x + w]
                bbox_key = f"{x}_{y}_{w}_{h}"

                print(f"\n[OCR] 开始识别 - 位置: ({x}, {y}), 尺寸: {w}x{h}")

                text_info = recognize_text(sign_roi)

                if text_info:
                    with frame_lock:
                        ocr_result_dict[bbox_key] = {
                            'text': text_info,
                            'bbox': (x, y, w, h),
                            'timestamp': time.time()
                        }

                    print(f"[OCR] ✓ 识别成功:")
                    print(f"     - 原始文本: {text_info}")
                    print(f"     - 包含停车: {'是' if text_info['has_parking'] else '否'}")
                    print(f"     - 点位标识: {text_info['point'] if text_info['point'] else '无'}")
                else:
                    print(f"[OCR] ✗ 未识别到有效文字")

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[线程] OCR 错误：{e}")
            import traceback
            traceback.print_exc()

    print("[线程] OCR 识别线程退出")


def detection_processor_worker():
    """检测结果处理线程（从原始帧队列处理 YOLO 和蓝色标志检测）"""
    print("[线程] 检测结果处理线程启动")


    # 用于控制10Hz更新的计时器
    last_publish_time = time.time()
    publish_interval = 0.1  # 10Hz = 0.1秒间隔


    while not stop_event.is_set():
        try:
            frame = raw_frame_queue.get(timeout=1)
            current_time = time.time()



            # Deleted:# 使用 YOLOv8 内置跟踪器进行检测和跟踪（带自定义配置）
            # Deleted:try:
            # Deleted:    results = model.track(
            # Deleted:        frame,
            # Deleted:        persist=True,
            # Deleted:        tracker="bytetrack.yaml",
            # Deleted:        verbose=False,
            # Deleted:        conf=0.25,  # 检测置信度阈值
            # Deleted:        iou=0.7,  # NMS IoU阈值（提高以减少重复检测）
            # Deleted:        agnostic_nms=True  # 类别无关的NMS
            # Deleted:    )
            # Deleted:except Exception as track_error:
            # Deleted:    print(f"[跟踪] 跟踪失败，回退到检测模式: {track_error}")
            # Deleted:    results = model(frame, conf=0.25, iou=0.7, verbose=False)


            # ==================== 使用 BoT-SORT 进行跟踪 ====================
            # 步骤1: 先进行YOLO检测
            results = model(
                frame,
                conf=0.7,
                iou=0.5,
                verbose=False,
                agnostic_nms=True,
                max_det=100  # 限制最大检测数量,避免过多误检
            )

            # 步骤2: 提取检测结果并转换为BoT-SORT需要的格式
            boxes = results[0].boxes
            detections_for_botsort = []

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())

                    # BoT-SORT 需要的格式: [x1, y1, x2, y2, conf, cls]
                    detection_array = np.array([x1, y1, x2, y2, conf, cls])
                    detections_for_botsort.append(detection_array)

            # 步骤3: 调用BoT-SORT更新跟踪器
            tracks = []
            if BOT_SORT_AVAILABLE and botsort_tracker is not None:
                if detections_for_botsort:
                    detections_array = np.array(detections_for_botsort)
                    tracks = botsort_tracker.update(detections_array, frame)
                else:
                    # 即使没有检测到目标，也要调用update来处理丢失的目标
                    tracks = botsort_tracker.update(np.empty((0, 6)), frame)
            else:
                # 如果BoT-SORT不可用，回退到简单的检测模式
                if detections_for_botsort:
                    tracks = []
                    for det in detections_for_botsort:
                        x1, y1, x2, y2, conf, cls = det
                        # 创建简单的跟踪结果（无ID）
                        tracks.append({
                            'bbox': [x1, y1, x2, y2],
                            'conf': conf,
                            'cls': cls,
                            'track_id': -1  # 表示未跟踪
                        })

            # 步骤4: 绘制检测结果
            annotated_frame = frame.copy()

            # 绘制所有检测框（包括未跟踪的）
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())

                    # 绘制检测框（灰色表示未跟踪）
                    cv2.rectangle(annotated_frame, (int(x1), int(y1)),
                                  (int(x2), int(y2)), (128, 128, 128), 2)
                    cv2.putText(annotated_frame, f"Det:{conf:.2f}",
                                (int(x1), int(y1) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)

            # 处理跟踪结果
            current_detections = []
            current_frame_detections = 0

            if BOT_SORT_AVAILABLE and botsort_tracker is not None:
                # BoT-SORT 返回的是 numpy 数组，格式为 [x1, y1, x2, y2, track_id, cls, conf]
                if len(tracks) > 0:
                    current_frame_detections = len(tracks)

                    for track in tracks:
                        if len(track) >= 7:
                            x1, y1, x2, y2 = track[0], track[1], track[2], track[3]
                            track_id = int(track[4])
                            cls = int(track[5])
                            conf = float(track[6])

                            bbox = [x1, y1, x2, y2]
                            distance, angle = calculate_distance_and_angle(bbox, frame.shape)

                            # 构建单个目标的检测字典
                            detection_dict = {
                                'target_id': track_id,
                                'target_class': cls,  # 锥形桶类别
                                'confidence': conf,
                                'distance': distance if distance is not None else -1.0,
                                'angle': angle if angle is not None else 0.0,
                                'timestamp': current_time,
                                'bbox': bbox
                            }

                            current_detections.append(detection_dict)

                            # 更新跟踪信息
                            tracked_obj = tracked_objects[track_id]
                            tracked_obj['last_seen'] = current_time

                            if tracked_obj['first_seen'] is None:
                                tracked_obj['first_seen'] = current_time
                                print(f"\n[跟踪] ✓ 新路障 ID {track_id} 出现")
                                print(f"     - 初始距离: {distance:.2f}m" if distance else "     - 距离: 未知")
                                print(f"     - 角度: {angle:+.1f}°" if angle else "     - 角度: 未知")

                            tracked_obj['track_history'].append({
                                'time': current_time,
                                'bbox': bbox,
                                'distance': distance,
                                'angle': angle,
                                'confidence': conf
                            })

                            # 记录边界框历史
                            tracked_obj['bbox_history'].append(bbox)
                            if len(tracked_obj['bbox_history']) > 50:
                                tracked_obj['bbox_history'] = tracked_obj['bbox_history'][-50:]

                            if distance is not None:
                                tracked_obj['distance_history'].append(distance)
                            if angle is not None:
                                tracked_obj['angle_history'].append(angle)

                            # 限制历史记录长度
                            if len(tracked_obj['track_history']) > 100:
                                tracked_obj['track_history'] = tracked_obj['track_history'][-100:]
                            if len(tracked_obj['distance_history']) > 100:
                                tracked_obj['distance_history'] = tracked_obj['distance_history'][-100:]
                            if len(tracked_obj['angle_history']) > 100:
                                tracked_obj['angle_history'] = tracked_obj['angle_history'][-100:]

                            # 绘制距离信息（绿色表示已跟踪）
                            if distance is not None and angle is not None:
                                draw_distance_info(annotated_frame, bbox, distance, angle, cls, track_id)
            else:
                # 回退模式：使用检测结果作为跟踪结果
                if detections_for_botsort:
                    current_frame_detections = len(detections_for_botsort)
                    for i, det in enumerate(detections_for_botsort):
                        x1, y1, x2, y2, conf, cls = det
                        bbox = [x1, y1, x2, y2]
                        distance, angle = calculate_distance_and_angle(bbox, frame.shape)

                        detection_dict = {
                            'target_id': -1,  # 未跟踪
                            'target_class': cls,
                            'confidence': conf,
                            'distance': distance if distance is not None else -1.0,
                            'angle': angle if angle is not None else 0.0,
                            'timestamp': current_time,
                            'bbox': bbox
                        }
                        current_detections.append(detection_dict)

                        if distance is not None and angle is not None:
                            draw_distance_info(annotated_frame, bbox, distance, angle, cls, None)

            # 打印当前帧的多路障统计信息
            if current_frame_detections > 0:
                active_ids = [tid for tid, obj in tracked_objects.items()
                              if obj['last_seen'] is not None and
                              current_time - obj['last_seen'] < TRACK_TIMEOUT]
                if len(active_ids) > 0:
                    print(f"\r[多目标] 当前帧检测: {current_frame_detections} 个 | "
                          f"活跃跟踪: {len(active_ids)} 个 | "
                          f"IDs: {active_ids}", end='', flush=True)

            # 清理超时的跟踪对象
            expired_tracks = []
            for track_id, obj_info in tracked_objects.items():
                if obj_info['last_seen'] is not None:
                    # 检查是否超过超时时间
                    if current_time - obj_info['last_seen'] > TRACK_TIMEOUT:
                        expired_tracks.append(track_id)
                    # 过滤误检：跟踪时间太短的路障
                    elif obj_info['first_seen'] is not None:
                        track_duration = current_time - obj_info['first_seen']
                        if track_duration < MIN_TRACK_DURATION and len(obj_info['track_history']) < 3:
                            # 跟踪时间不足0.5秒且少于3次检测，视为误检
                            expired_tracks.append(track_id)

            for track_id in expired_tracks:
                obj_info = tracked_objects[track_id]
                duration = obj_info['last_seen'] - obj_info['first_seen']

                # 只报告有效跟踪的路障（存在时间超过最小阈值）
                if duration >= MIN_TRACK_DURATION:
                    avg_dist = np.mean(obj_info['distance_history']) if obj_info['distance_history'] else None
                    print(f"\n[跟踪] ✗ 路障 ID {track_id} 已移除")
                    print(f"     - 存在时间: {duration:.2f}秒")
                    if avg_dist:
                        print(f"     - 平均距离: {avg_dist:.2f}m")
                        print(f"     - 最近距离: {obj_info['distance_history'][-1]:.2f}m")
                    print(f"     - 检测次数: {len(obj_info['track_history'])}次")

                del tracked_objects[track_id]

            # ==================== 以10Hz频率发布检测结果 ====================
            # 检查是否到达发布时间间隔
            if current_time - last_publish_time >= publish_interval:
                # 构建完整的检测结果包
                detection_package = {
                    'timestamp': current_time,
                    'frame_count': current_frame_detections,
                    'detections': current_detections,  # 包含所有目标的列表
                    'active_tracks': len([tid for tid, obj in tracked_objects.items()
                                          if obj['last_seen'] is not None and
                                          current_time - obj['last_seen'] < TRACK_TIMEOUT])
                }

                # ==================== 转换为ROS PoseWithCovariance格式 ====================
                ros_poses = []
                for det in current_detections:
                    try:
                        # 跳过无效距离的检测：distance=-1.0 表示无法测距，
                        # 如果转换为位姿会生成原点处的假目标，对ROS下游节点造成安全隐患
                        det_distance = det.get('distance', -1.0)
                        if det_distance is None or det_distance <= 0:
                            continue

                        ros_pose_data = ros_converter.convert_detection_to_pose(det)
                        ros_message = ros_converter.format_for_ros_publish(
                            ros_pose_data,
                            frame_id="map",
                            timestamp=current_time
                        )
                        ros_poses.append({
                            'target_id': det['target_id'],
                            'ros_message': ros_message,
                            'raw_detection': det
                        })
                    except Exception as e:
                        print(f"[ROS转换] 转换失败: {e}")
                        continue

                # 非阻塞方式更新ROS队列
                try:
                    if ros_pose_queue.full():
                        ros_pose_queue.get_nowait()
                    ros_pose_queue.put_nowait({
                        'timestamp': current_time,
                        'poses': ros_poses,
                        'count': len(ros_poses)
                    })
                except queue.Full:
                    pass
                # ============================================================

                # 非阻塞方式更新队列：如果队列满则丢弃最旧的数据
                try:
                    if detection_data_queue.full():
                        detection_data_queue.get_nowait()  # 移除最旧的
                    detection_data_queue.put_nowait(detection_package)
                    last_publish_time = current_time
                except queue.Full:
                    pass  # 队列已满，跳过本次更新

            # ============================================================

            with frame_lock:
                latest_display_frame[0] = annotated_frame.copy()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[线程] 检测结果处理错误：{e}")
            import traceback
            traceback.print_exc()

    print("[线程] 检测结果处理线程退出")


def display_worker():
    """主显示线程（仅负责显示画面和处理用户交互）"""
    print("[线程] 主显示线程启动")

    fps_start_time = time.time()
    frame_count = 0
    window_created = False

    while not stop_event.is_set():
        try:
            with frame_lock:
                if latest_display_frame[0] is not None:
                    display_frame = latest_display_frame[0].copy()
                else:
                    display_frame = None

            if display_frame is not None:
                frame_count += 1
                elapsed = time.time() - fps_start_time
                if elapsed > 0:
                    fps = frame_count / elapsed
                    cv2.putText(display_frame, f"FPS: {fps:.1f}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # 显示当前跟踪的路障数量
                with frame_lock:
                    active_tracks = len(tracked_objects)
                cv2.putText(display_frame, f"Tracking: {active_tracks}",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                if not window_created:
                    cv2.namedWindow("YOLOv8 多线程版", cv2.WINDOW_AUTOSIZE)
                    window_created = True

                cv2.imshow("YOLOv8 多线程版", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[线程] 用户按下 'q' 键，准备退出")
                break

            if window_created:
                if cv2.getWindowProperty("YOLOv8 多线程版", cv2.WND_PROP_VISIBLE) < 1:
                    print("[线程] 窗口已关闭，准备退出")
                    break

            time.sleep(0.001)

        except Exception as e:
            print(f"[线程] 显示错误：{e}")
            import traceback
            traceback.print_exc()
            break

    print("[线程] 主显示线程退出")


class DetectionDataReader:
    """
    检测结果读取器 - 供其他模块调用的接口类

    【使用说明】
    1. 创建实例：reader = DetectionDataReader()
    2. 获取最新数据：data = reader.get_latest_detection()
    3. 阻塞等待新数据：data = reader.wait_for_new_data(timeout=1.0)

    【数据格式】
    返回的字典包含：
    - timestamp: 时间戳
    - frame_count: 当前帧检测到的目标数量
    - detections: 目标列表，每个目标包含：
        - target_id: 目标ID（跟踪ID，-1表示未跟踪）
        - target_class: 目标类别（0表示cone）
        - confidence: 置信度（0-1之间）
        - distance: 距离（米，-1表示无法计算）
        - angle: 角度（度，正负表示左右方向）
        - bbox: 边界框 [x1, y1, x2, y2]
    - active_tracks: 活跃跟踪的目标数量
    """

    def __init__(self):
        self.last_retrieved_data = None

    def get_latest_detection(self):
        """
        获取最新的检测结果（非阻塞）

        Returns:
            dict: 检测结果字典，如果队列为空则返回None
        """
        try:
            # 尝试获取最新数据（不阻塞）
            data = detection_data_queue.get_nowait()
            self.last_retrieved_data = data
            return data
        except queue.Empty:
            # 队列为空，返回上次获取的数据
            return self.last_retrieved_data

    def wait_for_new_data(self, timeout=1.0):
        """
        等待新的检测结果（阻塞，最多等待timeout秒）

        Args:
            timeout: 超时时间（秒），默认1秒

        Returns:
            dict: 检测结果字典，如果超时则返回None
        """
        try:
            data = detection_data_queue.get(timeout=timeout)
            self.last_retrieved_data = data
            return data
        except queue.Empty:
            return None

    def has_new_data(self):
        """
        检查是否有新的检测结果

        Returns:
            bool: 是否有新数据
        """
        return not detection_data_queue.empty()

    def get_queue_size(self):
        """
        获取队列中待读取的数据包数量

        Returns:
            int: 队列大小
        """
        return detection_data_queue.qsize()


# 创建全局实例，方便其他模块直接导入使用
detection_reader = DetectionDataReader()


class ROSPoseReader:
    """
    ROS位姿数据读取器 - 供ROS节点或其他模块调用

    【使用说明】
    1. 创建实例：reader = ROSPoseReader()
    2. 获取最新ROS消息：data = reader.get_latest_pose()
    3. 阻塞等待新数据：data = reader.wait_for_new_pose(timeout=1.0)

    【数据格式】
    返回的字典包含：
    - timestamp: 时间戳
    - poses: ROS PoseWithCovariance消息列表，每个包含：
        - target_id: 目标ID
        - ros_message: 符合ROS格式的字典，包含：
            - header: {frame_id, stamp}
            - pose: {position: {x,y,z}, orientation: {x,y,z,w}}
            - covariance: 36个元素的数组
    - count: 位姿数量
    """

    def __init__(self):
        self.last_retrieved_pose = None

    def get_latest_pose(self):
        """
        获取最新的ROS位姿数据（非阻塞）

        Returns:
            dict: ROS位姿数据字典，如果队列为空则返回None
        """
        try:
            data = ros_pose_queue.get_nowait()
            self.last_retrieved_pose = data
            return data
        except queue.Empty:
            return self.last_retrieved_pose

    def wait_for_new_pose(self, timeout=1.0):
        """
        等待新的ROS位姿数据（阻塞）

        Args:
            timeout: 超时时间（秒），默认1秒

        Returns:
            dict: ROS位姿数据字典，如果超时则返回None
        """
        try:
            data = ros_pose_queue.get(timeout=timeout)
            self.last_retrieved_pose = data
            return data
        except queue.Empty:
            return None

    def has_new_pose(self):
        """
        检查是否有新的ROS位姿数据

        Returns:
            bool: 是否有新数据
        """
        return not ros_pose_queue.empty()

    def get_queue_size(self):
        """
        获取队列中待读取的位姿数据包数量

        Returns:
            int: 队列大小
        """
        return ros_pose_queue.qsize()


# 创建全局ROS读取器实例
ros_pose_reader = ROSPoseReader()


if __name__ == '__main__':
    ID = 0
    cap = None
    while ID < 10:
        cap = cv2.VideoCapture(ID)
        ret, frame = cap.read()
        if not ret:
            ID += 1
            cap.release()
        else:
            print(f'摄像头 ID: {ID}')
            break

    if cap is None or not cap.isOpened():
        print("无法打开摄像头")
        sys.exit(1)

    print("\n=== 启动多线程 ===")

    yolo_thread = threading.Thread(target=yolo_detection_worker, args=(cap,), daemon=True)
    ocr_thread = threading.Thread(target=ocr_worker, daemon=True)
    detection_thread = threading.Thread(target=detection_processor_worker, daemon=True)
    display_thread = threading.Thread(target=display_worker, daemon=True)

    yolo_thread.start()
    ocr_thread.start()
    detection_thread.start()
    display_thread.start()

    # ==================== 在 Main 函数中获取检测结果 ====================
    print("\n=== Main 函数开始接收检测数据 ===")
    print("提示：按 'q' 键退出程序\n")

    main_loop_count = 0
    last_data_time = time.time()
    last_ros_print_time = time.time()

    while display_thread.is_alive():
        try:
            display_thread.join(timeout=0.1)

            # ========== 获取ROS PoseWithCovariance数据 ==========
            ros_data = ros_pose_reader.get_latest_pose()

            if ros_data is not None:
                current_time = time.time()

                # 每秒打印一次ROS位姿信息（避免刷屏）
                if current_time - last_ros_print_time >= 1.0:
                    print(f"\n[ROS] 收到位姿数据包")
                    print(f"  时间戳: {ros_data['timestamp']:.3f}")
                    print(f"  位姿数量: {ros_data['count']}")

                    for idx, pose_item in enumerate(ros_data['poses']):
                        ros_msg = pose_item['ros_message']
                        target_id = pose_item['target_id']

                        print(f"\n  ┌─ ROS位姿 {idx + 1} (目标ID: {target_id}):")
                        print(f"  │  坐标系: {ros_msg['header']['frame_id']}")
                        print(f"  │  位置:")
                        print(f"  │    x: {ros_msg['pose']['position']['x']:.3f} m (前方)")
                        print(f"  │    y: {ros_msg['pose']['position']['y']:.3f} m (左正右负)")
                        print(f"  │    z: {ros_msg['pose']['position']['z']:.3f} m (高度)")
                        print(f"  │  朝向 (四元数):")
                        print(f"  │    [{ros_msg['pose']['orientation']['x']:.4f}, "
                              f"{ros_msg['pose']['orientation']['y']:.4f}, "
                              f"{ros_msg['pose']['orientation']['z']:.4f}, "
                              f"{ros_msg['pose']['orientation']['w']:.4f}]")

                        # 打印协方差矩阵关键元素（6×6矩阵展平为36元素，行主序）
                        # 对角线: cov[0]=var(x), cov[7]=var(y), cov[14]=var(z)
                        #         cov[21]=var(rx), cov[28]=var(ry), cov[35]=var(rz)
                        # 交叉项: cov[1]=cov(x,y)
                        cov = ros_msg['covariance']
                        print(f"  │  协方差 (位置不确定度):")
                        print(f"  │    σx²={cov[0]:.4f}, σy²={cov[7]:.4f}, σz²={cov[14]:.4f}")
                        print(f"  │    cov(x,y)={cov[1]:.4f}")
                        print(f"  └─ 协方差 (角度不确定度):")
                        print(f"       σrx²={cov[21]:.4f}, σry²={cov[28]:.4f}, σrz²={cov[35]:.4f}")

                    last_ros_print_time = current_time

            # ========== 方式1：非阻塞读取原始检测数据（推荐用于高速循环）==========
            # 每次循环都尝试获取最新数据，不会阻塞主线程
            detection_data = detection_reader.get_latest_detection()

            if detection_data is not None:
                current_time = time.time()

                # 打印接收状态（每秒打印一次，避免刷屏）
                if current_time - last_data_time >= 1.0:
                    print(f"\n[Main] 收到数据包 #{main_loop_count}")
                    print(f"  时间戳: {detection_data['timestamp']:.3f}")
                    print(f"  检测到 {detection_data['frame_count']} 个目标")
                    print(f"  活跃跟踪: {detection_data['active_tracks']} 个")

                    # 遍历所有检测到的目标
                    for idx, det in enumerate(detection_data['detections']):
                        print(f"  ┌─ 目标 {idx + 1}:")
                        print(f"  │  ID: {det['target_id']}")
                        print(f"  │  类别: {det['target_class']} (0=cone)")

                        # 处理置信度可能为 None 的情况
                        confidence = det['confidence'] if det['confidence'] is not None else 0.0
                        print(f"  │  置信度: {confidence:.2%}")

                        if det['distance'] > 0:
                            print(f"  │  距离: {det['distance']:.2f}m")
                        else:
                            print(f"  │  距离: 未知")

                        print(f"  └─ 角度: {det['angle']:+.2f}°")
                    last_data_time = current_time
                    main_loop_count += 1

                    # ========== 在这里添加您的业务逻辑 ==========
                    # 示例：检测近距离障碍物并报警
                    for det in detection_data['detections']:
                        # 确保置信度不为 None
                        confidence = det['confidence'] if det['confidence'] is not None else 0.0

                        if det['distance'] > 0 and det['distance'] < 3.0:
                            print(f"  ⚠️ 警告：目标 ID {det['target_id']} 距离过近！({det['distance']:.2f}m)")

                        # 示例：只处理特定角度的目标
                        if abs(det['angle']) < 15:  # 中心区域±15度
                            # 执行避障、导航等操作
                            pass

            # ========== 方式2：条件检查式读取（灵活控制）==========
            # 如果需要更精细的控制，可以使用以下方式：
            # if detection_reader.has_new_data():
            #     detection_data = detection_reader.get_latest_detection()
            #     # 处理数据...

            # ========== 方式3：阻塞等待（适合低速任务）==========
            # 如果主线程有其他耗时任务，可以定期同步等待：
            # if main_loop_count % 100 == 0:  # 每100次循环同步一次
            #     detection_data = detection_reader.wait_for_new_data(timeout=0.5)
            #     # 处理数据...

        except KeyboardInterrupt:
            print("\n[Main] 收到中断信号")
            break
        except Exception as e:
            print(f"[Main] 错误: {e}")
            import traceback

            traceback.print_exc()
            break

    # ============================================================

    print("\n====== 正在退出... ======")
    stop_event.set()

    yolo_thread.join(timeout=2)
    ocr_thread.join(timeout=2)
    detection_thread.join(timeout=2)

    cap.release()
    cv2.destroyAllWindows()

    print("=== 程序已退出 ===")
    sys.exit(0)

