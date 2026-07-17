# coding:utf-8

import cv2
import numpy as np
from ultralytics import YOLO
import math
import pytesseract
from PIL import Image

'''摄像头实时检测 - 包含终点标志检测和物理测距'''

'''
为了获得准确的测距结果，你需要：
    校准相机参数：修改 FOCAL_LENGTH_MM 和 SENSOR_WIDTH_MM 为实际相机参数
        (1)FOCAL_LENGTH_MM: 焦距（毫米），常见手机/网络摄像头约3-6mm
        (2)SENSOR_WIDTH_MM: 传感器宽度（毫米），常见1/2.3英寸传感器
    测量锥形桶高度：确认 CONE_REAL_HEIGHT 与实际使用的锥形桶一致
    调整相机安装参数：根据实际情况修改 CAMERA_HEIGHT
'''


# 所需加载的模型目录
path = '../models/best.pt'

# Load the YOLOv8 model
model = YOLO(path).to('cuda')  # 强制使用 GPU

# ==================== 物理测距参数配置 ====================
# 相机内参（需要根据实际相机标定获取）
FOCAL_LENGTH_MM = 4.0  # 焦距（毫米），常见手机/网络摄像头约3-6mm
SENSOR_WIDTH_MM = 4.30  # 传感器宽度（毫米），常见1/2.3英寸传感器
IMAGE_WIDTH_PIXELS = 640  # 图像宽度（像素）
IMAGE_HEIGHT_PIXELS = 480  # 图像高度（像素）

# 计算焦距（像素单位）
FOCAL_LENGTH_PIXELS = (FOCAL_LENGTH_MM * IMAGE_WIDTH_PIXELS) / SENSOR_WIDTH_MM

# 锥形桶实际高度（米）- 标准交通锥形桶高度约70cm
CONE_REAL_HEIGHT = 0.7  # 70厘米

# 相机安装参数
CAMERA_HEIGHT = 1.24  # 相机离地高度（米）
CAMERA_PITCH_ANGLE = 0  # 相机俯仰角（度），向下为正



"""使用 Tesseract OCR 识别文字"""
def recognize_text(roi):
    try:
        import os
        import re

        # ==================== Tesseract路径配置 ====================
        try:
            pytesseract.pytesseract.tesseract_cmd = 'tesseract'
            pytesseract.get_tesseract_version()
        except:
            possible_paths = [
                r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
                r'D:\Program Files\Tesseract-OCR\tesseract.exe',
                r'D:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            ]

            for t_path in possible_paths:
                if os.path.exists(t_path):
                    pytesseract.pytesseract.tesseract_cmd = t_path
                    break

        # ==================== 【提取白色文字区域】 ====================
        # 使用HSV颜色空间提取白色文字，保留灰度信息用于OCR

        # 1. 转换到HSV空间
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 2. 提取白色文字区域（低饱和度、高亮度）
        lower_white = np.array([0, 0, 140])
        upper_white = np.array([180, 20, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)

        # 3. 形态学操作连接文字笔画
        kernel = np.ones((3, 3), np.uint8)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 4. 使用掩膜提取文字区域（保留灰度信息）
        # 将ROI转为灰度图
        if len(roi.shape) == 3:
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            gray_roi = roi

        # 对灰度图使用自适应阈值，提取亮色文字
        _, gray_threshold = cv2.threshold(gray_roi, 140, 255, cv2.THRESH_BINARY)

        # 融合HSV掩膜和灰度阈值（取并集）
        combined_mask = cv2.bitwise_or(white_mask, gray_threshold)

        # 再次形态学操作清理
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # 5. 查找文字区域边界框并裁剪 (优化：去除边框干扰)
        # 查找所有轮廓
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 过滤轮廓：排除过大的边框和过小的噪点
        valid_contours = []
        img_area = combined_mask.shape[0] * combined_mask.shape[1]

        for cnt in contours:
            area = cv2.contourArea(cnt)
            # 假设文字面积在图像面积的 0.5% 到 40% 之间
            # 排除极大的边框和极小的噪点
            if 500 < area < img_area * 0.4:
                valid_contours.append(cnt)

        if valid_contours:
            # 合并所有有效文字轮廓
            all_points = np.vstack(valid_contours)
            x, y, w, h = cv2.boundingRect(all_points)

            margin = 10
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(combined_mask.shape[1], x + w + margin)
            y2 = min(combined_mask.shape[0], y + h + margin)

            cropped = combined_mask[y1:y2, x1:x2]
        else:
            # 如果没找到合适轮廓，回退到全局提取
            coords = cv2.findNonZero(combined_mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                cropped = combined_mask[y:y + h, x:x + w]
            else:
                cropped = combined_mask

        # 6. 反转颜色：白字黑底 -> 黑字白底
        cropped = cv2.bitwise_not(cropped)

        # 7. 放大图像
        scale_factor = 5  # 进一步增大放大倍数
        scaled = cv2.resize(cropped, None, fx=scale_factor, fy=scale_factor,
                            interpolation=cv2.INTER_CUBIC)

        # 8. 添加白色边框
        border_size = 60
        bordered = cv2.copyMakeBorder(
            scaled,
            border_size, border_size, border_size, border_size,
            cv2.BORDER_CONSTANT,
            value=[255]
        )

        # 将OpenCV图像转换为PIL格式
        pil_image = Image.fromarray(bordered)

        # 【调试】保存调试图像
        cv2.imwrite('debug_roi_original.png', roi)
        cv2.imwrite('debug_white_mask.png', white_mask)
        cv2.imwrite('debug_combined_mask.png', combined_mask)
        cv2.imwrite('debug_ocr_input.png', bordered)

        # ==================== Tesseract识别 ====================

        best_text = ""
        best_confidence = 0

        # 尝试不同PSM模式
        psm_modes = [7, 6, 8]  # 7:单行, 6:统一块, 8:单词

        for psm in psm_modes:
            try:
                custom_config = f'--psm {psm} -l chi_sim+eng --oem 1'

                text = pytesseract.image_to_string(pil_image, config=custom_config)

                data = pytesseract.image_to_data(pil_image, config=custom_config,
                                                 output_type=pytesseract.Output.DICT)

                confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                if confidences:
                    avg_confidence = sum(confidences) / len(confidences)
                else:
                    avg_confidence = 0

                if avg_confidence > best_confidence:
                    best_confidence = avg_confidence
                    best_text = text.strip()

            except Exception as e:
                continue

        text = best_text
        text = ' '.join(text.split())

        # 【调试】打印信息
        print(f"\n[调试] ROI尺寸: {roi.shape}")
        print(f"[调试] 识别文本: '{text}'")
        print(f"[调试] 置信度: {best_confidence:.2f}%")

        if text and len(text) > 0:
            print("-" * 30)
            print(f"[OCR识别] 原始文本: {text}")
            print(f"[OCR识别] 最佳置信度: {best_confidence:.2f}%")

            result_dict = {
                'has_parking': False,
                'point': None
            }

            # 检查停车相关关键词
            parking_keywords = ['停', '车', '停车']
            for keyword in parking_keywords:
                if keyword in text:
                    result_dict['has_parking'] = True
                    break

            # 查找点位标识（A, B, C）
            for char in ['A', 'B', 'C']:
                if char in text:
                    result_dict['point'] = char
                    break

            print(f"[OCR识别] 包含停车标志: {result_dict['has_parking']}")
            print(f"[OCR识别] 识别到点位: {result_dict['point']}")
            print("-" * 30)

            return result_dict
        else:
            return None

    except Exception as e:
        print(f"OCR识别错误: {e}")
        import traceback
        traceback.print_exc()
        return None


# ... existing code ...


"""检测蓝色终点标志"""
def detect_end_sign(frame):
    # 转换到 HSV 颜色空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 定义蓝色范围（HSV）- 根据您的实际环境微调
    lower_blue = np.array([28,65,112])
    upper_blue = np.array([130,255,255])

    # 创建蓝色掩膜
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 形态学操作，去除噪声
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 查找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    signs = []
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)

        # 过滤太小的区域
        if area < 1000:  # 提高阈值
            continue

        # 近似轮廓
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)

        # 检测方形/矩形（4个顶点）
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)

            # 宽高比检查（接近方形）
            aspect_ratio = float(w) / h
            if 0.5 < aspect_ratio < 2.0:
                # 提取蓝色区域用于OCR
                sign_roi = frame[y:y + h, x:x + w]

                # 识别文字
                text = recognize_text(sign_roi)
                if text:  # 只有识别到内容才加入列表
                    signs.append({
                        'bbox': (x, y, w, h),
                        'text': text,
                        'contour': contour
                    })

    # 如果当前帧没检测到，但上一帧有，则保留上一帧的结果（防闪烁）
    return signs





"""计算目标的距离和角度"""
def calculate_distance_and_angle(bbox, image_shape):
    """
    基于单目视觉和三角函数计算目标的距离和角度

    参数:
        bbox: 检测框 [x1, y1, x2, y2]
        image_shape: 图像尺寸 (height, width)

    返回:
        distance: 距离（米）
        angle: 水平偏角（度）
    """
    x1, y1, x2, y2 = bbox
    img_height, img_width = image_shape[:2]

    # 计算目标中心点
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    # ==================== 计算水平偏角 ====================
    image_center_x = img_width / 2
    pixel_offset_x = center_x - image_center_x

    # 将像素偏移转换为角度
    horizontal_fov = 2 * math.atan(img_width / (2 * FOCAL_LENGTH_PIXELS))
    angle_per_pixel = horizontal_fov / img_width
    angle_rad = pixel_offset_x * angle_per_pixel
    angle_deg = math.degrees(angle_rad)

    # ==================== 计算垂直角度 ====================
    image_center_y = img_height / 2
    pixel_offset_y = center_y - image_center_y
    vertical_fov = 2 * math.atan(img_height / (2 * FOCAL_LENGTH_PIXELS))
    vertical_angle_per_pixel = vertical_fov / img_height
    vertical_angle_rad = pixel_offset_y * vertical_angle_per_pixel
    vertical_angle_deg = math.degrees(vertical_angle_rad)

    # ==================== 使用三角函数计算真实距离 ====================
    # 相机参数转换
    camera_pitch_rad = math.radians(CAMERA_PITCH_ANGLE)

    # 目标相对于相机的垂直角度（考虑相机俯仰角）
    # 向下为正，所以相机俯仰角和目标垂直角度需要相加
    total_vertical_angle = camera_pitch_rad + vertical_angle_rad

    # 方法1: 基于相机高度和垂直角度的三角函数计算
    # tan(总垂直角) = 相机高度 / 水平距离
    # 水平距离 = 相机高度 / tan(总垂直角)
    if abs(total_vertical_angle) > 0.01:  # 避免除以零
        horizontal_distance = CAMERA_HEIGHT / math.tan(total_vertical_angle)
    else:
        horizontal_distance = None

    # 方法2: 基于相似三角形的传统方法（作为备选）
    pixel_height = y2 - y1
    if pixel_height > 0:
        distance_similarity = (CONE_REAL_HEIGHT * FOCAL_LENGTH_PIXELS) / pixel_height
    else:
        distance_similarity = None

    # ==================== 融合两种方法 ====================
    if horizontal_distance is not None and horizontal_distance > 0:
        # 使用方法1的结果（基于三角函数，考虑了角度）
        distance = horizontal_distance

        # 如果两种方法都有结果，可以进行加权融合以提高精度
        if distance_similarity is not None:
            # 近距离时信任三角函数方法，远距离时信任相似三角形方法
            weight = max(0.3, min(0.7, 1.0 - distance / 50.0))
            distance = weight * horizontal_distance + (1 - weight) * distance_similarity
    elif distance_similarity is not None:
        # 降级到传统方法
        distance = distance_similarity
    else:
        distance = None

    return distance, angle_deg


"""绘制测距信息"""


def draw_distance_info(frame, bbox, distance, angle, class_id=0):
    """
    在画面上绘制距离和角度信息

    参数:
        frame: 图像帧
        bbox: 检测框 [x1, y1, x2, y2]
        distance: 距离（米）
        angle: 水平偏角（度）
        class_id: 类别ID
    """
    x1, y1, x2, y2 = map(int, bbox)

    # 计算目标中心点
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    # 绘制检测框（使用不同颜色表示距离远近）
    if distance is not None:
        # 根据距离选择颜色：红色(<5m)、黄色(5-10m)、绿色(>10m)
        if distance < 5:
            color = (0, 0, 255)  # 红色
        elif distance < 10:
            color = (0, 255, 255)  # 黄色
        else:
            color = (0, 255, 0)  # 绿色

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # 准备显示文本
        dist_text = f"D:{distance:.2f}m"
        angle_text = f"A:{angle:+.1f}deg"

        # 计算文本位置（在检测框上方）
        text_x = x1
        text_y = y1 - 30

        # 确保文本不超出画面
        if text_y < 20:
            text_y = y2 + 20

        # 绘制文本背景
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        # 测量文本大小
        (dist_w, dist_h), _ = cv2.getTextSize(dist_text, font, font_scale, thickness)
        (angle_w, angle_h), _ = cv2.getTextSize(angle_text, font, font_scale, thickness)

        max_w = max(dist_w, angle_w)
        total_h = dist_h + angle_h + 10

        # 绘制背景矩形
        cv2.rectangle(frame,
                      (text_x - 5, text_y - dist_h - 5),
                      (text_x + max_w + 5, text_y + 5),
                      color, -1)

        # 绘制文本
        cv2.putText(frame, dist_text, (text_x, text_y - 5),
                    font, font_scale, (255, 255, 255), thickness)
        cv2.putText(frame, angle_text, (text_x, text_y + angle_h + 5),
                    font, font_scale, (255, 255, 255), thickness)

        # 绘制从画面底部中心到目标的连线（可选，用于可视化方向）
        img_height, img_width = frame.shape[:2]
        bottom_center = (img_width // 2, img_height)
        target_center = (center_x, center_y)

        # 绘制虚线（用多个短线段模拟）
        num_segments = 10
        for i in range(num_segments):
            if i % 2 == 0:  # 只绘制偶数段，形成虚线效果
                t1 = i / num_segments
                t2 = (i + 1) / num_segments
                pt1 = (int(bottom_center[0] + (target_center[0] - bottom_center[0]) * t1),
                       int(bottom_center[1] + (target_center[1] - bottom_center[1]) * t1))
                pt2 = (int(bottom_center[0] + (target_center[0] - bottom_center[0]) * t2),
                       int(bottom_center[1] + (target_center[1] - bottom_center[1]) * t2))
                cv2.line(frame, pt1, pt2, color, 1)

        # 在目标中心绘制十字准星
        cross_size = 10
        cv2.line(frame, (center_x - cross_size, center_y),
                 (center_x + cross_size, center_y), color, 2)
        cv2.line(frame, (center_x, center_y - cross_size),
                 (center_x, center_y + cross_size), color, 2)
    else:
        # 如果无法计算距离，使用默认颜色
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)


ID = 0

while (ID < 10):
    cap = cv2.VideoCapture(ID)
    # get a frame
    ret, frame = cap.read()
    if ret == False:
        ID += 1
    else:
        print('摄像头ID:', ID)
        break

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Run YOLOv8 inference on the frame
        results = model(frame)

        # Visualize the results on the frame
        annotated_frame = results[0].plot()

        # 检测终点标志
        signs = detect_end_sign(frame)

        # 在画面上绘制检测结果
        for sign in signs:
            x, y, w, h = sign['bbox']
            text_info = sign['text']

            # 绘制矩形框（绿色表示检测到终点标志）
            cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

            # 显示文字信息
            label = ""
            if text_info['has_parking']:
                label += "停车 "
            if text_info['point']:
                label += f"点位:{text_info['point']} "

            if label:
                cv2.putText(annotated_frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # ==================== 处理测距功能 ====================
        # 从YOLO结果中提取检测框信息
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            # 获取所有检测框
            for box in boxes:
                # 提取坐标
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                bbox = [x1, y1, x2, y2]

                # 获取类别
                cls = int(box.cls[0].cpu().numpy())

                # 计算距离和角度
                distance, angle = calculate_distance_and_angle(bbox, frame.shape)
                # 打印距离和角度
                print(f"Distance: {distance:.2f}m, Angle: {angle:.1f}度")

                # 绘制测距信息
                if distance is not None and angle is not None:
                    draw_distance_info(annotated_frame, bbox, distance, angle, cls)

        # ==========================================================

        # 使用 OpenCV 的 imshow 函数创建显示窗口
        cv2.imshow("YOLOv8 Inference", annotated_frame)

        # 增强退出逻辑：同时监听 'q' 键和窗口关闭事件
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        # 检查窗口是否被手动关闭（如果窗口不存在了，waitKey 会返回 -1 且 getWindowProperty 返回 -1）
        if cv2.getWindowProperty("YOLOv8 Inference", cv2.WND_PROP_VISIBLE) < 1:
            break
    else:
        # Break the loop if the end of the video is reached
        break

# Release the video capture object and close the display window
cap.release()

# 使用 OpenCV 关闭所有窗口
cv2.destroyAllWindows()

# 确保程序完全退出，防止在某些 IDE 中挂起
import sys
sys.exit(0)


