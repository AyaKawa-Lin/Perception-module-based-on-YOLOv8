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

'''多线程版本：YOLO 检测线程 + OCR 识别线程 + 主显示线程'''

# 所需加载的模型目录
path = 'models/best.pt'
model = YOLO(path).to('cuda')

# ==================== 全局参数 ====================
FOCAL_LENGTH_MM = 4.0
SENSOR_WIDTH_MM = 4.30
IMAGE_WIDTH_PIXELS = 640
IMAGE_HEIGHT_PIXELS = 480
FOCAL_LENGTH_PIXELS = (FOCAL_LENGTH_MM * IMAGE_WIDTH_PIXELS) / SENSOR_WIDTH_MM
CONE_REAL_HEIGHT = 0.7
CAMERA_HEIGHT = 1.24
CAMERA_PITCH_ANGLE = 0

# 线程间通信队列
raw_frame_queue = queue.Queue(maxsize=2)
detection_result_queue = queue.Queue(maxsize=2)
ocr_task_queue = queue.Queue(maxsize=5)
ocr_result_dict = {}
latest_display_frame = [None]

# 线程控制
stop_event = threading.Event()
frame_lock = threading.Lock()

# 创建OCR调试图像保存目录
OCR_DEBUG_DIR = 'ocr_debug_images'
if not os.path.exists(OCR_DEBUG_DIR):
    os.makedirs(OCR_DEBUG_DIR)
    print(f"[系统] 创建OCR调试图像目录: {OCR_DEBUG_DIR}")

# 图像计数器（用于生成唯一文件名）
image_counter = [0]
counter_lock = threading.Lock()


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


def draw_distance_info(frame, bbox, distance, angle, class_id=0):
    """绘制距离信息"""
    x1, y1, x2, y2 = map(int, bbox)
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    if distance is not None:
        if distance < 5:
            color = (0, 0, 255)
        elif distance < 10:
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        dist_text = f"D:{distance:.2f}m"
        angle_text = f"A:{angle:+.1f}deg"

        text_x = x1
        text_y = y1 - 30
        if text_y < 20:
            text_y = y2 + 20

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        (dist_w, dist_h), _ = cv2.getTextSize(dist_text, font, font_scale, thickness)
        (angle_w, angle_h), _ = cv2.getTextSize(angle_text, font, font_scale, thickness)
        max_w = max(dist_w, angle_w)

        cv2.rectangle(frame, (text_x - 5, text_y - dist_h - 5),
                      (text_x + max_w + 5, text_y + 5), color, -1)
        cv2.putText(frame, dist_text, (text_x, text_y - 5), font, font_scale, (255, 255, 255), thickness)
        cv2.putText(frame, angle_text, (text_x, text_y + angle_h + 5), font, font_scale, (255, 255, 255), thickness)

        img_height, img_width = frame.shape[:2]
        bottom_center = (img_width // 2, img_height)
        target_center = (center_x, center_y)

        num_segments = 10
        for i in range(num_segments):
            if i % 2 == 0:
                t1 = i / num_segments
                t2 = (i + 1) / num_segments
                pt1 = (int(bottom_center[0] + (target_center[0] - bottom_center[0]) * t1),
                       int(bottom_center[1] + (target_center[1] - bottom_center[1]) * t1))
                pt2 = (int(bottom_center[0] + (target_center[0] - bottom_center[0]) * t2),
                       int(bottom_center[1] + (target_center[1] - bottom_center[1]) * t2))
                cv2.line(frame, pt1, pt2, color, 1)

        cross_size = 10
        cv2.line(frame, (center_x - cross_size, center_y),
                 (center_x + cross_size, center_y), color, 2)
        cv2.line(frame, (center_x, center_y - cross_size),
                 (center_x, center_y + cross_size), color, 2)
    else:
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

    while not stop_event.is_set():
        try:
            frame = raw_frame_queue.get(timeout=1)

            results = model(frame)
            annotated_frame = results[0].plot()

            signs = detect_end_sign(frame)

            if signs:
                for sign in signs:
                    x, y, w, h = sign['bbox']
                    bbox_key = f"{x}_{y}_{w}_{h}"

                    cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

                    with frame_lock:
                        if bbox_key in ocr_result_dict:
                            text_info = ocr_result_dict[bbox_key]['text']
                            label = ""
                            if text_info['has_parking']:
                                label += "停车 "
                            if text_info['point']:
                                label += f"点位:{text_info['point']} "

                            if label:
                                cv2.putText(annotated_frame, label, (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                if ocr_task_queue.full():
                    try:
                        ocr_task_queue.get_nowait()
                    except:
                        pass
                ocr_task_queue.put((frame.copy(), signs))

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    bbox = [x1, y1, x2, y2]
                    cls = int(box.cls[0].cpu().numpy())
                    distance, angle = calculate_distance_and_angle(bbox, frame.shape)

                    if distance is not None and angle is not None:
                        draw_distance_info(annotated_frame, bbox, distance, angle, cls)

            with frame_lock:
                latest_display_frame[0] = annotated_frame.copy()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[线程] 检测结果处理错误：{e}")
            import traceback
            traceback.print_exc()

    print("[线程] 检测结果处理线程退出")


# ... existing code ...

# ... existing code ...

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

    while display_thread.is_alive():
        try:
            display_thread.join(timeout=0.1)
        except KeyboardInterrupt:
            print("\n收到中断信号")
            break

    print("\n=== 正在退出... ===")
    stop_event.set()

    yolo_thread.join(timeout=2)
    ocr_thread.join(timeout=2)
    detection_thread.join(timeout=2)

    cap.release()
    cv2.destroyAllWindows()

    print("=== 程序已退出 ===")
    sys.exit(0)
