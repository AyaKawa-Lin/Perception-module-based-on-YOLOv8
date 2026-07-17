# coding:utf-8
import sys
import io

# 【新增】设置标准输出编码为 utf-8，解决 Windows 控制台中文乱码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


import cv2
import numpy as np
from ultralytics import YOLO

'''摄像头实时检测 - 包含终点标志检测'''

# 所需加载的模型目录
path = '../models/best.pt'

# Load the YOLOv8 model
model = YOLO(path).to('cuda')  # 强制使用 GPU

# 全局变量用于存储 OCR 引擎，避免每次调用都重新加载
ocr_engine = None

"""初始化 PaddleOCR 引擎"""
def init_paddle_ocr():
    global ocr_engine
    if ocr_engine is None:
        try:
            from paddleocr import PaddleOCR

            print("正在初始化 PaddleOCR...")

            # 【修改】强制使用 CPU (use_gpu=False) 以避开 cudnn64_8.dll 缺失问题
            ocr_engine = PaddleOCR(lang='ch', use_angle_cls=False, use_gpu=False)

            print("PaddleOCR 初始化成功 (CPU模式)")
        except Exception as e:
            print(f"PaddleOCR 加载失败: {e}")
            print("请确保已安装: pip install paddlepaddle-gpu paddleocr")



"""检测蓝色终点标志"""
def detect_end_sign(frame):
    # 转换到 HSV 颜色空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 定义蓝色范围（HSV）- 根据您的实际环境微调
    lower_blue = np.array([18, 44, 75])
    upper_blue = np.array([255,255,253])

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
        if area < 1000: # 提高阈值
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


"""使用 PaddleOCR 识别文字"""


def recognize_text(roi):
    # 确保 OCR 引擎已初始化
    init_paddle_ocr()

    if ocr_engine is None:
        return None

    try:
        # PaddleOCR 直接接收 BGR 格式的 numpy 数组
        # ocr 返回的结果结构比较复杂，我们只需要文字部分
        result = ocr_engine.ocr(roi, cls=False)

        full_text = ""
        if result and result[0]:
            for line in result[0]:
                # line[1][0] 是识别出的文字，line[1][1] 是置信度
                text, confidence = line[1]
                if confidence > 0.5:  # 过滤掉置信度太低的结果
                    full_text += text

        if full_text:
            print(f"OCR识别结果: {full_text}")

            # 【修改】放宽判定条件：只要包含“停”或“车”即视为有效
            result_dict = {
                'has_parking': ('停' in full_text) or ('车' in full_text),
                'point': None
            }

            # 查找点位标识（A, B, C），并统一转为大写进行比对
            for char in ['A', 'B', 'C']:
                if char in full_text.upper():
                    result_dict['point'] = char
                    break

            return result_dict
        else:
            return None

    except Exception as e:
        print(f"OCR识别错误: {e}")
        return None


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

        # 使用 OpenCV 的 imshow 函数创建显示窗口
        cv2.imshow("YOLOv8 Inference", annotated_frame)

        # B使用 OpenCV 的键盘事件处理
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the end of the video is reached
        break

# Release the video capture object and close the display window
cap.release()

# 使用 OpenCV 关闭所有窗口
cv2.destroyAllWindows()
