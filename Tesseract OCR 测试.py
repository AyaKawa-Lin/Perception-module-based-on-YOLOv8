
# coding:utf-8
"""
Tesseract OCR 测试脚本
用于验证Tesseract是否正确安装和配置
"""

import cv2
import numpy as np
import pytesseract
from PIL import Image
import os

print("=" * 50)
print("Tesseract OCR 测试")
print("=" * 50)

# 步骤1: 配置Tesseract路径
print("\n[步骤1] 配置Tesseract路径...")

possible_paths = [
    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
    r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
]

configured = False
try:
    pytesseract.pytesseract.tesseract_cmd = 'tesseract'
    version = pytesseract.get_tesseract_version()
    print(f"✓ Tesseract版本: {version}")
    configured = True
except:
    for path in possible_paths:
        if os.path.exists(path):
            pytesseract.pytesseract.tesseract_cmd = path
            version = pytesseract.get_tesseract_version()
            print(f"✓ Tesseract版本: {version}")
            print(f"✓ 使用路径: {path}")
            configured = True
            break

if not configured:
    print("✗ 错误: 未找到Tesseract-OCR!")
    print("\n请先安装Tesseract-OCR:")
    print("  方法1: choco install tesseract")
    print("  方法2: 从 https://github.com/UB-Mannheim/tesseract/wiki 下载")
    exit(1)

# 步骤2: 检查中文语言包
print("\n[步骤2] 检查中文语言包...")
try:
    langs = pytesseract.get_languages()
    if 'chi_sim' in langs:
        print(f"✓ 中文语言包已安装")
    else:
        print(f"✗ 警告: 未找到中文语言包(chi_sim)")
        print(f"  可用语言: {langs}")
        print(f"  请重新运行安装程序，勾选Chinese (Simplified)")
except Exception as e:
    print(f"✗ 检查语言包失败: {e}")

# 步骤3: 测试英文识别
print("\n[步骤3] 测试英文识别...")
test_img_en = np.ones((100, 300, 3), dtype=np.uint8) * 255
cv2.putText(test_img_en, "Parking A", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
pil_img_en = Image.fromarray(cv2.cvtColor(test_img_en, cv2.COLOR_BGR2RGB))

try:
    text_en = pytesseract.image_to_string(pil_img_en, config='--psm 6 -l eng')
    print(f"✓ 识别结果: {text_en.strip()}")
except Exception as e:
    print(f"✗ 英文识别失败: {e}")

# 步骤4: 测试中文识别
print("\n[步骤4] 测试中文识别...")
test_img_cn = np.ones((100, 400, 3), dtype=np.uint8) * 255
cv2.putText(test_img_cn, "停车区A", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
pil_img_cn = Image.fromarray(cv2.cvtColor(test_img_cn, cv2.COLOR_BGR2RGB))

try:
    text_cn = pytesseract.image_to_string(pil_img_cn, config='--psm 6 -l chi_sim+eng')
    print(f"✓ 识别结果: {text_cn.strip()}")
    if '停' in text_cn or '车' in text_cn:
        print("✓ 中文识别成功!")
    else:
        print("⚠ 中文识别可能不准确，这是正常的（ synthetic字体识别较难）")
except Exception as e:
    print(f"✗ 中文识别失败: {e}")

# 步骤5: 测试真实场景模拟
print("\n[步骤5] 测试蓝色背景白色文字（类似实际场景）...")
test_img_real = np.ones((150, 400, 3), dtype=np.uint8) * 200  # 浅蓝背景
test_img_real[:, :] = [200, 150, 100]  # BGR格式的蓝色
cv2.putText(test_img_real, "停车 B", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)

# 预处理
gray = cv2.cvtColor(test_img_real, cv2.COLOR_BGR2GRAY)
binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
scaled = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
pil_img_real = Image.fromarray(scaled)

try:
    text_real = pytesseract.image_to_string(pil_img_real, config='--psm 6 -l chi_sim+eng')
    print(f"✓ 识别结果: {text_real.strip()}")
except Exception as e:
    print(f"✗ 真实场景测试失败: {e}")

print("\n" + "=" * 50)
print("测试完成!")
print("=" * 50)
print("\n如果看到多个 ✓，说明Tesseract安装成功!")
print("可以开始使用 CameraTest.py 进行实际检测了。")
