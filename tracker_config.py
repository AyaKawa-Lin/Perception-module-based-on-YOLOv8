# coding:utf-8
"""
DeepSORT 跟踪器配置文件

【使用说明】
调整以下参数以优化跟踪效果：

1. max_cosine_distance: 外观特征余弦距离阈值
   - 越小匹配越严格，减少ID切换但可能丢失目标
   - 推荐范围: 0.2-0.4（默认0.4）
   - 对于相似目标（如多个锥形桶），建议设为0.3

2. nn_budget: 外观特征库大小
   - 每个轨迹保留的外观特征数量上限
   - 越大对遮挡恢复越好，但内存占用增加
   - 推荐范围: 50-100（默认100）

3. max_age: 最大存活帧数
   - 目标消失后还能保持多少帧
   - 越大越能容忍长时间遮挡
   - 推荐范围: 30-120帧（默认60）

4. n_init: 初始化所需连续检测次数
   - 越高越难创建新轨迹，减少误检
   - 推荐范围: 2-5（默认3）
"""

# ==================== DeepSORT 核心参数 ====================
DEEPSORT_PARAMS = {
    'max_cosine_distance': 0.4,    # 余弦距离阈值
    'nn_budget': 100,              # 外观特征库大小
    'nms_max_overlap': 1.0,        # NMS重叠阈值
    'max_age': 60,                 # 最大存活帧数
    'n_init': 3,                   # 初始化所需检测次数
}

# ==================== YOLO 检测参数 ====================
DETECTION_PARAMS = {
    'conf': 0.25,                  # 检测置信度阈值
    'iou': 0.7,                    # NMS IoU阈值
    'agnostic_nms': True,          # 类别无关NMS
    'max_det': 100,                # 最大检测数量
}

# ==================== 跟踪管理参数 ====================
TRACKING_PARAMS = {
    'track_timeout': 3.0,          # 跟踪超时时间（秒）
    'min_track_duration': 0.5,     # 最小跟踪持续时间（秒）
    'min_detection_count': 3,      # 最小检测次数
    'max_history_length': 100,     # 最大历史记录长度
}

# ==================== 多目标显示参数 ====================
DISPLAY_PARAMS = {
    'show_guideline': False,       # 是否显示引导线
    'show_crosshair': True,        # 是否显示十字准星
    'text_font_scale': 0.5,        # 文本字体大小
    'text_thickness': 1,           # 文本粗细
    'box_thickness': 2,            # 检测框线宽
}

# ==================== 距离分级颜色 ====================
DISTANCE_COLORS = {
    'critical': (0, 0, 255),       # 红色: < 3m
    'close': (0, 165, 255),        # 橙色: 3-7m
    'medium': (0, 255, 255),       # 黄色: 7-15m
    'far': (0, 255, 0),            # 绿色: > 15m
}

DISTANCE_THRESHOLDS = {
    'critical': 3.0,
    'close': 7.0,
    'medium': 15.0,
}
