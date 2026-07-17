import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")

    # ==================== cuDNN 信息检测 ====================
    # 获取 cuDNN 版本
    cudnn_version = torch.backends.cudnn.version()
    if cudnn_version is not None:

        # cuDNN 版本号解析
        major = cudnn_version // 1000
        minor = (cudnn_version % 1000) // 100
        patch = cudnn_version % 100
        print(f"cuDNN version (formatted): {major}.{minor}.{patch}")
    else:
        print("cuDNN: Not available")

    # 检查 cuDNN 是否启用
    print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")

    # 显示显存信息
    gpu_memory = torch.cuda.get_device_properties(0).total_memory
    print(f"GPU total memory: {gpu_memory / (1024 ** 3):.2f} GB")
    # =======================================================